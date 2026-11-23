#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluator hand-over through a file (``Configuration.evaluator_transfer="file"``, 2026-11-18,
library_notes/42 Section 3; ``surrDAMH.modules.evaluator_transfer``).

Pinned here: the token pickles; ``FilePublisher`` writes each version once, never exposes a partial
file under the final name, deletes a version only when no chain's last token points at it, works in
a unique 0700 sub-directory per run and cleans up idempotently; ``resolve_received_evaluator`` passes
an ``Evaluator`` and ``None`` through, loads a token to the same object (class, version, error model,
predictions), waits for a file that appears late and raises the named error for a missing one;
``Configuration`` accepts / rejects the modes. The MPI behaviour is in
``tests/mpi/test_mpi_evaluator_transfer.py``.
"""

from __future__ import annotations

import os
import pickle
import stat
import threading
import time

import numpy as np
import pytest

import surrDAMH.modules.evaluator_transfer as transfer
from surrDAMH.configuration import Configuration
from surrDAMH.modules.error_model import attach_error_model
from surrDAMH.modules.evaluator_transfer import (EvaluatorToken, FilePublisher, file_publisher_for,
                                                 load_evaluator_backup, resolve_received_evaluator)
from surrDAMH.surrogates import PolynomialSklearnUpdater

pytestmark = pytest.mark.unit


def _evaluator(version: int | None = 1, scale: float = 1.0):
    """A small real evaluator (degree-1 polynomial fit), with an error model and a version."""
    rng = np.random.RandomState(3)
    parameters = rng.normal(size=(30, 2))
    observations = np.column_stack([scale * parameters[:, 0] + parameters[:, 1] ** 2, parameters[:, 1]])
    updater = PolynomialSklearnUpdater(no_parameters=2, no_observations=2, max_degree=1)
    updater.add_data(parameters, observations, np.ones((30, 1)))
    updater.train()
    evaluator = updater.get_evaluator()
    attach_error_model(evaluator, updater)
    evaluator.version = version
    return evaluator


def _conf(tmp_path, **kwargs) -> Configuration:
    """A size-1-COMM_WORLD configuration (no collector, no pool)."""
    return Configuration(output_dir=str(tmp_path), use_collector=False, use_solvers_pool=False, **kwargs)


def _files(publisher: FilePublisher) -> list[str]:
    return sorted(os.listdir(publisher.directory))


# ---------------------------------------------------------------------------
# EvaluatorToken
# ---------------------------------------------------------------------------

def test_token_pickles_round_trip():
    token = EvaluatorToken(version=7, path="/some/dir/evaluator_v7.pkl")
    restored = pickle.loads(pickle.dumps(token, protocol=transfer.PICKLE_PROTOCOL))
    assert restored == token and isinstance(restored, EvaluatorToken)
    assert len(pickle.dumps(token)) < 200  # the point of the token: a small message
    with pytest.raises(Exception):  # frozen
        token.version = 8


# ---------------------------------------------------------------------------
# FilePublisher
# ---------------------------------------------------------------------------

def test_publisher_writes_each_version_once(tmp_path):
    publisher = FilePublisher(str(tmp_path / "base"))
    evaluator = _evaluator(version=1)
    token_0 = publisher.token_for(evaluator, 0)
    assert token_0 == EvaluatorToken(1, os.path.join(publisher.directory, "evaluator_v1.pkl"))
    first_stat = os.stat(token_0.path)
    time.sleep(0.02)
    token_1 = publisher.token_for(evaluator, 1)  # same version, other chain
    token_0b = publisher.token_for(evaluator, 0)  # same version again (frozen-stage resend)
    assert token_1 == token_0 == token_0b
    assert publisher.files_written == 1
    second_stat = os.stat(token_0.path)
    assert (second_stat.st_ino, second_stat.st_mtime_ns) == (first_stat.st_ino, first_stat.st_mtime_ns)
    assert _files(publisher) == ["evaluator_v1.pkl"]
    publisher.close()


def test_publisher_never_exposes_a_partial_file(tmp_path, monkeypatch):
    """The bytes go to a temporary name first; the final name appears only through os.replace."""
    publisher = FilePublisher(str(tmp_path / "base"))
    final_path = os.path.join(publisher.directory, "evaluator_v1.pkl")
    seen = []
    original_replace = os.replace

    def spying_replace(source, destination):
        seen.append((source, destination, os.path.exists(destination), os.path.getsize(source)))
        return original_replace(source, destination)

    monkeypatch.setattr(transfer.os, "replace", spying_replace)
    evaluator = _evaluator(version=1)
    publisher.token_for(evaluator, 0)
    assert len(seen) == 1
    source, destination, destination_existed, size = seen[0]
    assert destination == final_path and source != final_path
    assert os.path.dirname(source) == publisher.directory  # same directory: an atomic rename
    assert not destination_existed  # nothing under the final name before the rename
    assert size == len(pickle.dumps(evaluator, protocol=transfer.PICKLE_PROTOCOL))  # complete before
    assert not os.path.exists(source)  # temporary name gone afterwards
    assert _files(publisher) == ["evaluator_v1.pkl"]
    publisher.close()


def test_publisher_failed_write_leaves_no_file(tmp_path):
    publisher = FilePublisher(str(tmp_path / "base"))

    class Unpicklable:
        version = 3

        def __reduce__(self):
            raise TypeError("cannot pickle")

    with pytest.raises(TypeError):
        publisher.token_for(Unpicklable(), 0)
    assert _files(publisher) == []
    publisher.close()


def test_publisher_deletes_only_versions_no_chain_is_pending_on(tmp_path):
    publisher = FilePublisher(str(tmp_path / "base"))
    v1, v2, v3 = _evaluator(1), _evaluator(2, scale=2.0), _evaluator(3, scale=3.0)
    publisher.token_for(v1, 0)
    publisher.token_for(v1, 1)
    publisher.token_for(v2, 0)  # chain 1's last token is still v1: kept
    assert _files(publisher) == ["evaluator_v1.pkl", "evaluator_v2.pkl"]
    publisher.token_for(v3, 0)  # v2 no longer pending for anybody: deleted; v1 still for chain 1
    assert _files(publisher) == ["evaluator_v1.pkl", "evaluator_v3.pkl"]
    publisher.token_for(v3, 1)  # v1 released by chain 1
    assert _files(publisher) == ["evaluator_v3.pkl"]
    assert publisher.files_written == 3
    publisher.close()


def test_publisher_unversioned_evaluator_gets_one_file_per_object(tmp_path):
    publisher = FilePublisher(str(tmp_path / "base"))
    first, second = _evaluator(version=None), _evaluator(version=None, scale=2.0)
    token_a = publisher.token_for(first, 0)
    token_b = publisher.token_for(first, 1)
    token_c = publisher.token_for(second, 0)
    assert token_a == token_b and token_a.version < 0
    assert token_c.version != token_a.version
    assert publisher.files_written == 2
    publisher.close()


def test_publisher_run_directories_are_unique_and_private(tmp_path):
    base = tmp_path / "shared"
    first, second = FilePublisher(str(base)), FilePublisher(str(base))
    assert first.directory != second.directory
    for publisher in (first, second):
        assert os.path.dirname(publisher.directory) == str(base)
        assert os.path.basename(publisher.directory).startswith("run_")
        assert stat.S_IMODE(os.stat(publisher.directory).st_mode) == 0o700
    first.close()
    assert os.path.isdir(second.directory)  # one run's close never touches another's files
    second.close()


def test_publisher_close_removes_everything_and_is_idempotent(tmp_path):
    base = tmp_path / "base"
    publisher = FilePublisher(str(base))
    publisher.token_for(_evaluator(1), 0)
    publisher.token_for(_evaluator(2, scale=2.0), 1)
    # a temporary file left by an interrupted write is removed too
    open(os.path.join(publisher.directory, ".evaluator_v9_x.tmp"), "wb").close()
    publisher.close()
    assert not os.path.exists(publisher.directory)
    assert os.path.isdir(base)  # a user-given base directory is kept
    publisher.close()  # idempotent
    with pytest.raises(RuntimeError, match="after close"):
        publisher.token_for(_evaluator(3), 0)


def test_publisher_removes_the_default_base_only_when_empty(tmp_path):
    base = tmp_path / "sampling_output" / "surrogate_versions"
    publisher = FilePublisher(str(base), remove_base_if_empty=True)
    publisher.token_for(_evaluator(1), 0)
    publisher.close()
    assert not os.path.exists(base) and os.path.isdir(tmp_path / "sampling_output")

    other = FilePublisher(str(base), remove_base_if_empty=True)
    foreign = base / "someone_elses_file"
    foreign.write_text("x")
    other.close()
    assert foreign.exists()  # not empty: kept


def test_file_publisher_for_configuration(tmp_path):
    assert file_publisher_for(_conf(tmp_path)) is None
    publisher = file_publisher_for(_conf(tmp_path, evaluator_transfer="file"))
    assert publisher.base_directory == os.path.join(str(tmp_path), "sampling_output", "surrogate_versions")
    assert publisher.remove_base_if_empty
    publisher.close()
    assert not os.path.exists(publisher.base_directory)

    given = tmp_path / "given"
    publisher = file_publisher_for(_conf(tmp_path, evaluator_transfer="file", evaluator_transfer_dir=str(given)))
    assert publisher.base_directory == str(given) and not publisher.remove_base_if_empty
    publisher.close()
    assert os.path.isdir(given) and os.listdir(given) == []

    class Namespace:  # some code paths build the configuration as a plain namespace
        output_dir = str(tmp_path)

    assert file_publisher_for(Namespace()) is None


# ---------------------------------------------------------------------------
# Backup of the newest evaluator (2026-11-18, note 42 decision D3)
# ---------------------------------------------------------------------------

PROBE = np.random.RandomState(11).normal(size=(6, 2))


def _backup_publisher(tmp_path):
    backup = tmp_path / "out" / "sampling_output" / "surrogate_evaluator.pkl"
    return FilePublisher(str(tmp_path / "base"), backup_path=str(backup)), backup


def _backup_stamp(backup):
    stat_result = os.stat(backup)
    return stat_result.st_ino, stat_result.st_mtime_ns


def _assert_backup_is(backup, evaluator):
    with open(backup, "rb") as file:
        loaded = pickle.load(file)
    assert loaded.version == evaluator.version
    np.testing.assert_array_equal(loaded(PROBE), evaluator(PROBE))


def test_backup_follows_new_version_files_only(tmp_path):
    publisher, backup = _backup_publisher(tmp_path)
    v1, v2 = _evaluator(1), _evaluator(2, scale=2.0)
    publisher.token_for(v1, 0)
    _assert_backup_is(backup, v1)
    stamp = _backup_stamp(backup)
    time.sleep(0.02)
    publisher.token_for(v1, 1)  # token for an already written version: no new write
    publisher.token_for(v1, 0)
    assert _backup_stamp(backup) == stamp
    publisher.token_for(v2, 0)
    _assert_backup_is(backup, v2)
    assert not any(name.endswith(".tmp") for name in os.listdir(backup.parent))
    publisher.close()


def test_backup_close_with_final_evaluator(tmp_path):
    publisher, backup = _backup_publisher(tmp_path)
    v1, v2 = _evaluator(1), _evaluator(2, scale=2.0)
    publisher.token_for(v1, 0)
    publisher.close(final_evaluator=v2)  # never handed to a chain
    _assert_backup_is(backup, v2)
    assert not os.path.exists(publisher.directory)  # run directory removed, backup kept
    assert backup.exists()
    publisher.close(final_evaluator=_evaluator(3))  # idempotent: no further write
    _assert_backup_is(backup, v2)


def test_backup_close_with_same_version_or_without_argument_does_not_rewrite(tmp_path):
    for final in (_evaluator(1), None):
        publisher, backup = _backup_publisher(tmp_path)
        publisher.token_for(_evaluator(1), 0)
        stamp = _backup_stamp(backup)
        time.sleep(0.02)
        publisher.close() if final is None else publisher.close(final_evaluator=final)
        assert _backup_stamp(backup) == stamp
        _assert_backup_is(backup, _evaluator(1))
        os.remove(backup)


def test_backup_survives_close_without_final_evaluator_and_run_directory_goes(tmp_path):
    publisher, backup = _backup_publisher(tmp_path)
    publisher.token_for(_evaluator(5), 0)
    publisher.close()
    assert not os.path.exists(publisher.directory)
    _assert_backup_is(backup, _evaluator(5))


def test_no_backup_path_writes_no_backup(tmp_path):
    publisher = FilePublisher(str(tmp_path / "base"))
    publisher.token_for(_evaluator(1), 0)
    publisher.close(final_evaluator=_evaluator(2))
    assert publisher.backup_path is None
    assert sorted(os.listdir(tmp_path)) == ["base"]


def test_unwritable_backup_prints_once_and_hand_over_continues(tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("x")  # a regular file where the backup's directory should be
    publisher = FilePublisher(str(tmp_path / "base"), backup_path=str(blocker / "sub" / "surrogate_evaluator.pkl"))
    assert resolve_received_evaluator(publisher.token_for(_evaluator(1), 0)).version == 1
    token_2 = publisher.token_for(_evaluator(2, scale=2.0), 0)
    assert resolve_received_evaluator(token_2).version == 2
    publisher.close(final_evaluator=_evaluator(3))
    lines = [line for line in capsys.readouterr().out.splitlines() if "backup could not be written" in line]
    assert len(lines) == 1 and lines[0].startswith("Collector - surrogate evaluator backup could not be written: ")


def test_file_publisher_for_sets_backup_under_output_dir(tmp_path):
    expected = os.path.join(str(tmp_path), "sampling_output", "surrogate_evaluator.pkl")
    publisher = file_publisher_for(_conf(tmp_path, evaluator_transfer="file"))
    assert publisher.backup_path == expected
    publisher.close()
    given = tmp_path / "given"
    publisher = file_publisher_for(_conf(tmp_path, evaluator_transfer="file", evaluator_transfer_dir=str(given)))
    assert publisher.backup_path == expected and publisher.base_directory == str(given)
    publisher.token_for(_evaluator(1), 0)
    assert os.path.exists(expected) and os.path.dirname(publisher.directory) == str(given)
    publisher.close()
    assert os.path.exists(expected)


def test_load_evaluator_backup_round_trip_and_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='evaluator_transfer="file"') as info:
        load_evaluator_backup(str(tmp_path))
    assert "collector" in str(info.value)
    publisher = file_publisher_for(_conf(tmp_path, evaluator_transfer="file"))
    evaluator = _evaluator(6)
    publisher.token_for(evaluator, 0)
    publisher.close()
    loaded = load_evaluator_backup(str(tmp_path))
    assert loaded.version == 6
    np.testing.assert_array_equal(loaded(PROBE), evaluator(PROBE))


# ---------------------------------------------------------------------------
# resolve_received_evaluator
# ---------------------------------------------------------------------------

def test_resolve_passes_evaluator_and_none_through():
    evaluator = _evaluator(1)
    assert resolve_received_evaluator(evaluator) is evaluator
    assert resolve_received_evaluator(None) is None


def test_resolve_loads_the_same_object_as_the_mpi_message(tmp_path):
    publisher = FilePublisher(str(tmp_path / "base"))
    evaluator = _evaluator(version=4)
    assert evaluator.error_model is not None
    loaded = resolve_received_evaluator(publisher.token_for(evaluator, 0))
    via_mpi_pickle = pickle.loads(pickle.dumps(evaluator, protocol=transfer.PICKLE_PROTOCOL))
    for received in (loaded, via_mpi_pickle):
        assert type(received) is type(evaluator)
        assert received.version == 4
        assert type(received.error_model) is type(evaluator.error_model)
        np.testing.assert_array_equal(received.error_model.bias, evaluator.error_model.bias)
        np.testing.assert_array_equal(received.error_model.cov, evaluator.error_model.cov)
    probe = np.random.RandomState(5).normal(size=(8, 2))
    np.testing.assert_array_equal(loaded(probe), evaluator(probe))
    assert pickle.dumps(loaded, protocol=transfer.PICKLE_PROTOCOL) == \
        pickle.dumps(via_mpi_pickle, protocol=transfer.PICKLE_PROTOCOL)
    publisher.close()


def test_resolve_waits_for_a_file_that_appears_late(tmp_path):
    evaluator = _evaluator(version=2)
    path = tmp_path / "evaluator_v2.pkl"
    data = pickle.dumps(evaluator, protocol=transfer.PICKLE_PROTOCOL)

    def write_late():
        time.sleep(0.3)
        temporary = tmp_path / "tmp.pkl"
        temporary.write_bytes(data)
        os.replace(temporary, path)

    writer = threading.Thread(target=write_late)
    writer.start()
    started = time.monotonic()
    loaded = resolve_received_evaluator(EvaluatorToken(version=2, path=str(path)))
    waited = time.monotonic() - started
    writer.join()
    assert waited >= 0.25
    assert loaded.version == 2 and type(loaded) is type(evaluator)


def test_resolve_raises_a_named_error_for_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "FILE_WAIT_SECONDS", 0.2)
    path = str(tmp_path / "nowhere" / "evaluator_v5.pkl")
    started = time.monotonic()
    with pytest.raises(RuntimeError) as info:
        resolve_received_evaluator(EvaluatorToken(version=5, path=path))
    assert time.monotonic() - started >= 0.2
    message = str(info.value)
    assert path in message
    assert "Configuration.evaluator_transfer_dir" in message
    assert 'evaluator_transfer="mpi"' in message


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def test_configuration_evaluator_transfer_modes(tmp_path):
    conf = _conf(tmp_path)
    assert conf.evaluator_transfer == "mpi" and conf.evaluator_transfer_dir is None
    conf = _conf(tmp_path, evaluator_transfer="file", evaluator_transfer_dir="/dev/shm/x")
    assert conf.evaluator_transfer == "file" and conf.evaluator_transfer_dir == "/dev/shm/x"
    with pytest.raises(NotImplementedError, match="mpi_pull"):
        _conf(tmp_path, evaluator_transfer="mpi_pull")
    with pytest.raises(ValueError, match='"mpi" or "file"'):
        _conf(tmp_path, evaluator_transfer="shm")


def test_evaluator_transfer_is_not_posterior_affecting():
    from surrDAMH.configuration import POSTERIOR_AFFECTING_FIELDS
    assert "evaluator_transfer" not in POSTERIOR_AFFECTING_FIELDS
    assert "evaluator_transfer_dir" not in POSTERIOR_AFFECTING_FIELDS


# ---------------------------------------------------------------------------
# The local runner has no hand-over: the mode is accepted and ignored
# ---------------------------------------------------------------------------

def test_run_sampling_local_ignores_file_mode(tmp_path, linear_gaussian_problem):
    from surrDAMH.core import Problem
    from surrDAMH.proposals import RandomWalk
    from surrDAMH.stages import Stage

    problem = linear_gaussian_problem
    contents = {}
    for mode in ("mpi", "file"):
        output_dir = tmp_path / mode
        conf = Configuration(output_dir=str(output_dir), use_collector=False, use_solvers_pool=False,
                             initial_sample_type="lhs", evaluator_transfer=mode)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=60),
                  Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=60,
                        surrogate_model_updates=True)]
        updater = PolynomialSklearnUpdater(no_parameters=2, no_observations=2, max_degree=1)
        Problem(problem.prior, problem.likelihood, solver=problem.solver).run_sampling_local(
            conf, stages, surrogate_updater=updater)
        sampling_output = output_dir / "sampling_output"
        assert not (sampling_output / "surrogate_versions").exists()
        assert not any("surrogate_versions" in str(path) or path.suffix == ".pkl"
                       for path in output_dir.rglob("*"))
        contents[mode] = {str(path.relative_to(sampling_output)): path.read_bytes()
                          for path in sorted((sampling_output / "samples").rglob("*.csv"))}
    assert contents["mpi"] and contents["mpi"] == contents["file"]
