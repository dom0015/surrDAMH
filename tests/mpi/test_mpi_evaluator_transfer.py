#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluator hand-over through a file (``Configuration.evaluator_transfer="file"``, 2026-11-18,
library_notes/42 Section 3) under real MPI.

Every driver wraps ``surrDAMH.modules.communication.resolve_received_evaluator`` and prints one
``TOKEN RESOLVED`` line per token a chain turned into an evaluator, so each test can show that the
file path was really taken (and, in "mpi" mode, that it was not). Checked: (1) a deterministic
configuration (frozen surrogate fitted on preloaded snapshots, 2 samplers) gives byte-identical
outputs in both modes, and the default transfer directory is gone afterwards; (2) continuous
retraining (DAMH-SMU, 2 samplers + collector) delivers several versions to every chain; (3) a
user-given ``evaluator_transfer_dir`` is used and left empty; (4) a run that never trains a
surrogate (``None`` payload only) ends cleanly; (5) a frozen DAMH stage after MH gets the newest
evaluator through a file. 2026-11-18 (note 42 decision D3): in file mode ``sampling_output/
surrogate_evaluator.pkl`` holds the newest version afterwards (never in "mpi" mode or without a
surrogate).
"""

from __future__ import annotations

import csv
import re
import textwrap

import numpy as np
import pytest

from .conftest import requires_mpiexec, stage_sample_files, write_driver
from .test_mpi_surrogate import NONLINEAR_SOLVER_SOURCE

from surrDAMH.modules.evaluator_transfer import load_evaluator_backup

pytestmark = [pytest.mark.mpi, requires_mpiexec]

TOKEN_RE = re.compile(r"TOKEN RESOLVED rank=(\d+) version=(-?\d+) path=(\S+)")

# prepended to every driver body: count the tokens resolved on each sampler rank
RESOLVE_SPY = textwrap.dedent("""
    from mpi4py import MPI
    import surrDAMH.modules.communication as _communication
    _original_resolve = _communication.resolve_received_evaluator

    def _spying_resolve(received):
        evaluator = _original_resolve(received)
        if type(received).__name__ == "EvaluatorToken":
            assert type(evaluator).__name__ != "EvaluatorToken" and evaluator.version == received.version
            print(f"TOKEN RESOLVED rank={MPI.COMM_WORLD.Get_rank()} version={received.version} "
                  f"path={received.path}", flush=True)
        return evaluator

    _communication.resolve_received_evaluator = _spying_resolve
    """)


def _body(text: str) -> str:
    """A driver body with the token spy in front."""
    return RESOLVE_SPY + textwrap.dedent(text)


def _tokens(stdout: str) -> list[tuple[int, int, str]]:
    return [(int(rank), int(version), path) for rank, version, path in TOKEN_RE.findall(stdout)]


def _assert_finished(result):
    assert not result.timed_out, result.describe()
    assert not result.orphans_killed, result.describe()
    assert result.returncode == 0, result.describe()
    assert "DRIVER FINISHED" in result.stdout, result.describe()


DETERMINISTIC_BODY = _body("""
    MODE = sys.argv[2]
    N = 40
    rng = np.random.RandomState(7)
    parameters = rng.normal(size=(N, 2))
    observations = parameters @ (1.3 * solver_module.A).T  # a wrong but fixed surrogate
    weights = np.ones((N, 1))
    conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=2,
                                  use_collector=True, use_solvers_pool=True, no_solvers=1,
                                  min_snapshots_initial=N, min_snapshots_to_update=10**9,
                                  initial_sample_type="lhs", evaluator_transfer=MODE)
    assert conf.no_samplers == 2, conf.no_samplers
    updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=2,
                                                           max_degree=1)
    stages = [Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=300,
                    subchain_length=5, surrogate_model_updates=False, surrogate_error_model=True),
              Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.8), max_evaluations=200,
                    subchain_length=3, surrogate_model_updates=False)]
    problem = surrDAMH.Problem(solver_module.make_prior(), solver_module.make_likelihood(),
                               solver=solver_spec())
    sam = problem.run_sampling(conf, stages, surrogate_updater=updater,
                               surrogate_initial_training_data=[parameters, observations, weights])
    print("DRIVER FINISHED", flush=True)
    """)


def test_file_mode_gives_byte_identical_outputs_to_mpi_mode(mpi_workspace, run_mpi):
    """
    (1) Only one surrogate version ever exists (fitted on 40 preloaded snapshots, never refitted), so
    the chains do not depend on when it arrives: "mpi" and "file" must write the very same bytes.
    Compared: every file under ``samples``, ``notes``, ``subchain_stats``, ``last_sample`` and
    ``carry_over`` (``surrogate_quality.csv`` batches snapshots by arrival time and the manifest
    holds timestamps and the mode itself). The first stage uses the error model, so the token path
    must also deliver it.
    """
    driver = write_driver(mpi_workspace, "transfer_identical", DETERMINISTIC_BODY)
    outputs = {}
    for mode in ("mpi", "file"):
        output_dir = mpi_workspace / f"out_transfer_identical_{mode}"
        result = run_mpi(driver, n=4, timeout=180, args=[str(output_dir), mode])
        _assert_finished(result)
        tokens = _tokens(result.stdout)
        if mode == "mpi":
            assert tokens == [], result.describe()
        else:
            # each chain: the stage-1 evaluator and the stage-2 "newest evaluator" resend
            assert sorted({rank for rank, _, _ in tokens}) == [0, 1], result.describe()
            assert {version for _, version, _ in tokens} == {1}, result.describe()
            assert all(str(output_dir / "sampling_output" / "surrogate_versions") in path for _, _, path in tokens)
        assert not (output_dir / "sampling_output" / "surrogate_versions").exists()
        backup = output_dir / "sampling_output" / "surrogate_evaluator.pkl"
        assert backup.exists() == (mode == "file")  # D3: the backup is a file-mode output only
        if mode == "file":
            assert load_evaluator_backup(str(output_dir)).version == 1
        sampling_output = output_dir / "sampling_output"
        outputs[mode] = {str(path.relative_to(sampling_output)): path.read_bytes()
                         for kind in ("samples", "notes", "subchain_stats", "last_sample", "carry_over")
                         for path in sorted((sampling_output / kind).rglob("*")) if path.is_file()}
    assert len(outputs["mpi"]) == 18, sorted(outputs["mpi"])
    assert sorted(outputs["mpi"]) == sorted(outputs["file"])
    differing = [name for name in outputs["mpi"] if outputs["mpi"][name] != outputs["file"][name]]
    assert differing == [], differing


RETRAINING_BODY = _body("""
    from surrDAMH.installation import RandomisedInstallation
    conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=2,
                                  use_collector=True, use_solvers_pool=False,
                                  initial_sample_type="lhs", min_snapshots_initial=20,
                                  min_snapshots_to_update=20, evaluator_transfer="file")
    assert conf.no_samplers == 2, conf.no_samplers
    updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=2,
                                                           max_degree=2)
    # lambda_n = 1 for n <= n_lambda: every received version is installed; set only so that
    # the versions/ CSV (one row per received evaluator) is written
    stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=300),
              Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=1500,
                    subchain_length=3, surrogate_model_updates=True,
                    installation=RandomisedInstallation(n_lambda=10**6, a_lambda=1.0))]
    problem = surrDAMH.Problem(solver_module.make_prior(), solver_module.make_likelihood(),
                               solver=solver_module.LinearSolver())
    sam = problem.run_sampling(conf, stages, surrogate_updater=updater)
    print("DRIVER FINISHED", flush=True)
    """)


def test_file_mode_with_continuous_retraining_delivers_several_versions(mpi_workspace, run_mpi):
    """(2) DAMH-SMU after an MH warm-up, 2 samplers + collector: every chain receives > 1 version."""
    driver = write_driver(mpi_workspace, "transfer_retraining", RETRAINING_BODY)
    output_dir = mpi_workspace / "out_transfer_retraining"
    result = run_mpi(driver, n=3, timeout=240)
    _assert_finished(result)
    stage = "alg0001_DAMH-SMU"
    assert [f.name for f in stage_sample_files(output_dir, stage)] == ["rank0000.csv", "rank0001.csv"]
    tokens = _tokens(result.stdout)
    for rank in range(2):
        with open(output_dir / "sampling_output" / "versions" / stage / f"rank{rank:04d}.csv", newline="") as f:
            received = [int(row["collector_version"]) for row in csv.DictReader(f)]
        print(f"\n[file transfer] rank {rank}: received {len(received)} collector versions "
              f"({received[0] if received else None}..{received[-1] if received else None})")
        assert len(set(received)) > 1, received
        assert received == sorted(received), received
        resolved = [version for token_rank, version, _ in tokens if token_rank == rank]
        assert len(set(resolved)) > 1 and set(received) <= set(resolved), (received, resolved)
    assert not (output_dir / "sampling_output" / "surrogate_versions").exists()
    # D3: the backup holds a version at least as new as any a chain received (the collector's
    # last retrained version may never have been handed out); no held-out set, so no CSV to compare
    backup_version = load_evaluator_backup(str(output_dir)).version
    assert backup_version >= max(version for _, version, _ in tokens), (backup_version, tokens[-3:])


def test_file_mode_uses_the_given_directory_and_leaves_it_empty(mpi_workspace, run_mpi, tmp_path_factory):
    """(3) ``evaluator_transfer_dir`` given: the files go there (token paths) and nothing is left."""
    base = tmp_path_factory.mktemp("transfer_base")
    body = RETRAINING_BODY.replace('evaluator_transfer="file")',
                                   f'evaluator_transfer="file", evaluator_transfer_dir={str(base)!r})')
    assert body != RETRAINING_BODY
    driver = write_driver(mpi_workspace, "transfer_given_dir", body)
    output_dir = mpi_workspace / "out_transfer_given_dir"
    result = run_mpi(driver, n=3, timeout=240)
    _assert_finished(result)
    tokens = _tokens(result.stdout)
    assert tokens, result.describe()
    assert all(path.startswith(str(base) + "/run_") for _, _, path in tokens), tokens[:3]
    assert base.is_dir() and list(base.iterdir()) == []
    # the backup stays under output_dir, not in the transfer directory
    assert load_evaluator_backup(str(output_dir)).version >= max(version for _, version, _ in tokens)
    assert not (output_dir / "sampling_output" / "surrogate_versions").exists()


def test_file_mode_without_any_surrogate_terminates_cleanly(mpi_workspace, run_mpi):
    """(4) The pattern of test_mpi_hangs I3: no surrogate is ever trained, the payload is None."""
    driver = write_driver(mpi_workspace, "transfer_none", _body("""
        conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=2,
                                      use_collector=True, no_solvers=1, min_snapshots_initial=10**9,
                                      evaluator_transfer="file")
        updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=2)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=30)]
        problem = surrDAMH.Problem(solver_module.make_prior(), solver_module.make_likelihood(),
                                   solver=solver_spec())
        sam = problem.run_sampling(conf, stages, surrogate_updater=updater)
        print("DRIVER FINISHED", flush=True)
        """))
    output_dir = mpi_workspace / "out_transfer_none"
    result = run_mpi(driver, n=3, timeout=60)
    _assert_finished(result)
    assert _tokens(result.stdout) == []
    assert [f.name for f in stage_sample_files(output_dir, "alg0000_MH")] == ["rank0000.csv"]
    assert not (output_dir / "sampling_output" / "surrogate_quality.csv").exists()
    assert not (output_dir / "sampling_output" / "surrogate_evaluator.pkl").exists()
    assert not (output_dir / "sampling_output" / "surrogate_versions").exists()


def test_file_mode_frozen_damh_after_mh_uses_the_newest_evaluator(mpi_workspace, run_mpi):
    """(5) test_mpi_surrogate's stale-evaluator regression, in file mode."""
    (mpi_workspace / "nonlinear_solver.py").write_text(NONLINEAR_SOLVER_SOURCE)
    driver = write_driver(mpi_workspace, "transfer_frozen_after_mh", _body("""
        spec = SolverSpec(solver_module_path=os.path.join(SUPPORT_DIR, "nonlinear_solver.py"),
                          solver_module_name="nonlinear_solver", solver_class_name="SlowIllustrativeSolver",
                          solver_parameters={})
        conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=1,
                                      use_collector=True, use_solvers_pool=False,
                                      min_snapshots_initial=4, min_snapshots_to_update=10,
                                      save_snapshots_to_file=True, evaluator_transfer="file")
        updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=1)
        likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=0.2)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=300),
                  Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=100,
                        surrogate_model_updates=False)]
        problem = surrDAMH.Problem(solver_module.make_prior(), likelihood, solver=spec, no_observations=1)
        sam = problem.run_sampling(conf, stages, surrogate_updater=updater)
        print("DRIVER FINISHED", flush=True)
        """))
    output_dir = mpi_workspace / "out_transfer_frozen_after_mh"
    result = run_mpi(driver, n=3, timeout=180)
    _assert_finished(result)
    tokens = _tokens(result.stdout)
    assert {rank for rank, _, _ in tokens} == {0, 1}, result.describe()

    stage = "alg0001_DAMH"
    raw_files = sorted((output_dir / "sampling_output" / "raw_data" / stage).glob("rank*.csv"))
    assert [f.name for f in raw_files] == ["rank0000.csv", "rank0001.csv"], result.describe()
    errors = []
    for f in raw_files:
        with open(f, newline="") as handle:
            for row in csv.DictReader(handle):
                exact, approx = float(row["obs_0"]), float(row["obs_approx_0"])
                if np.isfinite(exact) and np.isfinite(approx):
                    errors.append(exact - approx)
    assert len(errors) > 0, result.describe()
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    assert rmse < 0.5, f"frozen DAMH stage surrogate RMSE {rmse:.3g}: a stale evaluator"
    assert not (output_dir / "sampling_output" / "surrogate_versions").exists()


def test_file_mode_backup_version_equals_last_held_out_row(mpi_workspace, run_mpi):
    """D3: with a held-out set every published version has a row in surrogate_quality_test.csv; the
    backup is the newest of them. In "mpi" mode the file does not exist."""
    body = _body("""
        from surrDAMH.modules.test_data import TestData
        MODE = sys.argv[2]
        conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=2,
                                      use_collector=True, use_solvers_pool=False,
                                      initial_sample_type="lhs", min_snapshots_initial=20,
                                      min_snapshots_to_update=20, evaluator_transfer=MODE)
        updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=2,
                                                               max_degree=2)
        problem = surrDAMH.Problem(solver_module.make_prior(), solver_module.make_likelihood(),
                                   solver=solver_module.LinearSolver())
        test_data = TestData.generate(problem, size=8,
                                      transform_before_surrogate=conf.transform_before_surrogate)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=300)]
        sam = problem.run_sampling(conf, stages, surrogate_updater=updater, surrogate_test_data=test_data)
        print("DRIVER FINISHED", flush=True)
        """)
    driver = write_driver(mpi_workspace, "transfer_backup_heldout", body)
    for mode in ("mpi", "file"):
        output_dir = mpi_workspace / f"out_transfer_backup_heldout_{mode}"
        result = run_mpi(driver, n=3, timeout=240, args=[str(output_dir), mode])
        _assert_finished(result)
        backup = output_dir / "sampling_output" / "surrogate_evaluator.pkl"
        if mode == "mpi":
            assert not backup.exists()
            continue
        with open(output_dir / "sampling_output" / "surrogate_quality_test.csv", newline="") as f:
            update_indices = [int(row["update_index"]) for row in csv.DictReader(f)]
        assert update_indices, result.describe()
        assert load_evaluator_backup(str(output_dir)).version == update_indices[-1], (update_indices, result.describe())
