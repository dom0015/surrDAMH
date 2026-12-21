#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A run must not start in an ``output_dir`` that holds per-stage results of an earlier run which it
would not overwrite: ``read_run`` and the report take every file they find, so such leftovers used
to be mixed into the results silently (fewer stages or chains than before) or to stop the report at
the end (a stage with another name). Now ``FileExistsError`` at start-up, before anything is written.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

import surrDAMH
from surrDAMH.modules.run_data import leftover_outputs
from surrDAMH.proposals import RandomWalk
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage, stage_name

pytestmark = pytest.mark.unit


class _ToySolver(Solver):
    def __init__(self, solver_id=0, output_dir=None):
        self.no_parameters = 2
        self.no_observations = 1

    def set_parameters(self, parameters):
        self.x, self.y = parameters

    def get_observations(self):
        return np.array([self.x + self.y])


def _problem():
    return surrDAMH.Problem(surrDAMH.distributions.Normal(mean=0.0, sd=1.0),
                            surrDAMH.distributions.Normal(mean=1.0, sd=1.0), solver=_ToySolver())


def _conf(output_dir, **kwargs):
    return surrDAMH.Configuration(output_dir=str(output_dir), use_collector=False, use_solvers_pool=False, **kwargs)


def _mh(n=20, **kwargs):
    return Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=n, **kwargs)


def _digest(directory: Path) -> dict:
    return {str(p.relative_to(directory)): hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def test_a_repeated_run_and_a_run_with_more_stages_overwrite(tmp_path):
    out = tmp_path / "out"
    _problem().run_sampling_local(_conf(out), [_mh(), _mh()])
    _problem().run_sampling_local(_conf(out), [_mh(), _mh()])            # same stages: allowed
    _problem().run_sampling_local(_conf(out), [_mh(30), _mh(), _mh()])   # other budget, one more stage: allowed
    run = surrDAMH.read_run(str(out))
    assert run.stage_names == ["alg0000_MH", "alg0001_MH", "alg0002_MH"]


def test_fewer_stages_than_the_earlier_run_is_refused_and_nothing_is_written(tmp_path):
    out = tmp_path / "out"
    _problem().run_sampling_local(_conf(out), [_mh(), _mh(), _mh()])
    before = _digest(out)
    with pytest.raises(FileExistsError, match=r"would not overwrite.*samples/alg0002_MH/.*carry_over/alg0002_MH\.npz") as error:
        _problem().run_sampling_local(_conf(out), [_mh(), _mh()])
    assert "Delete the directory" in str(error.value) and "another output_dir" in str(error.value)
    assert _digest(out) == before                                        # the earlier run is untouched


def test_a_stage_with_another_name_is_refused(tmp_path):
    out = tmp_path / "out"
    _problem().run_sampling_local(_conf(out), [_mh(), _mh()])
    adaptive = Stage(algorithm="MH", max_evaluations=20)                 # alg0001_MH-adaptive instead of alg0001_MH
    with pytest.raises(FileExistsError, match=r"samples/alg0001_MH/"):
        _problem().run_sampling_local(_conf(out), [_mh(), adaptive])


def test_raw_data_of_the_earlier_run_is_refused_when_this_run_saves_none(tmp_path):
    out = tmp_path / "out"
    _problem().run_sampling_local(_conf(out, save_snapshots_to_file=True), [_mh()])
    with pytest.raises(FileExistsError, match=r"raw_data/alg0000_MH/"):
        _problem().run_sampling_local(_conf(out), [_mh()])
    _problem().run_sampling_local(_conf(out, save_snapshots_to_file=True), [_mh()])  # with raw data again: allowed


def test_files_of_chains_this_run_does_not_have_and_unsaved_stages_are_leftovers(tmp_path):
    out = tmp_path / "out"
    stages = [_mh(), _mh()]
    _problem().run_sampling_local(_conf(out), stages)
    names = [stage_name(stage, i) for i, stage in enumerate(stages)]
    assert leftover_outputs(str(out), stages, names, [0], False) == []
    extra = out / "sampling_output" / "samples" / "alg0000_MH" / "rank0003.csv"   # a chain of an earlier, larger run
    extra.write_text((out / "sampling_output" / "samples" / "alg0000_MH" / "rank0000.csv").read_text())
    assert leftover_outputs(str(out), stages, names, [0], False) == ["samples/alg0000_MH/rank0003.csv"]
    assert leftover_outputs(str(out), stages, names, [0, 3], False) == []
    extra.unlink()
    unsaved = [_mh(), _mh(save_to_file=False)]                             # same names, the second stage writes no samples
    assert leftover_outputs(str(out), unsaved, names, [0], False) == ["samples/alg0001_MH/", "notes/alg0001_MH/"]


def test_surrogate_state_and_test_data_in_the_directory_do_not_block_a_run(tmp_path):
    out = tmp_path / "out"
    (out / "sampling_output").mkdir(parents=True)
    for name in ("surrogate_checkpoint.pt", "surrogate_training_data.npz", "surrogate_test_data.npz"):
        (out / "sampling_output" / name).write_bytes(b"kept for a restart")
    _problem().run_sampling_local(_conf(out), [_mh()])
    assert (out / "sampling_output" / "surrogate_checkpoint.pt").read_bytes() == b"kept for a restart"
