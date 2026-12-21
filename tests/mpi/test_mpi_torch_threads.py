#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
``Configuration.torch_threads`` under real MPI (3 ranks: 2 samplers + collector, solver in the
sampler processes, a neural-network surrogate).

Every rank records ``torch.get_num_threads()`` where torch does its work: inside network training
(collector) and inside evaluator calls (samplers), through ``ProbedUpdater``/``ProbedEvaluator``
from a probe module written next to the driver, plus the value after the run. The launch sets
``OMP_NUM_THREADS=4``, so torch starts at 4 threads on every rank and a count that is never
applied cannot pass by coincidence (MPICH's ``mpiexec`` otherwise starts every rank at 1).

Two ways torch reaches a sampler rank:

- ``"all"``: the script constructs the updater on every rank (the usual script), so torch is
  imported before ``apply_torch_threads`` runs and the count is set directly;
- ``"collector"``: only the collector rank constructs it (the samplers never use the updater), so
  a sampler first imports torch when it unpickles the evaluator sent by the collector and the
  count must come from ``PyTorchNNEvaluator.__setstate__``.

``torch_threads=None`` leaves torch's default alone; its value under ``mpiexec`` is a launcher
artefact, so only a positive count is asserted there.
"""

from __future__ import annotations

import json

import pytest

from .conftest import requires_mpiexec, sampling_output, write_driver

pytestmark = [pytest.mark.mpi, requires_mpiexec]

SAMPLER_RANKS = (0, 1)
COLLECTOR_RANK = 2

#: Records ``torch.get_num_threads()`` per rank inside network training and evaluator calls.
PROBE_MODULE_SOURCE = '''\
import json
import os

import torch

from surrDAMH.surrogates.torch_perceptron_minibatches import NeuralNetworkUpdater, PyTorchNNEvaluator

DIRECTORY = os.path.dirname(os.path.abspath(__file__))
RANK = int(os.environ.get("PMI_RANK", "0"))
_seen = {"train": set(), "evaluate": set()}


def _record(kind):
    value = torch.get_num_threads()
    if value not in _seen[kind]:
        _seen[kind].add(value)
        with open(os.path.join(DIRECTORY, f"threads_{kind}_rank{RANK}.json"), "w") as f:
            json.dump(sorted(_seen[kind]), f)


class ProbedEvaluator(PyTorchNNEvaluator):
    def __call__(self, datapoints):
        _record("evaluate")
        return super().__call__(datapoints)


class ProbedUpdater(NeuralNetworkUpdater):
    def train(self):
        _record("train")
        super().train()

    def get_evaluator(self):
        return ProbedEvaluator(self.no_parameters, self.no_observations, self.model,
                               self.output_mean, self.output_scale, use_gradients=self.use_gradients)
'''

DRIVER_BODY = """
    import json
    from mpi4py import MPI
    import surrDAMH.core as _core

    VARIANT = sys.argv[2]  # "all" or "collector": the ranks that construct the updater
    THREADS = sys.argv[3]  # "default" (keyword omitted), "none" or an integer
    rank = MPI.COMM_WORLD.Get_rank()


    def write_json(name, value):
        with open(os.path.join(SUPPORT_DIR, f"{name}_rank{rank}.json"), "w") as f:
            json.dump(value, f)


    # was torch already imported when the run applied the count on this rank?
    _original_apply = _core.apply_torch_threads

    def _spying_apply(conf):
        write_json("torch_loaded_at_apply", "torch" in sys.modules)
        _original_apply(conf)

    _core.apply_torch_threads = _spying_apply

    keywords = {} if THREADS == "default" else {"torch_threads": None if THREADS == "none" else int(THREADS)}
    conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=2,
                                  use_collector=True, use_solvers_pool=False,
                                  initial_sample_type="lhs", **keywords)
    assert conf.no_samplers == 2 and conf.rank_collector == 2, (conf.no_samplers, conf.rank_collector)

    updater = None
    if VARIANT == "all" or rank == conf.rank_collector:
        import probe_nn
        updater = probe_nn.ProbedUpdater(no_parameters=2, no_observations=2, hidden_layer_sizes=(8,),
                                         iterations_batch=5, seed=0, verbose=False)
    stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=60),
              Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=100)]
    problem = surrDAMH.Problem(solver_module.make_prior(), solver_module.make_likelihood(),
                               solver=solver_module.LinearSolver())
    problem.run_sampling(conf, stages, surrogate_updater=updater)

    import torch
    write_json("threads_after_run", torch.get_num_threads())
    print("DRIVER FINISHED", flush=True)
    """


def _run(mpi_workspace, run_mpi, variant, threads):
    (mpi_workspace / "probe_nn.py").write_text(PROBE_MODULE_SOURCE)
    driver = write_driver(mpi_workspace, "torch_threads", DRIVER_BODY)
    output_dir = mpi_workspace / "result"
    result = run_mpi(driver, n=3, timeout=180, args=[str(output_dir), variant, threads],
                     env={"OMP_NUM_THREADS": "4"})
    assert not result.timed_out, result.describe()
    assert result.returncode == 0, result.describe()
    assert "DRIVER FINISHED" in result.stdout, result.describe()
    return output_dir, result


def _read(mpi_workspace, name, rank):
    with open(mpi_workspace / f"{name}_rank{rank}.json") as f:
        return json.load(f)


@pytest.mark.parametrize("variant", ["all", "collector"])
@pytest.mark.parametrize("threads, expected", [("default", 1), ("2", 2)])
def test_every_rank_trains_and_evaluates_with_configured_count(mpi_workspace, run_mpi, variant, threads, expected):
    """
    Collector training, every sampler's evaluator calls and every rank after the run use exactly
    ``torch_threads`` threads (default 1, and 2). In the ``"collector"`` variant the samplers have
    not imported torch when the count is applied (so it reaches them through unpickling) and the
    manifest, written on sampler rank 0 before its evaluator arrives, records ``null``.
    """
    output_dir, result = _run(mpi_workspace, run_mpi, variant, threads)
    describe = result.describe()

    assert _read(mpi_workspace, "threads_train", COLLECTOR_RANK) == [expected], describe
    for rank in SAMPLER_RANKS:
        assert _read(mpi_workspace, "threads_evaluate", rank) == [expected], describe
    for rank in SAMPLER_RANKS + (COLLECTOR_RANK,):
        assert _read(mpi_workspace, "threads_after_run", rank) == expected, describe

    assert _read(mpi_workspace, "torch_loaded_at_apply", COLLECTOR_RANK) is True
    for rank in SAMPLER_RANKS:
        assert _read(mpi_workspace, "torch_loaded_at_apply", rank) is (variant == "all"), describe

    with open(sampling_output(output_dir) / "run_manifest.json") as f:
        manifest = json.load(f)
    assert manifest["configuration"]["torch_threads"] == expected
    assert manifest["environment"]["torch_num_threads"] == (expected if variant == "all" else None)


def test_torch_threads_none_runs(mpi_workspace, run_mpi):
    """``torch_threads=None`` (leave torch's default): the run finishes and every rank reports a
    positive count; the number itself depends on the launcher and is not asserted."""
    _, result = _run(mpi_workspace, run_mpi, "collector", "none")
    for rank in SAMPLER_RANKS:
        values = _read(mpi_workspace, "threads_evaluate", rank)
        assert values and all(isinstance(v, int) and v > 0 for v in values), result.describe()
    values = _read(mpi_workspace, "threads_train", COLLECTOR_RANK)
    assert values and all(isinstance(v, int) and v > 0 for v in values), result.describe()
