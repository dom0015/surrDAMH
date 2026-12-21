#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for ``Configuration.torch_threads`` and ``surrDAMH.modules.torch_threads``
(author decision 2026-09-18, ``library_notes/10_manual_review_notes.md`` §7b "Torch threads").

Uses ``Problem.run_sampling_local`` (MPI-free, single chain) with a tiny ``NeuralNetworkUpdater`` so
the actual torch code path (updater + evaluator construction, training, evaluation) is
exercised, not just the helper function in isolation.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import surrDAMH
import surrDAMH.modules.torch_threads as torch_threads_module
from surrDAMH.proposals import RandomWalk
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage
from surrDAMH.surrogates.torch_perceptron_minibatches import NeuralNetworkUpdater

pytestmark = pytest.mark.unit


class ToySolver(Solver):
    """Same model as tests/test_runner_local.py::ToySolver (2 parameters, 1 observation)."""

    def __init__(self, solver_id=0, output_dir=None):
        self.no_parameters = 2
        self.no_observations = 1

    def set_parameters(self, parameters):
        self.x = parameters[0]
        self.y = parameters[1]

    def get_observations(self):
        return np.array([(self.x ** 2 - self.y) * (np.log((self.x - self.y) ** 2 + 1))])


class FixedSample:
    """Degenerate 'distribution' returning a fixed initial sample."""

    def __init__(self, parameters):
        self.parameters = np.array(parameters, dtype=float)

    def rvs(self):
        return self.parameters.copy()


def _make_nn_problem(output_dir, torch_threads):
    conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=str(output_dir),
                                  use_collector=False, use_solvers_pool=False,
                                  initial_sample_type="user_specified",
                                  initial_samples_distribution=FixedSample([0.3, -0.7]),
                                  torch_threads=torch_threads)
    prior = surrDAMH.distributions.PriorIndependentComponents([
        surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
        surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    ])
    likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)
    # ~30 evaluations total (2 stages x 15), small net, few optimizer steps: fast (WS4 test brief).
    stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=15),
             Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=15)]
    updater = NeuralNetworkUpdater(
        no_parameters=2, no_observations=1, hidden_layer_sizes=(4,), solver="adamw",
        iterations_batch=3, seed=0, verbose=False, output_normalization="identity")
    return conf, prior, likelihood, stages, updater


@pytest.fixture
def restore_torch_num_threads():
    """``torch.set_num_threads`` is process-global state; restore it after the test."""
    original = torch.get_num_threads()
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("torch_threads", [1, 2, 3, 100])
def test_default_and_positive_values_construct(tmp_path, torch_threads):
    conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=str(tmp_path),
                                  use_collector=False, use_solvers_pool=False,
                                  torch_threads=torch_threads)
    assert conf.torch_threads == torch_threads


def test_default_is_one(tmp_path):
    """Author decision 2026-09-18: the default changed from unset/None to a deterministic 1."""
    conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=str(tmp_path),
                                  use_collector=False, use_solvers_pool=False)
    assert conf.torch_threads == 1


def test_none_is_accepted(tmp_path):
    """None = leave torch's default alone (opt-out)."""
    conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=str(tmp_path),
                                  use_collector=False, use_solvers_pool=False, torch_threads=None)
    assert conf.torch_threads is None


@pytest.mark.parametrize("bad_value", [0, -1, -100])
def test_non_positive_raises(tmp_path, bad_value):
    with pytest.raises(ValueError, match="torch_threads"):
        surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=str(tmp_path),
                               use_collector=False, use_solvers_pool=False,
                               torch_threads=bad_value)


@pytest.mark.parametrize("torch_threads", [1, 2])
def test_run_local_with_nn_updater_sets_effective_torch_num_threads(
        tmp_path, torch_threads, restore_torch_num_threads):
    """
    End-to-end: after ``run_sampling_local`` returns, ``torch.get_num_threads()`` equals
    ``conf.torch_threads`` on this (the only) rank, and the manifest records the same value
    as ``environment.torch_num_threads`` (measured post-hoc from ``sys.modules``) alongside
    ``configuration.torch_threads`` (the requested value, via ``dataclasses.fields``).
    """
    # start from a different value so a no-op would be caught:
    torch.set_num_threads(7 if torch_threads != 7 else 6)

    conf, prior, likelihood, stages, updater = _make_nn_problem(tmp_path, torch_threads)
    surrDAMH.Problem(prior, likelihood, solver=ToySolver()).run_sampling_local(
        conf, stages, surrogate_updater=updater)

    assert torch.get_num_threads() == torch_threads

    manifest_path = tmp_path / "sampling_output" / "run_manifest.json"
    assert manifest_path.exists()
    with open(manifest_path) as f:
        manifest = json.load(f)
    assert manifest["configuration"]["torch_threads"] == torch_threads
    assert manifest["environment"]["torch_num_threads"] == torch_threads


def test_torch_threads_none_leaves_current_count_unchanged(
        tmp_path, restore_torch_num_threads):
    """``torch_threads=None`` is a no-op: whatever the count was before ``run_sampling_local``, it is the
    same after (this test's own tiny NN construction may still transiently touch torch, but the
    thread count itself is never set by this library when ``torch_threads=None``).

    ``modules.torch_threads._desired_torch_threads`` is reset to ``None`` first: it is
    process-wide state, and another test in this same pytest process may have left a concrete
    value there (a fresh ``mpiexec``/``python`` process -- the launch modes this library
    actually supports -- starts with it already ``None``, see that module's docstring "Known
    limitation" paragraph for what a stale value would otherwise do to a freshly constructed
    updater here).
    """
    torch.set_num_threads(5)
    torch_threads_module._desired_torch_threads = None

    conf, prior, likelihood, stages, updater = _make_nn_problem(tmp_path, None)
    surrDAMH.Problem(prior, likelihood, solver=ToySolver()).run_sampling_local(
        conf, stages, surrogate_updater=updater)

    assert torch.get_num_threads() == 5

    manifest_path = tmp_path / "sampling_output" / "run_manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    assert manifest["configuration"]["torch_threads"] is None
    assert manifest["environment"]["torch_num_threads"] == 5


# ---------------------------------------------------------------------------------------------
# Late torch import (2026-12-17): torch arrives only *after* ``apply_torch_threads`` has run, so
# the count must be applied by ``apply_desired_torch_threads_lazy`` (from
# ``NeuralNetworkUpdater.__init__``/``PyTorchNNEvaluator.__init__`` and from
# ``PyTorchNNEvaluator.__setstate__``). These need a fresh process (this one imported torch at
# the top), so each writes a script into ``tmp_path`` and runs it with ``sys.executable``; the
# child inherits ``PYTHONPATH`` and imports ``surrDAMH`` from it.
# ---------------------------------------------------------------------------------------------

#: Records ``torch.get_num_threads()`` inside network training and inside evaluator calls.
#: Imports torch, so a script imports it only at the moment torch should first arrive.
PROBE_MODULE_SOURCE = '''\
import json
import os

import torch

from surrDAMH.surrogates.torch_perceptron_minibatches import NeuralNetworkUpdater, PyTorchNNEvaluator

DIRECTORY = os.path.dirname(os.path.abspath(__file__))
_seen = {"train": set(), "evaluate": set()}


def _record(kind):
    value = torch.get_num_threads()
    if value not in _seen[kind]:
        _seen[kind].add(value)
        with open(os.path.join(DIRECTORY, f"threads_{kind}.json"), "w") as f:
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

#: Problem pieces shared by the scripts (same model as ``ToySolver`` above).
SCRIPT_HEADER = '''\
import json
import os
import sys

import numpy as np

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
assert "torch" not in sys.modules, "import surrDAMH must not import torch"


class ToySolver(Solver):
    def __init__(self, solver_id=0, output_dir=None):
        self.no_parameters = 2
        self.no_observations = 1

    def set_parameters(self, parameters):
        self.x, self.y = parameters[0], parameters[1]

    def get_observations(self):
        return np.array([(self.x ** 2 - self.y) * (np.log((self.x - self.y) ** 2 + 1))])


def make_problem():
    prior = surrDAMH.distributions.PriorIndependentComponents([
        surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
        surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    ])
    likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)
    return surrDAMH.Problem(prior, likelihood, solver=ToySolver())


STAGES = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=15),
          Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=15)]


def write_result(result):
    with open(os.path.join(HERE, "result.json"), "w") as f:
        json.dump(result, f)
'''

#: Thread-count environment variables a run must leave alone (``modules/torch_threads.py``).
THREAD_ENVIRONMENT_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _run_script(tmp_path, body, omp_num_threads=None):
    """
    Run ``SCRIPT_HEADER + body`` in a fresh interpreter (cwd ``tmp_path``) and return the
    ``result.json`` it wrote. ``OMP_NUM_THREADS`` is removed from the child's environment, or
    set to ``omp_num_threads``: torch then starts with that many threads, so a count that is
    never applied cannot pass by coincidence (a bare process otherwise gets one per core).
    """
    (tmp_path / "probe_nn.py").write_text(PROBE_MODULE_SOURCE)
    script = tmp_path / "script.py"
    script.write_text(SCRIPT_HEADER + textwrap.dedent(body))
    env = {key: value for key, value in os.environ.items() if key not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    if omp_num_threads is not None:
        env["OMP_NUM_THREADS"] = str(omp_num_threads)
    completed = subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), env=env,
                               capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stdout[-3000:] + "\n" + completed.stderr[-3000:]
    with open(tmp_path / "result.json") as f:
        return json.load(f)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def test_late_import_local_run_applies_count_in_training_and_evaluation(tmp_path):
    """
    ``run_sampling_local`` with ``torch_threads=3`` and an updater that builds its network only
    when the first snapshots arrive: torch is imported *after* ``apply_torch_threads`` ran, so the
    count reaches torch through ``NeuralNetworkUpdater.__init__``/``PyTorchNNEvaluator.__init__``.
    Asserted: torch absent before the run and at network creation, 3 threads inside every
    training pass and every evaluator call, after the run and in the manifest (torch starts at 5).
    """
    result = _run_script(tmp_path, """
        from surrDAMH.modules import torch_threads
        from surrDAMH.surrogates import Updater


        class DeferredNetworkUpdater(Updater):
            '''Builds the network on the first snapshots, so torch is imported during the run.'''

            def __init__(self):
                super().__init__(no_parameters=2, no_observations=1)
                self.network = None
                self.use_gradients = True
                self.created = None

            def _network(self):
                if self.network is None:
                    self.created = {"torch_loaded": "torch" in sys.modules,
                                    "desired": torch_threads._desired_torch_threads}
                    import probe_nn  # first torch import of this process
                    self.network = probe_nn.ProbedUpdater(
                        no_parameters=2, no_observations=1, hidden_layer_sizes=(4,), solver="adamw",
                        iterations_batch=3, seed=0, verbose=False, output_normalization="identity")
                    self.network.set_use_gradients(self.use_gradients)
                return self.network

            def supports_gradients(self):
                return True

            def set_use_gradients(self, enabled):
                self.use_gradients = enabled
                if self.network is not None:
                    self.network.set_use_gradients(enabled)

            def delayed_init(self, data):
                self._network().delayed_init(data)

            def add_data(self, parameters, observations, multiplicity=None):
                self._network().add_data(parameters, observations, multiplicity)

            def needs_retraining(self, new_snapshots):
                return self._network().needs_retraining(new_snapshots)

            def train(self):
                self._network().train()

            def get_evaluator(self):
                return self._network().get_evaluator()


        conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=os.path.join(HERE, "run"),
                                      use_collector=False, use_solvers_pool=False, torch_threads=3)
        updater = DeferredNetworkUpdater()
        assert "torch" not in sys.modules
        make_problem().run_sampling_local(conf, STAGES, surrogate_updater=updater)
        import torch
        write_result({"created": updater.created, "after_run": torch.get_num_threads()})
        """, omp_num_threads=5)

    assert result["created"] == {"torch_loaded": False, "desired": 3}
    assert _read_json(tmp_path / "threads_train.json") == [3]
    assert _read_json(tmp_path / "threads_evaluate.json") == [3]
    assert result["after_run"] == 3
    manifest = _read_json(tmp_path / "run" / "sampling_output" / "run_manifest.json")
    assert manifest["environment"]["torch_num_threads"] == 3


def test_unpickled_evaluator_gets_count_recorded_before_torch_import(tmp_path, restore_torch_num_threads):
    """
    The sampler path without MPI: a ``PyTorchNNEvaluator`` pickled here is unpickled in a fresh
    process after ``apply_torch_threads`` (``torch_threads=2``) recorded the count while torch was
    not imported; ``__setstate__`` must apply it (torch starts at 5). Evaluation keeps 2 threads
    and gives the same values as the original.
    """
    updater = NeuralNetworkUpdater(no_parameters=2, no_observations=1, hidden_layer_sizes=(4,),
                                   solver="adamw", iterations_batch=3, seed=0, verbose=False,
                                   output_normalization="identity")
    rng = np.random.default_rng(0)
    updater.add_data(rng.normal(size=(20, 2)), rng.normal(size=(20, 1)))
    updater.train()
    evaluator = updater.get_evaluator()
    points = rng.normal(size=(5, 2))
    with open(tmp_path / "evaluator.pkl", "wb") as f:
        pickle.dump(evaluator, f)
    np.save(tmp_path / "points.npy", points)

    result = _run_script(tmp_path, """
        import pickle
        from surrDAMH.modules.torch_threads import apply_torch_threads

        conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=os.path.join(HERE, "run"),
                                      use_collector=False, use_solvers_pool=False, torch_threads=2)
        apply_torch_threads(conf)
        torch_loaded_after_apply = "torch" in sys.modules
        with open(os.path.join(HERE, "evaluator.pkl"), "rb") as f:
            evaluator = pickle.load(f)  # imports torch
        import torch
        after_unpickle = torch.get_num_threads()
        values = evaluator(np.load(os.path.join(HERE, "points.npy")))
        write_result({"torch_loaded_after_apply": torch_loaded_after_apply, "after_unpickle": after_unpickle,
                      "after_evaluation": torch.get_num_threads(), "values": values.tolist()})
        """, omp_num_threads=5)

    assert result["torch_loaded_after_apply"] is False
    assert result["after_unpickle"] == 2
    assert result["after_evaluation"] == 2
    np.testing.assert_array_equal(np.array(result["values"]), evaluator(points))


def test_run_without_network_does_not_import_torch_or_touch_thread_environment(tmp_path):
    """
    ``run_sampling_local`` with a polynomial surrogate and the default ``torch_threads`` (1): torch
    is never imported, no thread-count environment variable is set or changed (none is set
    beforehand), and the manifest records ``environment.torch_num_threads = null``.
    """
    result = _run_script(tmp_path, f"""
        THREAD_ENVIRONMENT_VARIABLES = {THREAD_ENVIRONMENT_VARIABLES!r}
        before = {{key: os.environ.get(key) for key in THREAD_ENVIRONMENT_VARIABLES}}
        conf = surrDAMH.Configuration(no_parameters=2, no_observations=1, output_dir=os.path.join(HERE, "run"),
                                      use_collector=False, use_solvers_pool=False)
        updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=1, max_degree=2)
        make_problem().run_sampling_local(conf, STAGES, surrogate_updater=updater)
        write_result({{"torch_threads": conf.torch_threads, "torch_loaded": "torch" in sys.modules,
                      "before": before,
                      "after": {{key: os.environ.get(key) for key in THREAD_ENVIRONMENT_VARIABLES}}}})
        """)

    assert result["torch_threads"] == 1
    assert result["torch_loaded"] is False
    assert result["after"] == result["before"]
    assert result["after"]["OMP_NUM_THREADS"] is None and result["after"]["MKL_NUM_THREADS"] is None
    manifest = _read_json(tmp_path / "run" / "sampling_output" / "run_manifest.json")
    assert manifest["configuration"]["torch_threads"] == 1
    assert manifest["environment"]["torch_num_threads"] is None
