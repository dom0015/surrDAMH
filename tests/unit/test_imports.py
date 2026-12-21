#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 0 smoke tests (library_notes/07_testing_plan.md).

WS0 (library_notes/08_safe_changes_plan.md groups A-E) already fixed the import-time
crashes (A1-A3): ``import surrDAMH`` and ``import surrDAMH.process_SAMPLER`` are expected
to succeed cleanly, with no stray output.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


@pytest.mark.unit
def test_import_surrDAMH_succeeds_with_no_output():
    result = subprocess.run(
        [sys.executable, "-c", "import surrDAMH"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "", f"unexpected stdout on import: {result.stdout!r}"


@pytest.mark.unit
def test_import_process_sampler_succeeds():
    result = subprocess.run(
        [sys.executable, "-c", "import surrDAMH.process_SAMPLER"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


TOY_EXAMPLES = Path(__file__).resolve().parents[2] / "toy_examples"


def _run_python(tmp_path: Path, body: str, *, block: tuple[str, ...] = (), extra_path: str | None = None):
    """Run ``body`` in a fresh interpreter (cwd ``tmp_path``) with the modules in ``block`` made unimportable."""
    preamble = "import sys\n" + "".join(f"sys.modules[{name!r}] = None\n" for name in block)
    driver = tmp_path / "driver.py"
    driver.write_text(preamble + textwrap.dedent(body))
    env = dict(os.environ)
    if extra_path is not None:
        env["PYTHONPATH"] = os.pathsep.join(p for p in (extra_path, env.get("PYTHONPATH")) if p)
    result = subprocess.run([sys.executable, str(driver)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result


@pytest.mark.unit
def test_import_and_local_polynomial_run_without_torch(tmp_path):
    """Without PyTorch: ``import surrDAMH`` (and the process modules) works, a local MH + DAMH run
    with a polynomial surrogate writes its outputs, and the torch-only parts fail with a clear
    ImportError (the network updater, a polynomial checkpoint)."""
    _run_python(tmp_path, """
        import numpy as np
        import surrDAMH
        import surrDAMH.process_COLLECTOR, surrDAMH.process_SAMPLER, surrDAMH.process_SOLVER
        from surrDAMH.proposals import RandomWalk
        from surrDAMH.solvers import Solver
        from surrDAMH.stages import Stage

        for access in ("surrDAMH.surrogates.NeuralNetworkUpdater",
                       "exec('from surrDAMH.surrogates import NeuralNetworkUpdater')"):
            try:
                eval(access)
            except ImportError as error:
                assert "NeuralNetworkUpdater needs PyTorch: pip install torch" in str(error), error
            else:
                raise AssertionError(access + " did not raise without torch")

        class ToySolver(Solver):
            def __init__(self, solver_id=0, output_dir=None):
                self.no_parameters = 2
                self.no_observations = 1

            def set_parameters(self, parameters):
                self.x, self.y = parameters

            def get_observations(self):
                return np.array([(self.x ** 2 - self.y) * np.log((self.x - self.y) ** 2 + 1)])

        prior = surrDAMH.distributions.PriorIndependentComponents([
            surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
            surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
        ])
        problem = surrDAMH.Problem(prior, surrDAMH.distributions.Normal(mean=5.0, sd=1.0), solver=ToySolver())
        updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=1, max_degree=2)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=40, burn_in=True),
                  Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=30)]
        conf = surrDAMH.Configuration(output_dir="out_local", use_collector=False, use_solvers_pool=False)
        run = problem.run_sampling_local(conf, stages, surrogate_updater=updater)
        assert [r.name for r in run.stage_results] == ["alg0000_MH", "alg0001_DAMH-SMU"]

        try:
            updater.save_state("state/checkpoint.pt", "state/data.npz")
        except ImportError as error:
            assert "Saving a surrogate checkpoint needs PyTorch: pip install torch" in str(error), error
        else:
            raise AssertionError("save_state did not raise without torch")
        assert sys.modules["torch"] is None
        """, block=("torch",))

    samples = tmp_path / "out_local" / "sampling_output" / "samples"
    for stage in ("alg0000_MH", "alg0001_DAMH-SMU"):
        assert (samples / stage / "rank0000.csv").is_file(), stage
    assert (tmp_path / "out_local" / "sampling_output" / "run_manifest.json").is_file()


@pytest.mark.unit
def test_one_process_only_example_runs_without_torch_and_mpi4py(tmp_path):
    """The minimal-install demo (requirements-minimal.txt): no torch, no mpi4py."""
    script = TOY_EXAMPLES / "one_process_only.py"
    result = _run_python(tmp_path, f"""
        import runpy
        runpy.run_path({str(script)!r}, run_name="__main__")
        assert sys.modules["torch"] is None and sys.modules["mpi4py"] is None
        """, block=("torch", "mpi4py"), extra_path=str(TOY_EXAMPLES))
    assert "Stage alg0001_DAMH-SMU finished" in result.stdout
    samples = tmp_path / "out_one_process_only" / "sampling_output" / "samples"
    assert (samples / "alg0001_DAMH-SMU" / "rank0000.csv").is_file()
    assert (tmp_path / "out_one_process_only" / "post_processing_output" / "report_extended.html").is_file()


@pytest.mark.unit
def test_neural_network_updater_is_imported_lazily(tmp_path):
    """With torch installed: ``import surrDAMH`` does not import torch; the lazy attribute is the real
    class; a network checkpoint is restored by ``SurrogateReused`` in a fresh process that has not
    imported the network module, and by ``SurrogateRestart``."""
    pytest.importorskip("torch")
    nn_module = "surrDAMH.surrogates.torch_perceptron_minibatches"
    _run_python(tmp_path, f"""
        import numpy as np
        import surrDAMH
        assert "torch" not in sys.modules and {nn_module!r} not in sys.modules
        from surrDAMH.surrogates import NeuralNetworkUpdater
        from {nn_module} import NeuralNetworkUpdater as Direct
        assert NeuralNetworkUpdater is Direct is surrDAMH.surrogates.NeuralNetworkUpdater

        rng = np.random.default_rng(0)
        parameters = rng.normal(size=(30, 2))
        updater = NeuralNetworkUpdater(no_parameters=2, no_observations=1, hidden_layer_sizes=(4,),
                                       iterations_batch=3, seed=0, output_normalization="identity")
        updater.add_data(parameters, parameters.sum(axis=1, keepdims=True), np.ones((30, 1)))
        updater.train()
        assert surrDAMH.SurrogateRestart(state_dir="saved/sampling_output").save(updater)
        np.save("prediction.npy", updater.get_evaluator()(parameters[:5]))
        """)
    _run_python(tmp_path, f"""
        import numpy as np
        import surrDAMH
        from surrDAMH.surrogates.reuse import SurrogateReused
        assert {nn_module!r} not in sys.modules
        restored = SurrogateReused("saved")
        assert type(restored).__name__ == "NeuralNetworkUpdater" and restored.no_snapshots == 30
        expected = np.load("prediction.npy")
        parameters = np.random.default_rng(0).normal(size=(30, 2))
        np.testing.assert_allclose(restored.get_evaluator()(parameters[:5]), expected, rtol=1e-6)

        fresh = surrDAMH.surrogates.NeuralNetworkUpdater(
            no_parameters=2, no_observations=1, hidden_layer_sizes=(4,), iterations_batch=3, seed=0,
            output_normalization="identity")
        snapshots = surrDAMH.SurrogateRestart(state_dir="saved/sampling_output").apply(fresh)
        assert snapshots is not None and snapshots[0].shape == (30, 2)
        np.testing.assert_allclose(fresh.get_evaluator()(parameters[:5]), expected, rtol=1e-6)
        """)
