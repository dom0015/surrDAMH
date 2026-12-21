#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
``import surrDAMH`` and the one-chain path (``Problem.run_sampling_local``) without MPI.

Each test runs a driver in a subprocess with MPI made unavailable in one of two ways:
``"missing"`` blocks the mpi4py import (``sys.modules["mpi4py"] = None``); ``"no_library"``
points the installed mpi4py at a non-existent MPI library (``MPI4PY_LIBMPI``), so that
``from mpi4py import MPI`` fails at load time like an mpi4py 4.x wheel on a machine without MPI.
A ``"no_library"`` case is skipped if this mpi4py ignores ``MPI4PY_LIBMPI`` and loads MPI anyway.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

TOY_EXAMPLES = Path(__file__).resolve().parents[2] / "toy_examples"
MPI_LOADED = "MPI LOADED"

_PREAMBLE = """\
import sys
if {block!r}:
    sys.modules["mpi4py"] = None
import surrDAMH
from surrDAMH.modules.mpi_import import MPI
if MPI is not None:
    print({loaded!r}, flush=True)
    sys.exit(0)
"""


def _run_driver(tmp_path: Path, mode: str, body: str, extra_path: str | None = None):
    """Write ``body`` after the MPI-blocking preamble, run it with cwd ``tmp_path``; skip if MPI loaded."""
    env = dict(os.environ)
    if mode == "no_library":
        env["MPI4PY_LIBMPI"] = str(tmp_path / "no_such_dir" / "libmpi.so.12")
    if extra_path is not None:
        env["PYTHONPATH"] = os.pathsep.join(p for p in (extra_path, env.get("PYTHONPATH")) if p)
    driver = tmp_path / "driver.py"
    driver.write_text(_PREAMBLE.format(block=(mode == "missing"), loaded=MPI_LOADED) + textwrap.dedent(body))
    result = subprocess.run([sys.executable, str(driver)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    if MPI_LOADED in result.stdout:
        pytest.skip("mpi4py loaded an MPI library despite MPI4PY_LIBMPI pointing nowhere")
    return result


@pytest.mark.parametrize("mode", ["missing", "no_library"])
def test_local_run_without_mpi(tmp_path, mode):
    """(a) import works; (b) a local MH + DAMH run writes its outputs; (c) the MPI entry point raises."""
    _run_driver(tmp_path, mode, """
        import numpy as np
        from surrDAMH.proposals import RandomWalk
        from surrDAMH.solvers import Solver
        from surrDAMH.stages import Stage

        class ToySolver(Solver):
            def __init__(self, solver_id=0, output_dir=None):
                self.no_parameters = 2
                self.no_observations = 1

            def set_parameters(self, parameters):
                self.x, self.y = parameters

            def get_observations(self):
                return np.array([(self.x ** 2 - self.y) * np.log((self.x - self.y) ** 2 + 1)])

        def make_conf(output_dir):
            return surrDAMH.Configuration(output_dir=output_dir, use_collector=False, use_solvers_pool=False)

        prior = surrDAMH.distributions.PriorIndependentComponents([
            surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
            surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
        ])
        problem = surrDAMH.Problem(prior, surrDAMH.distributions.Normal(mean=5.0, sd=1.0), solver=ToySolver())
        updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=1, max_degree=2)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=40, burn_in=True),
                  Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=30)]
        run = problem.run_sampling_local(make_conf("out_local"), stages, surrogate_updater=updater)
        assert [r.name for r in run.stage_results] == ["alg0000_MH", "alg0001_DAMH-SMU"]

        try:
            problem.run_sampling(make_conf("out_mpi"), stages)
        except RuntimeError as error:
            assert "Problem.run_sampling needs mpi4py and an MPI library" in str(error), error
            assert "run_sampling_local" in str(error), error
        else:
            raise AssertionError("run_sampling did not raise without MPI")
        try:
            run.continue_sampling(make_conf("out_continued"), stages[1:])
        except RuntimeError as error:
            assert "SamplingRun.continue_sampling needs mpi4py" in str(error), error
        else:
            raise AssertionError("continue_sampling did not raise without MPI")
        print("DRIVER FINISHED", flush=True)
        """)

    samples = tmp_path / "out_local" / "sampling_output" / "samples"
    for stage in ("alg0000_MH", "alg0001_DAMH-SMU"):
        assert (samples / stage / "rank0000.csv").is_file(), stage
    assert (tmp_path / "out_local" / "sampling_output" / "run_manifest.json").is_file()
    assert not (tmp_path / "out_mpi").exists()
    assert not (tmp_path / "out_continued").exists()


@pytest.mark.parametrize("mode", ["missing", "no_library"])
def test_without_mpi_example_runs(tmp_path, mode):
    """``toy_examples/without_mpi.py`` runs without MPI; its output goes to cwd (``tmp_path``)."""
    script = TOY_EXAMPLES / "without_mpi.py"
    result = _run_driver(tmp_path, mode, f"""
        import runpy
        runpy.run_path({str(script)!r}, run_name="__main__")
        """, extra_path=str(TOY_EXAMPLES))

    assert "Stage alg0000_MH finished" in result.stdout
    assert "Stage alg0001_DAMH-SMU finished" in result.stdout
    samples = tmp_path / "out_without_mpi" / "sampling_output" / "samples"
    assert (samples / "alg0001_DAMH-SMU" / "rank0000.csv").is_file()
    assert (tmp_path / "out_without_mpi" / "post_processing_output" / "report_extended.html").is_file()


def test_post_processing_example_runs_without_mpi(tmp_path):
    """``toy_examples/post_processing.py``: local sampling, report, numbers and own figures."""
    script = TOY_EXAMPLES / "post_processing.py"
    # its SolverSpec names the solver file relative to the working directory
    shutil.copytree(TOY_EXAMPLES / "solver_examples", tmp_path / "solver_examples",
                    ignore=shutil.ignore_patterns("__pycache__", "out_*"))
    result = _run_driver(tmp_path, "missing", f"""
        import runpy
        runpy.run_path({str(script)!r}, run_name="__main__")
        """, extra_path=str(TOY_EXAMPLES))

    assert "posterior mean:" in result.stdout and "effective sample size per parameter:" in result.stdout
    output = tmp_path / "out_post_processing" / "post_processing_output"
    for name in ("report_extended.html", "summary.csv", "histograms.pdf", "chains0.pdf", "averages3.pdf",
                 "hist_observations.pdf"):
        assert (output / name).is_file(), name
