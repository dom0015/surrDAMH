#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plotting details of ``surrDAMH.post_processing`` (2026-12-21):

- the matplotlib backend: ``import surrDAMH`` selects Agg (reports without a display) unless the
  user already plots, i.e. pyplot was imported before or the process is a Jupyter kernel;
- the prior overlay of the histograms for a ``Normal`` prior (before: only
  ``PriorIndependentComponents``, anything else was skipped silently);
- ``plot_acceptance_rates``: the rotated stage names stay inside the figure.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pytest

import surrDAMH
from surrDAMH.post_processing import Samples, SamplesPlots
from surrDAMH.proposals import RandomWalk
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage

pytestmark = pytest.mark.unit


def _backend_after(code: str, tmp_path, mplbackend: str | None = None) -> str:
    """The matplotlib backend (lower case) printed by ``code`` + ``import surrDAMH`` in a fresh interpreter."""
    env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
    if mplbackend is not None:
        env["MPLBACKEND"] = mplbackend
    script = textwrap.dedent(code) + "\nimport surrDAMH\nimport matplotlib\nprint('BACKEND', matplotlib.get_backend())\n"
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout.split("BACKEND", 1)[1].strip().lower()


def test_import_selects_agg_in_a_plain_script(tmp_path):
    assert _backend_after("", tmp_path) == "agg"
    assert _backend_after("", tmp_path, mplbackend="svg") == "agg"  # as before: also over MPLBACKEND


def test_import_keeps_the_backend_when_pyplot_was_imported_first(tmp_path):
    code = """
        import matplotlib
        matplotlib.use("svg")
        import matplotlib.pyplot
        """
    assert _backend_after(code, tmp_path) == "svg"


def test_import_keeps_the_backend_in_a_jupyter_kernel(tmp_path):
    code = """
        import sys, types
        sys.modules["ipykernel"] = types.ModuleType("ipykernel")  # what a notebook kernel has loaded
        """
    assert _backend_after(code, tmp_path, mplbackend="svg") == "svg"


def test_prior_marginal():
    marginal = SamplesPlots._prior_marginal
    components = [surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
                  surrDAMH.distributions.UniformComponent(a=0.0, b=2.0)]
    independent = surrDAMH.distributions.PriorIndependentComponents(components)
    assert marginal(independent, 1) is components[1]
    assert marginal(independent, 2) is None
    assert marginal(None, 0) is None

    x = np.linspace(-3.0, 5.0, 7)

    def normal_pdf(mean, sd):
        return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))

    with_sd = surrDAMH.distributions.Normal(mean=[1.0, 2.0], sd=[0.5, 2.0])
    np.testing.assert_allclose(marginal(with_sd, 1).pdf(x), normal_pdf(2.0, 2.0))
    assert marginal(with_sd, 2) is None

    dimension_free = surrDAMH.distributions.Normal(mean=1.0, sd=0.5)  # one entry, valid for every parameter
    np.testing.assert_allclose(marginal(dimension_free, 3).pdf(x), normal_pdf(1.0, 0.5))

    with_cov = surrDAMH.distributions.Normal(mean=[1.0, 2.0], cov=np.array([[4.0, 1.0], [1.0, 9.0]]))
    np.testing.assert_allclose(marginal(with_cov, 1).pdf(x), normal_pdf(2.0, 3.0))

    # what Problem hands to the sampler: the overlay is the PHYSICAL Gaussian, not N(0, 1)
    standardized = surrDAMH.distributions.normal.StandardizedNormal(with_cov)
    np.testing.assert_allclose(marginal(standardized, 0).pdf(x), normal_pdf(1.0, 2.0))

    mixture = surrDAMH.distributions.GaussianMixture(means=[np.zeros(2), np.ones(2)])
    assert marginal(mixture, 0) is None


class _ToySolver(Solver):
    def __init__(self, solver_id=0, output_dir=None):
        self.no_parameters = 2
        self.no_observations = 1

    def set_parameters(self, parameters):
        self.x, self.y = parameters

    def get_observations(self):
        return np.array([(self.x ** 2 - self.y) * np.log((self.x - self.y) ** 2 + 1)])


@pytest.fixture(scope="module")
def local_run(tmp_path_factory):
    """A short local MH run; returns (problem, Samples)."""
    output_dir = str(tmp_path_factory.mktemp("plots") / "out_local")
    prior = surrDAMH.distributions.Normal(mean=[1.0, -1.0], sd=[2.0, 0.5])
    problem = surrDAMH.Problem(prior, surrDAMH.distributions.Normal(mean=5.0, sd=1.0), solver=_ToySolver())
    conf = surrDAMH.Configuration(output_dir=output_dir, use_collector=False, use_solvers_pool=False)
    stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=60),
              Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=60)]
    problem.run_sampling_local(conf, stages)
    return problem, Samples(2, output_dir)


@pytest.mark.parametrize("method", ["plot_hist_grid", "plot_hist_marginals"])
@pytest.mark.parametrize("which", ["user_normal", "problem_prior"])
def test_histograms_overlay_a_normal_prior(local_run, method, which):
    problem, samples = local_run
    prior = surrDAMH.distributions.Normal(mean=[1.0, -1.0], sd=[2.0, 0.5]) if which == "user_normal" else problem.prior
    fig, axes = getattr(samples, method)(prior=prior)
    try:
        diagonal = [axes[0, 0], axes[1, 1]] if method == "plot_hist_grid" else list(np.ravel(axes)[:2])
        for k, (axis, mean, sd) in enumerate(zip(diagonal, (1.0, -1.0), (2.0, 0.5))):
            lines = [line for line in axis.lines if line.get_label() == "prior"]
            assert len(lines) == 1, f"no prior curve for parameter {k}"
            x, y = lines[0].get_data()
            np.testing.assert_allclose(y, np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi)))
    finally:
        plt.close(fig)

    fig, axes = getattr(samples, method)()  # no prior given: no curve
    try:
        assert not any(line.get_label() == "prior" for axis in np.ravel(axes) for line in axis.lines)
    finally:
        plt.close(fig)


def test_acceptance_rate_labels_stay_inside_the_figure(local_run):
    _, samples = local_run
    fig = samples.plot_acceptance_rates()
    try:
        fig.canvas.draw()
        labels = fig.axes[0].get_xticklabels()
        assert [label.get_text() for label in labels] == ["alg0000_MH", "alg0001_MH"]
        for label in labels:
            box = label.get_window_extent()
            assert box.y0 >= 0 and box.x0 >= 0, label.get_text()
    finally:
        plt.close(fig)
