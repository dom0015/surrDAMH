#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPI integration tests for the collector's handling of non-finite data and large snapshots.

- A model evaluation that returns NaN/inf observations under a non-negative solver tag sends a
  non-finite snapshot to the collector. The collector keeps such rows out of training and quality
  monitoring; before, an RBF or nearest-neighbour surrogate trained on them predicted NaN, was
  refused as non-finite, and the samplers waited forever for their first surrogate.
- When every surrogate trained so far was refused and every sampler waits for its first one, the
  collector retrains with the snapshots that arrived since the refusal (even below
  ``min_snapshots_to_update``) or, if none can arrive, raises a clear error instead of hanging.
- Snapshot messages larger than mpi4py's default 32 KiB receive buffer (about 4 000 parameters
  plus observations) arrive intact.

Run them with ``pytest -m mpi``; they are not part of the default fast suite.
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

from .conftest import requires_mpiexec, sampling_output, stage_sample_files, write_driver

pytestmark = [pytest.mark.mpi, requires_mpiexec]

# 3 samplers + collector, the solver inside every sampler process (use_solvers_pool=False)
SOLVERS = """
    class NonFiniteOnThirdCall(surrDAMH.Solver):
        # G(x) = A x, except that the 3rd call of every instance returns VALUE under tag 0
        VALUE = np.nan

        def __init__(self, solver_id=0, output_dir=None):
            super().__init__(solver_id, output_dir, no_parameters=2, no_observations=2)
            self.calls = 0

        def get_observations(self):
            self.calls += 1
            if self.calls == 3:
                return np.full(2, self.VALUE), 0
            return solver_module.A @ self.parameters, 0


    class InfOnThirdCall(NonFiniteOnThirdCall):
        VALUE = np.inf


    class SlowLinear(surrDAMH.Solver):
        def __init__(self, solver_id=0, output_dir=None):
            super().__init__(solver_id, output_dir, no_parameters=2, no_observations=2)

        def get_observations(self):
            import time
            time.sleep(0.05)
            return solver_module.A @ self.parameters


    class AlwaysNaNEvaluator(surrDAMH.surrogates.Evaluator):
        def __call__(self, datapoints):
            datapoints = np.asarray(datapoints).reshape(-1, self.no_parameters)
            return np.full((datapoints.shape[0], self.no_observations), np.nan)


    class AlwaysNaNUpdater(surrDAMH.surrogates.RBFInterpolationUpdater):
        def get_evaluator(self):
            return AlwaysNaNEvaluator(self.no_parameters, self.no_observations)


    class FirstNaNUpdater(surrDAMH.surrogates.RBFInterpolationUpdater):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.evaluators_built = 0

        def get_evaluator(self):
            self.evaluators_built += 1
            if self.evaluators_built == 1:
                return AlwaysNaNEvaluator(self.no_parameters, self.no_observations)
            return super().get_evaluator()


    def run(solver, updater, min_snapshots_to_update=0, initial=None):
        conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=2, no_observations=2,
                                      use_collector=True, use_solvers_pool=False, no_solvers=1,
                                      min_snapshots_initial=4, min_snapshots_to_update=min_snapshots_to_update)
        stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=10),
                  Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=15, subchain_length=3)]
        problem = surrDAMH.Problem(solver_module.make_prior(), solver_module.make_likelihood(), solver=solver)
        problem.run_sampling(conf, stages, surrogate_updater=updater, surrogate_initial_training_data=initial)
        print("DRIVER FINISHED", flush=True)

"""

DAMH_STAGE = "alg0001_DAMH-SMU"


def _quality_rows(output_dir):
    with open(sampling_output(output_dir) / "surrogate_quality.csv") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("updater, solver", [("RBFInterpolationUpdater(no_parameters=2, no_observations=2)",
                                              "NonFiniteOnThirdCall()"),
                                             ("KDTreeUpdater(no_parameters=2, no_observations=2, "
                                              "no_nearest_neighbors=3)", "InfOnThirdCall()")])
def test_non_finite_observations_under_tag_zero_do_not_hang(mpi_workspace, run_mpi, updater, solver):
    """NaN/inf observations returned with tag 0 are dropped by the collector; the run completes and
    the out-of-sample quality metrics stay finite."""
    driver = write_driver(mpi_workspace, "nonfinite_obs", SOLVERS + f"""
    run({solver}, surrDAMH.surrogates.{updater})
    """)
    output_dir = mpi_workspace / "out_nonfinite_obs"

    result = run_mpi(driver, n=4, timeout=90)

    assert not result.timed_out, "the collector hung on non-finite snapshots\n" + result.describe()
    assert result.returncode == 0, result.describe()
    assert result.stdout.count("DRIVER FINISHED") == 4, result.describe()
    assert "collector: dropped" in result.stdout, result.describe()
    assert "3 snapshot(s) in total had non-finite parameters or observations" in result.stdout, result.describe()
    assert len(stage_sample_files(output_dir, DAMH_STAGE)) == 3, result.describe()
    rows = _quality_rows(output_dir)
    assert rows and all(np.isfinite(float(row["rmse"])) for row in rows), rows


def test_non_finite_row_in_initial_training_data_is_dropped(mpi_workspace, run_mpi):
    """A NaN row in ``surrogate_initial_training_data`` no longer poisons the RBF surrogate."""
    driver = write_driver(mpi_workspace, "nonfinite_initial", SOLVERS + """
    rng = np.random.default_rng(0)
    parameters = rng.normal(size=(6, 2))
    observations = parameters @ solver_module.A.T
    observations[2, :] = np.nan
    run(solver_module.LinearSolver(), surrDAMH.surrogates.RBFInterpolationUpdater(no_parameters=2, no_observations=2),
        initial=[parameters, observations, np.ones((6, 1))])
    """)

    result = run_mpi(driver, n=4, timeout=90)

    assert not result.timed_out, result.describe()
    assert result.returncode == 0, result.describe()
    assert result.stdout.count("DRIVER FINISHED") == 4, result.describe()
    assert "1 snapshot(s) in total had non-finite parameters or observations" in result.stdout, result.describe()


@pytest.mark.parametrize("min_snapshots_to_update", [0, 5])
def test_surrogate_that_never_becomes_finite_raises_instead_of_hanging(mpi_workspace, run_mpi,
                                                                      min_snapshots_to_update):
    """Every trained surrogate predicts NaN, the samplers all wait for their first one and no
    snapshot can arrive any more: the collector raises a clear error within a few seconds."""
    driver = write_driver(mpi_workspace, "never_finite", SOLVERS + f"""
    run(solver_module.LinearSolver(), AlwaysNaNUpdater(no_parameters=2, no_observations=2),
        min_snapshots_to_update={min_snapshots_to_update})
    """)

    result = run_mpi(driver, n=4, timeout=90)

    assert not result.timed_out, "the collector hung on a never-finite surrogate\n" + result.describe()
    assert result.returncode not in (0, None), result.describe()
    assert "DRIVER FINISHED" not in result.stdout, result.describe()
    output = result.stdout + result.stderr
    assert "every surrogate trained so far" in output and "was not published" in output, result.describe()
    assert "FATAL: unhandled exception on MPI rank 3 (COLLECTOR role)" in output, result.describe()


def test_refused_first_surrogate_is_retrained_below_min_snapshots_to_update(mpi_workspace, run_mpi):
    """The first surrogate (trained on the first few snapshots while the chains still run) is
    refused as non-finite; ``min_snapshots_to_update`` is unreachable. Once every sampler waits
    for its first surrogate, the collector retrains with the snapshots that arrived since, and
    the run completes."""
    driver = write_driver(mpi_workspace, "first_refused", SOLVERS + """
    run(SlowLinear(), FirstNaNUpdater(no_parameters=2, no_observations=2), min_snapshots_to_update=10**6)
    """)
    output_dir = mpi_workspace / "out_first_refused"

    result = run_mpi(driver, n=4, timeout=90)

    assert not result.timed_out, "the samplers never got a first surrogate\n" + result.describe()
    assert result.returncode == 0, result.describe()
    assert result.stdout.count("DRIVER FINISHED") == 4, result.describe()
    assert "collector: retrained surrogate is non-finite" in result.stdout, result.describe()
    assert "collector: retrained surrogate is finite again after 1 rejected update(s)" in result.stdout, \
        result.describe()
    assert len(stage_sample_files(output_dir, DAMH_STAGE)) == 3, result.describe()


def test_snapshots_with_5000_observations_arrive_intact(mpi_workspace, run_mpi):
    """80 parameters and 5 000 observations pickle to about 40 KB per snapshot, over mpi4py's
    default 32 KiB receive buffer (the collector used to abort with 'Message truncated')."""
    driver = write_driver(mpi_workspace, "wide_snapshots", """
    NO_PARAMETERS, NO_OBSERVATIONS = 80, 5000


    class WideLinear(surrDAMH.Solver):
        def __init__(self, solver_id=0, output_dir=None):
            super().__init__(solver_id, output_dir, no_parameters=NO_PARAMETERS, no_observations=NO_OBSERVATIONS)
            self.W = np.random.default_rng(0).normal(size=(NO_OBSERVATIONS, NO_PARAMETERS)) / np.sqrt(NO_PARAMETERS)

        def get_observations(self):
            return self.W @ self.parameters


    conf = surrDAMH.Configuration(output_dir=OUTPUT_DIR, no_parameters=NO_PARAMETERS,
                                  no_observations=NO_OBSERVATIONS, use_collector=True, use_solvers_pool=False,
                                  no_solvers=1, min_snapshots_initial=5)
    updater = surrDAMH.surrogates.KDTreeUpdater(no_parameters=NO_PARAMETERS, no_observations=NO_OBSERVATIONS,
                                                no_nearest_neighbors=1)
    prior = surrDAMH.distributions.PriorIndependentComponents(
        [surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0) for _ in range(NO_PARAMETERS)])
    likelihood = surrDAMH.distributions.Normal(mean=np.zeros(NO_OBSERVATIONS), sd=np.ones(NO_OBSERVATIONS))
    stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=0.05), max_evaluations=20),
              Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.05), max_evaluations=10, subchain_length=2)]
    problem = surrDAMH.Problem(prior, likelihood, solver=WideLinear())
    problem.run_sampling(conf, stages, surrogate_updater=updater)
    print("DRIVER FINISHED", flush=True)
    """)
    output_dir = mpi_workspace / "out_wide_snapshots"

    result = run_mpi(driver, n=2, timeout=120)

    assert not result.timed_out, result.describe()
    assert "Message truncated" not in (result.stdout + result.stderr), result.describe()
    assert result.returncode == 0, result.describe()
    assert result.stdout.count("DRIVER FINISHED") == 2, result.describe()
    # the DAMH stage's exact evaluations reached the collector and were monitored
    rows = _quality_rows(output_dir)
    assert rows and all(np.isfinite(float(row["rmse"])) for row in rows), rows
