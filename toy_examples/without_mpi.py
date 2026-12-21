#!/usr/bin/env python3
"""
One chain in one Python process, without MPI and without PyTorch, with an HTML report. Run with:
    python3 without_mpi.py
(1 process; the solver and the polynomial surrogate run in it.)
Stages: MH warm-up (burn-in) -> DAMH with surrogate updates.
"""
from solver_examples.solver_examples import Solver_illustrative_local

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

solver_instance = Solver_illustrative_local()                          # declares no_parameters=2, no_observations=1
conf = surrDAMH.Configuration(output_dir="out_without_mpi", use_collector=False, use_solvers_pool=False)
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)              # dimension taken from the solver
likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)         # scalar mean is broadcast to no_observations
updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=1)

stages = [
    Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=300, burn_in=True),  # collects snapshots for the first surrogate; not counted
    Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=500),               # the surrogate pre-screens proposals and is retrained
]

problem = surrDAMH.Problem(prior, likelihood, solver=solver_instance)
run = problem.run_sampling_local(conf, stages, surrogate_updater=updater)
run.write_report(observations=[5.0])                                  # -> out_without_mpi/post_processing_output/report_extended.html
