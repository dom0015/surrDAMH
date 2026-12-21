#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run with:
python3 one_process_only.py

One chain in one Python process, without MPI (no mpiexec, no MPI library needed):
an MH warm-up trains a polynomial surrogate in process, then DAMH uses and updates it.
Ends with an HTML report of the results.
"""

from solver_examples.solver_examples import Solver_illustrative_local

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

solver_instance = Solver_illustrative_local()
conf = surrDAMH.Configuration(output_dir="out_one_process_only",
                              use_collector=False, use_solvers_pool=False)
prior = surrDAMH.distributions.PriorIndependentComponents([
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
])
# dimension-free: mean=5.0 is a bare scalar, but solver_instance declares no_observations=1,
# so Problem can broadcast the likelihood to the right size.
likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)
updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=2, no_observations=1)

# sampling process stages:
list_of_stages = [
    # MH warm-up: collects snapshots for the first surrogate; not part of the posterior
    Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=300, burn_in=True),
    # DAMH-SMU: the surrogate pre-screens proposals and is retrained in this process
    Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=500),
]

problem = surrDAMH.Problem(prior, likelihood, solver=solver_instance)
run = problem.run_sampling_local(conf, list_of_stages, surrogate_updater=updater)
run.write_report(observations=[5.0])  # -> out_one_process_only/post_processing_output/report_extended.html
