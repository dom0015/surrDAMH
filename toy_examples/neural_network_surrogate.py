#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run with (replace 4 with required number of MPI processes):
mpiexec -n 4 python3 -m mpi4py neural_network_surrogate.py

(Here, one process will be used as collector,
and the remaining processes will be used as samplers.)
"""

import os

import solver_examples.solver_spec_examples
from mpi4py import MPI

import surrDAMH
from surrDAMH.modules.tools import ensure_dir
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

comm_world = MPI.COMM_WORLD
rank_world = comm_world.Get_rank()

# solver example, takes 2 parameters, returns 1 observation:
solver_spec = solver_examples.solver_spec_examples.SolverSpecExample1(sleep_time=0.1)

# configuration (specification of basic settings of the sampling framework):
conf = surrDAMH.Configuration(output_dir="out_nn_surrogate", min_snapshots_to_update=0, use_solvers_pool=False)

# Gaussian prior distribution:
prior = surrDAMH.distributions.PriorIndependentComponents([
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
])

# likelihood (additive Gaussian noise):
observations = surrDAMH.solvers.calculate_artificial_observations(solver_spec=solver_spec, parameters=[-2, 2])
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=1.0)

# problem sizes: solver_spec does not declare them, but prior (2 components) and
# likelihood (observations, length 1) do, so Problem resolves no_parameters=2,
# no_observations=1 from those.
no_parameters, no_observations = 2, 1

# neural network surrogate model (full-batch L-BFGS preset: one batch = all accumulated
# snapshots, no replay, fitted only by the collector's periodic train() calls):
updater = surrDAMH.surrogates.NeuralNetworkUpdater(no_parameters=no_parameters, no_observations=no_observations,
                                                              hidden_layer_sizes=(4, ), solver="lbfgs", activation="tanh", learning_rate=1e-3,
                                                              iterations_batch=100, loss_target=1e-6, device="auto", verbose=False,
                                                              batch_size=None, replay_ratio=0.0, train_on_added_data=False)

# sampling process stages:
list_of_stages = []
# during MH stage, initial surrogate model is constructed:
list_of_stages.append(Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=50))
# during DAMH-SMU stage, surrogate model is further updated:
list_of_stages.append(Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=50, surrogate_model_updates=True))
# during DAMH stage, surrogate model is used but not updated:
list_of_stages.append(Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=50,
                      surrogate_model_updates=False, send_snapshots_to_collector=False))

problem = surrDAMH.Problem(prior, likelihood, solver=solver_spec)
run = problem.run_sampling(conf, list_of_stages, surrogate_updater=updater)

# post processing:
if rank_world == 0:
    samples = surrDAMH.post_processing.Samples(conf.no_parameters, conf.output_dir)

    # print summary:
    samples.get_summary()

    # save histograms grid to file:
    fig, _ = samples.plot_hist_grid(bins1d=30, bins2d=30)
    ensure_dir(os.path.join(conf.output_dir, "post_processing_output"))
    file_path = os.path.join(conf.output_dir, "post_processing_output", "histograms.pdf")
    fig.savefig(file_path, bbox_inches="tight")
