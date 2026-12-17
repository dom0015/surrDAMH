#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hamiltonian proposal in 20 dimensions: diffusion equation with a Gaussian-random-field coefficient.
Stages: pCN warm-up -> DAMH with a tuned Hamiltonian step (both burn-in) -> DAMH with that step fixed (counted).
Also shows a held-out surrogate test set, surrogate restart and the extended HTML report with field statistics.
Needs FEniCSx/dolfinx (the project's Docker container provides it). Run with:
    mpiexec -n 4 python3 -m mpi4py sampling_diffusion_grf.py
(3 samplers + 1 collector; the solver runs inside the samplers).
"""

from mpi4py import MPI

import surrDAMH
from surrDAMH.modules.surrogate_restart import SurrogateRestart
from surrDAMH.modules.test_data import TestData
from surrDAMH.proposals import Hamiltonian, PCN
from surrDAMH.stages import Stage
from surrDAMH.surrogates.torch_perceptron_minibatches import NeuralNetworkUpdater as NNUpdater

# --- 1. knobs ----------------------------------------------------------------
output_dir = "out_sampling_diffusion_grf"
SURROGATE_RESTART_MODE = "none"   # "state" = reuse a previous run's network + snapshots,
                                  # "data" = reuse its snapshots only, "none" = start cold
SAVE_SURROGATE_STATE = True       # write the surrogate state so a later run can restart from it
SURROGATE_TEST_SET_SIZE = 128
SURROGATE_TEST_SET_SEED = 11

comm_world = MPI.COMM_WORLD
rank_world = comm_world.Get_rank()

no_parameters = 20
observations_per_dim = 2
no_observations = observations_per_dim**2

# --- 2. forward model ---------------------------------------------------------
from grf_diffusion import Solver_diffusion_GRF  # noqa: E402  (needs FEniCSx; imported after the constants above)

solver_instance = Solver_diffusion_GRF(
    xa=-1.0, xb=1.0, ya=-1.0, yb=1.0, nx=20, ny=20, solver_id=rank_world, output_dir=None,
    sleep_time=0.0, covariance_type='squared_exponential', length_scale=0.1, sigma=0.5, nu=1.0,
    no_parameters=no_parameters, observations_per_dim=observations_per_dim,
    positivity_transform_factor=1.0, u_left=1.0, u_right=0.0, source_strength=0.0)

# --- 3. prior and likelihood ---------------------------------------------------
prior = surrDAMH.distributions.PriorIndependentComponents(
    [surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0) for _ in range(no_parameters)]
)
observations = solver_instance.generate_artificial_observations(seed=11)
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=0.03)

# --- 4. configuration -----------------------------------------------------------
conf = surrDAMH.Configuration(
    output_dir=output_dir,
    use_solvers_pool=False,      # solver runs locally on each sampler process
    min_snapshots_to_update=0,
    min_snapshots_initial=0,
    save_snapshots_to_file=True,
)

# problem: solver_instance declares no_parameters/no_observations, matching the local
# variables above; built here (rather than at the run call) so TestData.generate (step 6)
# can use it.
problem = surrDAMH.Problem(prior, likelihood, solver=solver_instance)

# --- 5. surrogate model (neural network) -----------------------------------------
updater = NNUpdater(
    no_parameters=no_parameters,
    no_observations=no_observations,
    hidden_layer_sizes=(16, 16, 16),
    solver="adamw",
    activation="silu",
    learning_rate=1e-4,
    iterations_batch=100,
    loss_target=1e-6,
    device="auto",  # GPU if available, else CPU
    verbose=False,
    batch_size=1024,
    replay_ratio=1.0,
    replay_max_old_samples=4096,
    train_on_added_data=False,
    shuffle_batches=True,
    gradient_clip_norm=2.0,
    weight_decay=1e-3,
)
# restored on the collector rank by Problem.run_sampling(), before the collector loop starts:
surrogate_restart = SurrogateRestart(state_dir=conf.output_dir + "/sampling_output",
                                     mode=SURROGATE_RESTART_MODE)

# --- 6. held-out test data for surrogate-quality monitoring -------------------------
# Only the collector needs it; it writes surrogate_quality_test.csv from it. Generated once
# and reused by every later run against the same output directory.
surrogate_test_data = None
if rank_world == conf.rank_collector:
    try:
        surrogate_test_data = TestData.reuse(conf.output_dir)
    except FileNotFoundError:
        surrogate_test_data = TestData.generate(problem, size=SURROGATE_TEST_SET_SIZE,
                                                seed=SURROGATE_TEST_SET_SEED)
        surrogate_test_data.save(conf.output_dir)
    # log_posterior/weights are filled in by Problem.run_sampling if they are still missing
    print(f"Collector - surrogate test set: {surrogate_test_data.get_size()} points.", flush=True)

# --- 7. sampling stages -------------------------------------------------------------
ham = dict(integrator="dimension_robust", integration_time=2.0)   # exact prior dynamics; trajectory length fixed while the step adapts
list_of_stages = [
    # pCN warm-up on the full model: produces the first snapshots for the surrogate; not counted.
    Stage(algorithm="MH", proposal=PCN(beta=0.2), time_limit=60, burn_in=True),
    # DAMH with a Hamiltonian proposal on the surrogate; the step size is tuned online; not counted.
    Stage(algorithm="DAMH", proposal=Hamiltonian(**ham), time_limit=90, burn_in=True),
    # DAMH with the tuned step kept fixed: these are the samples counted towards the posterior.
    Stage(algorithm="DAMH", proposal=Hamiltonian(adaptive=False, **ham), time_limit=120),
]

# --- 8. run ----------------------------------------------------------------------------
run = problem.run_sampling(
    conf,
    list_of_stages,
    surrogate_updater=updater,
    surrogate_test_data=surrogate_test_data,
    surrogate_restart=surrogate_restart,
)

if rank_world == conf.rank_collector and SAVE_SURROGATE_STATE:
    surrogate_restart.save(updater)

# --- 9. report ---------------------------------------------------------------------------
# called on every rank: rank 0 writes post_processing_output/report_extended.html (including the
# posterior field statistics, because Solver_diffusion_GRF exposes field_builder/coords/
# measurement_points) and summary.csv; the other ranks only wait in the internal barrier.
# field_statistics_max_samples: the field statistics evaluate the solver once per posterior
# state; 20 000 random states keep the report to seconds (all states: minutes per million).
run.write_report(observations=observations, ranking_mode="likelihood", field_statistics_max_samples=20_000)
