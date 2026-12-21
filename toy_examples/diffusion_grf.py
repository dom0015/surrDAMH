#!/usr/bin/env python3
"""
Hamiltonian proposal in 20 dimensions: diffusion equation with a Gaussian-random-field coefficient. Needs FEniCSx/dolfinx. Run with:
    mpiexec -n 4 python3 -m mpi4py diffusion_grf.py
(3 samplers + 1 collector that trains the network; the solver runs inside the samplers.)
Stages: pCN warm-up -> DAMH with a tuned Hamiltonian step (both burn-in) -> DAMH with that step fixed (counted).
Also shows a held-out surrogate test set, surrogate restart and the extended HTML report with field statistics.
"""
from mpi4py import MPI

import surrDAMH
from surrDAMH import SurrogateRestart, TestData
from surrDAMH.proposals import Hamiltonian, PCN
from surrDAMH.stages import Stage
from surrDAMH.surrogates import NeuralNetworkUpdater as NNUpdater

# --- 1. knobs ----------------------------------------------------------------
output_dir = "out_diffusion_grf"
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

# --- 2. forward model --------------------------------------------------------
from solver_examples.diffusion_grf_solver import Solver_diffusion_GRF  # noqa: E402  (needs FEniCSx)

solver_instance = Solver_diffusion_GRF(
    xa=-1.0, xb=1.0, ya=-1.0, yb=1.0, nx=20, ny=20, solver_id=rank_world, output_dir=None,
    sleep_time=0.0, covariance_type='squared_exponential', length_scale=0.1, sigma=0.5, nu=1.0,
    no_parameters=no_parameters, observations_per_dim=observations_per_dim,
    positivity_transform_factor=1.0, u_left=1.0, u_right=0.0, source_strength=0.0)

# --- 3. prior and likelihood -------------------------------------------------
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)  # dimension taken from the solver instance
observations = solver_instance.generate_artificial_observations(seed=11)
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=0.03)

# --- 4. configuration --------------------------------------------------------
conf = surrDAMH.Configuration(
    output_dir=output_dir,
    use_solvers_pool=False,      # solver runs locally on each sampler process
    min_snapshots_to_update=0,
    min_snapshots_initial=0,
    save_snapshots_to_file=True,
)

# built here, not at the run call, because TestData.generate (section 6) needs it
problem = surrDAMH.Problem(prior, likelihood, solver=solver_instance)

# --- 5. surrogate model (neural network) -------------------------------------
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
# restored on the collector rank by run_sampling; mode "none" starts cold
surrogate_restart = SurrogateRestart(state_dir=conf.output_dir + "/sampling_output",
                                     mode=SURROGATE_RESTART_MODE)

# --- 6. held-out test data (surrogate quality) -------------------------------
# Only the collector needs it (it writes surrogate_quality_test.csv); generated once, reused by later runs with the same output_dir.
surrogate_test_data = None
if rank_world == conf.rank_collector:
    try:
        surrogate_test_data = TestData.reuse(conf.output_dir)
    except FileNotFoundError:
        surrogate_test_data = TestData.generate(problem, size=SURROGATE_TEST_SET_SIZE,
                                                seed=SURROGATE_TEST_SET_SEED)
        surrogate_test_data.save(conf.output_dir)
    print(f"Collector - surrogate test set: {surrogate_test_data.get_size()} points.", flush=True)

# --- 7. sampling stages ------------------------------------------------------
# exact prior dynamics; trajectory length T = 2 kept while the step adapts; jitter: every trajectory has the length T u, u ~ Uniform(0.5, 1.5)
ham = dict(integrator="dimension_robust", integration_time=2.0, integration_time_jitter=0.5)
stages = [
    # pCN warm-up on the full model: produces the first snapshots for the surrogate; not counted.
    Stage(algorithm="MH", proposal=PCN(beta=0.2), time_limit=60, burn_in=True),
    # DAMH with a Hamiltonian proposal on the surrogate; the step size is tuned online; not counted.
    Stage(algorithm="DAMH", proposal=Hamiltonian(**ham), time_limit=90, burn_in=True),
    # DAMH with the tuned step kept fixed: these are the samples counted towards the posterior.
    Stage(algorithm="DAMH", proposal=Hamiltonian(adaptive=False, **ham), time_limit=120),
]

# --- 8. run ------------------------------------------------------------------
run = problem.run_sampling(
    conf,
    stages,
    surrogate_updater=updater,
    surrogate_test_data=surrogate_test_data,
    surrogate_restart=surrogate_restart,
)

if rank_world == conf.rank_collector and SAVE_SURROGATE_STATE:
    surrogate_restart.save(updater)

# --- 9. report ---------------------------------------------------------------
# -> out_diffusion_grf/post_processing_output/report_extended.html. Call on every rank (rank 0 writes the report).
# It includes posterior field statistics, which evaluate the solver once per posterior state:
# field_statistics_max_samples limits them to 20 000 random states.
run.write_report(observations=observations, ranking_mode="likelihood", field_statistics_max_samples=20_000)
