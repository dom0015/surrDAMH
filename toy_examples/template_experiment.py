#!/usr/bin/env python3
"""
Template for a new experiment: copy this file and edit sections 2-6 for your own problem.
Commented lines show the alternatives. Run from the toy_examples/ directory with:
    mpiexec -n 4 python3 -m mpi4py template_experiment.py
(2 samplers + 1 solvers pool + 1 collector; more processes = more chains.)
Stages: MH warm-up (burn-in) -> DAMH while the surrogate is still being trained -> DAMH with the surrogate fixed.
One chain without MPI: Problem.run_sampling_local, see without_mpi.py.
"""
import solver_examples.solver_spec_examples as solver_spec_examples

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

# --- 2. forward model ---------------------------------------------------------
# G(parameters) -> observations; here a linear map with 2 parameters and 2 observations
# (solver_examples/solver_examples.py::LinearGaussianSolver). A SolverSpec names the file and the class
# of the solver, so that the solvers pool can create it in its own processes.
solver_spec = solver_spec_examples.SolverSpecLinearGaussian()
# Alternative: pass an instance of your own Solver subclass (see own_solver.py); the solver then runs
# inside the samplers and section 4 needs use_solvers_pool=False.
no_parameters, no_observations = 2, 2

# --- 3. prior and likelihood --------------------------------------------------
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0, dim=no_parameters)
# prior = surrDAMH.distributions.Normal(mean=[0.0, 1.0], cov=[[1.0, 0.5], [0.5, 2.0]])   # correlated Gaussian
# prior = surrDAMH.distributions.PriorIndependentComponents([                            # other marginals
#     surrDAMH.distributions.UniformComponent(a=-2.0, b=2.0),
#     surrDAMH.distributions.LognormalComponent(mu=0.0, sigma=1.0)])
# prior = surrDAMH.distributions.FromScipy(scipy.stats.multivariate_normal(mean=[-1.0, 1.0]))  # any scipy.stats distribution (import scipy.stats)
# synthetic observations: the forward model evaluated at chosen "true" parameters; the likelihood adds the noise
observations = surrDAMH.solvers.calculate_artificial_observations(solver_spec=solver_spec, parameters=[0.7, -0.4])
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=0.1)   # observed data and noise sd

# --- 4. configuration ---------------------------------------------------------
conf = surrDAMH.Configuration(
    output_dir="out_template_experiment",   # all outputs are written here
    use_collector=True,                     # one process trains the surrogate; False = no surrogate (MH only)
    use_solvers_pool=True,                  # one process hands the model evaluations to spawned solver processes;
                                            # False = the solver runs inside each sampler
    no_solvers=2,                           # number of spawned solver processes (only with the solvers pool)
    min_snapshots_initial=4,                # model evaluations needed before the first surrogate is built
    min_snapshots_to_update=2,              # further evaluations needed before each surrogate update
    # evaluator_transfer="file",            # hand each new surrogate to the chains through a file instead of an MPI
                                            # message; worth it for a large network with the solver inside the samplers
)

# --- 5. surrogate model -------------------------------------------------------
updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=no_parameters, no_observations=no_observations,
                                                       max_degree=3)   # the degree grows with the data, up to this
# updater = surrDAMH.surrogates.RBFInterpolationUpdater(no_parameters=no_parameters, no_observations=no_observations)
# updater = surrDAMH.surrogates.KDTreeUpdater(no_parameters=no_parameters, no_observations=no_observations,
#                                             no_nearest_neighbors=5)
# updater = surrDAMH.surrogates.NeuralNetworkUpdater(no_parameters=no_parameters, no_observations=no_observations,
#                                                    hidden_layer_sizes=(32, 32), device="auto")  # GPU if available
# Only the neural network provides gradients, which the Hamiltonian proposal needs.

# --- 6. sampling stages -------------------------------------------------------
walk = RandomWalk(scale=0.5)                # fixed step (sd in the prior's standardized coordinates)
# from surrDAMH.proposals import PCN, Hamiltonian, Mixture, Block
# walk = RandomWalk()                       # step and shape tuned online
# walk = RandomWalk(adapt_shape=False)      # only the step size tuned, the shape kept
# walk = PCN(beta=0.2)                      # preconditioned Crank-Nicolson; PCN() tunes beta online
# walk = Mixture([RandomWalk(scale=0.5), RandomWalk(scale=0.05)], probabilities=[0.8, 0.2])  # random choice per iteration
# walk = Block(groups=[[0], [1]], proposals=[RandomWalk(scale=0.5), RandomWalk(scale=0.5)])  # one group of parameters at a time
damh_proposal = walk                        # proposal of the DAMH stages
# damh_proposal = Hamiltonian(integrator="dimension_robust", integration_time=2.0, integration_time_jitter=0.5)
#                                           # needs the network surrogate, so not in the first stage; step tuned online
stages = [
    # MH with the exact model: provides the first training data of the surrogate; not counted in the posterior
    Stage(algorithm="MH", proposal=walk, max_evaluations=500, burn_in=True),   # also: time_limit (seconds)
    # DAMH: the surrogate pre-screens the proposals in sub-chains and is still being trained
    Stage(algorithm="DAMH", proposal=damh_proposal, max_evaluations=1000, subchain_length=5),
    # DAMH with the surrogate fixed: no new versions are installed and no new training data are sent
    Stage(algorithm="DAMH", proposal=damh_proposal, max_evaluations=1000, subchain_length=5,
          surrogate_model_updates=False, send_snapshots_to_collector=False),
]

# --- 7. run -------------------------------------------------------------------
problem = surrDAMH.Problem(prior, likelihood, solver=solver_spec)
run = problem.run_sampling(conf, stages, surrogate_updater=updater)

# --- 8. report ----------------------------------------------------------------
run.write_report(observations=observations)   # -> out_template_experiment/post_processing_output/report_extended.html
