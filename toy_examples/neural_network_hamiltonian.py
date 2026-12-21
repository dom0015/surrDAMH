#!/usr/bin/env python3
"""
Hamiltonian proposals on a neural-network surrogate, with an HTML report. Run with:
    mpiexec -n 3 python3 -m mpi4py neural_network_hamiltonian.py
(2 samplers + 1 collector that trains the network; the solver runs inside the samplers.)
Stages: MH warm-up -> DAMH with a tuned Hamiltonian step (both burn-in) -> DAMH with the step and the network fixed (counted).
The posterior of this 2-parameter problem has two separate regions. The proposal is a mixture: a Hamiltonian
component moves inside a region, a second one with a flattened likelihood moves between the regions.
A problem in higher dimension: diffusion_grf.py.
"""
from solver_examples.solver_examples import Solver_illustrative_local

import surrDAMH
from surrDAMH.proposals import Hamiltonian, Mixture
from surrDAMH.stages import Stage

solver = Solver_illustrative_local()                                   # declares no_parameters=2, no_observations=1
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)              # dimension taken from the solver
likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)         # observed data (1 value) and noise sd
problem = surrDAMH.Problem(prior, likelihood, solver=solver)

conf = surrDAMH.Configuration(output_dir="out_neural_network_hamiltonian", use_solvers_pool=False, use_collector=True)
network = surrDAMH.surrogates.NeuralNetworkUpdater(no_parameters=2, no_observations=1, hidden_layer_sizes=(32, 32),
                                                   device="auto")  # trained on the GPU if available, else on the CPU
# exact prior dynamics, only the likelihood gradient is integrated numerically; 20 steps per trajectory
ham = dict(integrator="dimension_robust", num_steps=20)
# flattened likelihood: the trajectory feels only 5 % of the likelihood gradient, so it crosses between the regions;
# the acceptance uses the full likelihood, so the posterior is unchanged. Its step is the one tuned for the first component.
crossing = Hamiltonian(adaptive=False, likelihood_weight=0.05, **ham)
tuned = Mixture([Hamiltonian(**ham), crossing], probabilities=[0.7, 0.3])                   # step size tuned online (dual averaging)
fixed = Mixture([Hamiltonian(adaptive=False, **ham), crossing], probabilities=[0.7, 0.3])   # the tuned step kept fixed
stages = [
    Stage(max_evaluations=1000, burn_in=True),                                   # MH warm-up (adaptive random walk): trains the first network; not counted
    Stage(algorithm="DAMH", proposal=tuned, max_evaluations=1500, burn_in=True),  # the step is tuned, the network is still being trained; not counted
    Stage(algorithm="DAMH", proposal=fixed, max_evaluations=3000,                # nothing changes during this stage: fixed step,
          surrogate_model_updates=False, send_snapshots_to_collector=False),     # ... fixed network; counted towards the posterior
]
run = problem.run_sampling(conf, stages, surrogate_updater=network)
run.write_report(observations=[5.0])                                  # -> out_neural_network_hamiltonian/post_processing_output/report_extended.html
