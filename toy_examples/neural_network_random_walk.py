#!/usr/bin/env python3
"""
Neural-network surrogate with a random-walk proposal, with an HTML report. Run with:
    mpiexec -n 4 python3 -m mpi4py neural_network_random_walk.py
(3 samplers + 1 collector that trains the network; the solver runs inside the samplers.)
Stages: MH warm-up (burn-in) -> DAMH while the network is still being trained -> DAMH with the network fixed.
The posterior of this problem has two separate regions and a random-walk chain rarely moves between them;
neural_network_hamiltonian.py samples the same problem with proposals that do.
"""
from solver_examples.solver_examples import Solver_illustrative_local

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

solver = Solver_illustrative_local()                                   # declares no_parameters=2, no_observations=1
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)              # dimension taken from the solver
likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)         # observed data (1 value) and noise sd
problem = surrDAMH.Problem(prior, likelihood, solver=solver)

conf = surrDAMH.Configuration(output_dir="out_neural_network_random_walk", use_solvers_pool=False, use_collector=True)
network = surrDAMH.surrogates.NeuralNetworkUpdater(no_parameters=2, no_observations=1, hidden_layer_sizes=(32, 32),
                                                   device="auto")  # trained on the GPU if available, else on the CPU
walk = RandomWalk(adaptive=False)                                      # the step tuned by the warm-up, kept fixed
stages = [
    Stage(max_evaluations=1000, burn_in=True),                       # MH warm-up (adaptive random walk): trains the first network; not counted
    Stage(algorithm="DAMH", proposal=walk, max_evaluations=1500),    # the network pre-screens the proposals and is still being trained
    Stage(algorithm="DAMH", proposal=walk, max_evaluations=1500,     # the network is fixed: no new versions are installed
          surrogate_model_updates=False, send_snapshots_to_collector=False),  # ... and no new training data are sent
]
run = problem.run_sampling(conf, stages, surrogate_updater=network)
run.write_report(observations=[5.0])                                  # -> out_neural_network_random_walk/post_processing_output/report_extended.html
