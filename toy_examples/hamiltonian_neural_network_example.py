#!/usr/bin/env python3
"""
Hamiltonian proposal on a neural-network surrogate, with an HTML report. Run with:
    mpiexec -n 3 python3 -m mpi4py hamiltonian_neural_network_example.py
(2 samplers + 1 collector that trains the network; the solver runs inside the samplers.)
Stages: MH warm-up -> DAMH with a tuned Hamiltonian step (both burn-in) -> DAMH with that step fixed (the counted samples).
A 2-parameter problem: shows the usage; the advantage of Hamiltonian proposals appears in higher dimension
(see sampling_diffusion_grf.py).
"""
from solver_examples.solver_examples import Solver_illustrative_local

import surrDAMH
from surrDAMH.proposals import Hamiltonian
from surrDAMH.stages import Stage

solver = Solver_illustrative_local()                                   # declares no_parameters=2, no_observations=1
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)              # dimension taken from the solver
likelihood = surrDAMH.distributions.Normal(mean=5.0, sd=1.0)         # observed data (1 value) and noise sd
problem = surrDAMH.Problem(prior, likelihood, solver=solver)

conf = surrDAMH.Configuration(output_dir="out_hamiltonian_neural_network", use_solvers_pool=False, use_collector=True)
network = surrDAMH.surrogates.NeuralNetworkUpdater(no_parameters=2, no_observations=1, hidden_layer_sizes=(32, 32),
                                                   device="auto")  # trained on the GPU if available, else on the CPU
ham = dict(integrator="dimension_robust")                            # exact prior dynamics, only the likelihood gradient is integrated numerically
stages = [
    Stage(max_evaluations=1000, burn_in=True),                       # MH warm-up (adaptive random walk): trains the first network; not counted
    Stage(algorithm="DAMH", proposal=Hamiltonian(**ham), max_evaluations=1500, burn_in=True),  # step size tuned online (dual averaging); not counted
    Stage(algorithm="DAMH", proposal=Hamiltonian(adaptive=False, **ham), max_evaluations=3000),  # carried step kept fixed; counted towards the posterior
]
run = problem.run_sampling(conf, stages, surrogate_updater=network)
run.write_report(observations=[5.0])                                  # -> out_hamiltonian_neural_network/post_processing_output/report_extended.html
