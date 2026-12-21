#!/usr/bin/env python3
"""
Smallest run: plain MH on a solver specification, no surrogate. Run with:
    mpiexec -n 2 python3 -m mpi4py minimal_example.py
(1 sampler + 1 solvers pool, which spawns the solver process; no collector. More processes = more chains.)
"""
from solver_examples.solver_spec_examples import SolverSpecExample1

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

solver_spec = SolverSpecExample1()
conf = surrDAMH.Configuration(output_dir="out_minimal_example", use_collector=False, no_solvers=1)
prior = surrDAMH.distributions.PriorIndependentComponents([
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
])
# mean=[5.0], not the scalar 5.0: a SolverSpec does not declare no_observations, so the length of `mean` supplies it.
likelihood = surrDAMH.distributions.Normal(mean=[5.0], sd=1.0)

stages = [
    Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=500),
]

problem = surrDAMH.Problem(prior, likelihood, solver=solver_spec)
run = problem.run_sampling(conf, stages)
