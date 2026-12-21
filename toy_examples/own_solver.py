#!/usr/bin/env python3
"""
A user-written Solver evaluated inside the samplers, with a polynomial surrogate, with an HTML report. Run with:
    mpiexec -n 4 python3 -m mpi4py own_solver.py
(3 samplers + 1 collector that fits the surrogate; the solver runs inside the samplers.)
Stages: MH warm-up (burn-in) -> DAMH with surrogate updates -> DAMH with the surrogate fixed.
"""
import numpy as np
import numpy.typing as npt

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage


class Own_solver(Solver):
    def __init__(self, solver_id: int = 0, output_dir: str | None = None) -> None:
        self.no_parameters = 2
        self.no_observations = 1

    def set_parameters(self, parameters: npt.NDArray) -> None:
        self.x = parameters[0]
        self.y = parameters[1]

    def get_observations(self) -> npt.NDArray:
        res = (self.x**2-self.y)*(np.log((self.x-self.y)**2+1))
        return np.array([res])  # shape (no_observations,), as the Solver contract asks


solver_instance = Own_solver()                                         # 2 parameters, 1 observation
conf = surrDAMH.Configuration(output_dir="out_own_solver", use_solvers_pool=False)  # a local solver instance: evaluated on the samplers
updater = surrDAMH.surrogates.PolynomialSklearnUpdater(no_parameters=solver_instance.no_parameters,
                                                        no_observations=solver_instance.no_observations)

prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)              # dimension taken from the solver
observations = surrDAMH.solvers.calculate_artificial_observations(solver_instance=solver_instance, parameters=[-2, 2])
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=1.0)  # additive Gaussian noise

stages = [
    Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=500, burn_in=True),     # builds the first surrogate; not counted
    Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=500, surrogate_model_updates=True),   # surrogate pre-screens and is updated
    Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=500, surrogate_model_updates=False),  # surrogate used, not updated
]

problem = surrDAMH.Problem(prior, likelihood, solver=solver_instance)
run = problem.run_sampling(conf, stages, surrogate_updater=updater)
run.write_report(observations=observations)                          # -> out_own_solver/post_processing_output/report_extended.html
