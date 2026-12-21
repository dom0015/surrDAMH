#!/usr/bin/env python3
"""
Continuing a run with SamplingRun.continue_sampling (see docs/running.md), with an HTML report. Run with:
    mpiexec -n 3 python3 -m mpi4py continue_sampling.py
(2 samplers + 1 collector that fits the polynomial surrogate; the solver runs inside the samplers.)
Stages: run A: MH (adaptive random walk) -> DAMH with surrogate updates; run B: DAMH with surrogate updates.
"""
import os

from mpi4py import MPI

from solver_examples.solver_examples import Solver_illustrative_local

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage
from surrDAMH.surrogates import PolynomialSklearnUpdater

solver_instance = Solver_illustrative_local()                          # declares no_parameters=2, no_observations=1
prior = surrDAMH.distributions.Normal(mean=0.0, sd=1.0)              # dimension taken from the solver
observations = surrDAMH.solvers.calculate_artificial_observations(solver_instance=solver_instance, parameters=[-2, 2])
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=1.0)
problem = surrDAMH.Problem(prior, likelihood, solver=solver_instance)

comm_world = MPI.COMM_WORLD
rank_world = comm_world.Get_rank()

# --- run A: adaptive MH -> DAMH with surrogate updates -> out_continue_example_a ---
conf_a = surrDAMH.Configuration(output_dir="out_continue_example_a", use_solvers_pool=False, use_collector=True)
updater_a = PolynomialSklearnUpdater(no_parameters=solver_instance.no_parameters,
                                    no_observations=solver_instance.no_observations)
stages_a = [
    Stage(algorithm="MH", proposal=RandomWalk(adaptive=True), max_evaluations=800),                        # tunes the step while the first surrogate is built
    Stage(algorithm="DAMH", proposal=RandomWalk(), max_evaluations=1500, subchain_length=5),                # surrogate updates are on by default for DAMH
]
run_a = problem.run_sampling(conf_a, stages_a, surrogate_updater=updater_a)

# A plain run does not save its surrogate; save it explicitly (on the collector rank, which holds it) so that run B can restore it.
if rank_world == conf_a.rank_collector:
    surrDAMH.SurrogateRestart(state_dir=os.path.join(conf_a.output_dir, "sampling_output")).save(updater_a)
comm_world.Barrier()  # all ranks wait until the file exists

# --- run B: continues run A -> out_continue_example_b ---
# Do not set the continuation options on conf_b (initial_sample_type, continued_from_dir, ...): continue_sampling sets them.
conf_b = surrDAMH.Configuration(output_dir="out_continue_example_b", use_solvers_pool=False, use_collector=True)
stages_b = [
    Stage(algorithm="DAMH", proposal=RandomWalk(), max_evaluations=1500, subchain_length=5),  # RandomWalk() starts from run A's tuned scale
]
run_b = run_a.continue_sampling(conf_b, stages_b)
# Reused from run A: the last state of every chain, the tuned proposal scale, the saved surrogate (no new MH warm-up needed),
# and the stage numbering (run B's stage is alg0002_..., not alg0000_...).

# selection.json (next to the report) lists which samples the report used per stage and chain; edit it and call
# surrDAMH.SamplingRun.load("out_continue_example_b").write_report() to re-run the post-processing (docs/outputs.md).
run_b.write_report(observations=observations)                         # -> out_continue_example_b/post_processing_output/report_extended.html
