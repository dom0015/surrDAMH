#!/usr/bin/env python3
"""
Working with the results of a run: summary numbers, own figures saved to files, and the HTML report with own settings. Run with:
    python3 post_processing.py
(one chain in one process, no MPI.)
Stages: four MH stages with different proposal widths on a 3-parameter model, so that there is something to compare.
"""
import os

from solver_examples.solver_spec_examples import SolverSpecNonlinearGeneric

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

# --- sampling -----------------------------------------------------------------
no_parameters, no_observations = 3, 1
solver_spec = SolverSpecNonlinearGeneric(no_parameters=no_parameters, no_observations=no_observations)
prior = surrDAMH.distributions.Normal(mean=2.0, sd=1.0, dim=no_parameters)
observations = surrDAMH.solvers.calculate_artificial_observations(solver_spec=solver_spec, parameters=[3.0, 1.0, 3.0])
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=0.2)

conf = surrDAMH.Configuration(output_dir="out_post_processing", use_collector=False, use_solvers_pool=False,
                              save_snapshots_to_file=True)   # keeps the model outputs for the observation histogram
stages = [Stage(algorithm="MH", proposal=RandomWalk(scale=scale), max_evaluations=1000) for scale in (0.1, 0.5, 1.0, 1.5)]
problem = surrDAMH.Problem(prior, likelihood, solver=solver_spec)
run = problem.run_sampling_local(conf, stages)
# A run finished earlier is loaded without sampling again: run = surrDAMH.SamplingRun.load("out_post_processing")

# --- HTML report with own settings --------------------------------------------
parameter_names = ["stiffness", "density", "damping"]
samples = run.write_report(observations=observations, par_names=parameter_names,
                           stages_to_disp=[1, 2, 3],     # leave the first stage (smallest step) out of the report
                           bins1d=30, bins2d=30)         # -> out_post_processing/post_processing_output/report_extended.html

# --- numbers ------------------------------------------------------------------
# (the table of accepted / rejected counts per stage was printed by write_report and saved to summary.csv)
mean, cov = samples.get_mean_and_cov(stages_to_disp=[1, 2, 3])       # posterior mean and covariance of chosen stages
print("posterior mean:", mean)
print("posterior covariance:\n", cov)
ess = samples.calculate_effective_sample_size(stages_to_disp=[1, 2, 3])
print("effective sample size per parameter:", ess["ess_per_param"] if ess else "not available (chain too short)")

# --- own figures saved to files -----------------------------------------------
figures_dir = os.path.join(conf.output_dir, "post_processing_output")
fig, _ = samples.plot_hist_grid(bins1d=20, bins2d=20, stages_to_disp=[1, 2, 3], par_names=parameter_names)
fig.savefig(os.path.join(figures_dir, "histograms.pdf"), bbox_inches="tight")
for i in range(len(stages)):                                         # one file per stage: compare the proposal widths
    fig, _ = samples.plot_chains(stages_to_disp=[i])
    fig.savefig(os.path.join(figures_dir, f"chains{i}.pdf"), bbox_inches="tight")
    fig, _ = samples.plot_chains(average=True, stages_to_disp=[i])   # cumulative averages
    fig.savefig(os.path.join(figures_dir, f"averages{i}.pdf"), bbox_inches="tight")
fig = samples.hist_observations(no_observations=no_observations, bins=[20], observations=observations)
fig.savefig(os.path.join(figures_dir, "hist_observations.pdf"), bbox_inches="tight")
print("figures saved to", figures_dir)
