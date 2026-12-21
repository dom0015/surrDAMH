# Outputs

A run writes everything under `Configuration.output_dir`: the sampler output in
`sampling_output/`, the report in `post_processing_output/`. Every CSV file has a header row,
and rows are written as they are produced, so a running or killed run can be inspected
(`notes` and `adaptive_stats` are written when a stage ends).

A run into a directory that already holds a run overwrites its files. If the directory holds
per-stage files that the new run would not overwrite (a stage with another name, more chains,
raw data that the new run does not save), the run stops at start-up with a `FileExistsError`
that lists them and writes nothing: delete the directory or use another `output_dir`.

## Layout

```
<output_dir>/
  sampling_output/
    run_manifest.json                      what was run (see "Run manifest")
    samples/<stage>/rank%04d.csv           the chain: multiplicity, par_0..par_{p-1}, log_posterior
    notes/<stage>/rank%04d.csv             counters of the stage, one row per chain
    raw_data/<stage>/rank%04d.csv          every proposal (only with save_snapshots_to_file=True)
    subchain_stats/<stage>/rank%04d.csv    one row per outer iteration (DAMH stages only)
    adaptive_stats/<stage>/rank%04d.csv    adaptation trace (stages whose proposal adapts)
    installations/<stage>/rank%04d.csv     installed surrogate versions (Stage.installation only)
    versions/<stage>/rank%04d.csv          received surrogate versions (Stage.installation only)
    carry_over/<stage>.npz                 tuned proposal state handed to the next stage
    last_sample/<stage>/rank%04d.npz       last state of each chain
    surrogate_quality.csv                  surrogate error on new snapshots (collector only)
    surrogate_quality_test.csv             surrogate error on a held-out set (collector + test data only)
    surrogate_test_data.npz                held-out set (automatic mode, continue_sampling, TestData.save)
    surrogate_checkpoint.pt + surrogate_training_data.npz   surrogate state (see "Surrogate files")
    surrogate_evaluator.pkl                newest surrogate evaluator (evaluator_transfer="file" only)
    reference_cov_<hex>.npy                PCN(reference_cov=...) matrices
  solver_output/rank<k>/                   scratch directory of a solver built from a SolverSpec (created on first use)
  post_processing_output/
    report_extended.html, summary.csv      (write_report)
    best_fit_solver_visualization_*.png    (write_report, if the solver has visualize_solution)
    selection.json                         which chains form the posterior (see "Selection mask")
```

`<stage>` is `alg%04d_<MH|MH-adaptive|DAMH|DAMH-SMU>` (`-adaptive`: adaptive proposal; `-SMU`:
surrogate updated during the stage), e.g. `alg0001_DAMH-SMU`; the index is the stage's position
in the run, or in the whole lineage for a continued run. `rank%04d` is the chain's MPI rank
(`rank0000` in a local run). `p` = `no_parameters`, `m` = `no_observations`.

A stage with `Stage(save_to_file=False)` writes no `samples`, `notes`, `subchain_stats`,
`adaptive_stats`, `installations` or `versions` file; `raw_data`, `carry_over` and
`last_sample` are still written. The report has no per-stage section for such a stage.

### `samples/<stage>/rank%04d.csv`

| column | meaning |
|---|---|
| `multiplicity` | number of chain iterations spent in this state |
| `par_0 .. par_{p-1}` | the state, in physical coordinates (internal ones if `Configuration.transform_before_saving=False`) |
| `log_posterior` | log-likelihood + log-prior of the state, in the chain's internal coordinates, up to an additive constant |

**The rows are compressed.** A row is written only when the chain leaves a state (and once at
the end of the stage), so each row is a distinct state and `multiplicity` counts how many
iterations the chain stayed in it (1 + the proposals rejected or pre-rejected from it). The rows
are **not** equally weighted samples: weight every statistic by `multiplicity`, or expand the
rows with `np.repeat(rows, multiplicity, axis=0)` to get the chain. Example in
"Reading a run".

The state a stage starts from was already written by the previous stage (as its last state,
or after an `is_excluded` stage as that stage's first state). It is counted once: the first row
of the later stage does not count it again, so its `multiplicity` is one less and can be 0.
Hence per chain, with the `notes` counters:

- first stage of a run, or a stage after a `save_to_file=False` stage:
  `sum(multiplicity) == accepted + rejected + pre-rejected + 1`;
- a stage whose previous stage wrote samples (also the first stage of a continued run):
  `sum(multiplicity) == accepted + rejected + pre-rejected`.

### `notes/<stage>/rank%04d.csv`

One row per chain, written at the end of the stage.

| column | meaning |
|---|---|
| `accepted`, `rejected`, `pre-rejected`, `sum` | outer iterations by outcome, and their sum; `pre-rejected` = DAMH iterations whose surrogate sub-chain accepted no step, so the exact model was not called |
| `seed` | the stage's seed of this chain |
| `out_of_bounds` | proposals outside the prior bound (`Problem(prior_bound=...)`), rejected without evaluation; outer MH proposals (also counted in `rejected`) and DAMH sub-chain steps |
| `exact_steps`, `exact_accepted` | exact steps of `Stage.exact_step_probability` (experimental), all and accepted |
| `audited`, `audit_hidden` | pre-rejected proposals evaluated with the exact model (`Stage.audit_prerejected`, experimental), and those with exact minus surrogate log-likelihood above 5 |
| `polyak_updates` | evaluators averaged into the installed one (`Stage.polyak_averaging`, experimental) |
| `tempered_skipped` | only for a tempered `Hamiltonian` proposal: trajectories too short to temper |
| `installations`, `versions_received` | only with `Stage.installation` (experimental): surrogate versions installed and received during the stage |

### `raw_data/<stage>/rank%04d.csv`

Written only with `Configuration(save_snapshots_to_file=True)`. One row per proposal, with the
same columns in every stage and NaN where a value does not exist:

| column | meaning |
|---|---|
| `state_type` | `accepted`, `rejected`, `prerejected`, or `audited` (an exact evaluation of a pre-rejected proposal, experimental; not a chain state) |
| `par_0 .. par_{p-1}` | the proposed parameters (coordinates as in `samples`) |
| `solver_tag` | the solver's status; `< 0` = failure. `-2`: the proposal was not finite, the solver was not called. `-3`: the proposal was outside the prior bound, nothing was evaluated |
| `obs_0 .. obs_{m-1}` | exact model observations; NaN for `prerejected` rows |
| `obs_approx_0 .. obs_approx_{m-1}` | surrogate observations; NaN where no surrogate value exists (MH stages) |
| `log_likelihood` | the log-likelihood the decision used: exact for `accepted`/`rejected`/`audited`, surrogate for `prerejected` |
| `log_prior` | log-prior of the proposal |

A `prerejected` row repeats the current state with its surrogate values. Use the rows with
`state_type != "prerejected"` when you need exact model values. In a stage with
`use_only_surrogate=True` the surrogate is the model, so its values are in `obs_*`.

### `subchain_stats/<stage>/rank%04d.csv` (DAMH stages)

One row per outer iteration: `iteration, subchain_max_length, subchain_accepted,
subchain_acceptance_rate, correction_log_ratio, outer_proposed_changed, outer_accepted,
rank_world, kernel`. `subchain_max_length` holds `Stage.subchain_length`;
`outer_proposed_changed` is 1 when the sub-chain accepted at least one step; `kernel` is
0 for a delayed-acceptance iteration and 1 for an exact step (experimental). For a `Mixture`
proposal a last column `component` gives the mixture component used (`-1` for an exact step).

### `adaptive_stats/<stage>/rank%04d.csv`

One row per adaptation period (10 updates by default), only for a stage whose proposal adapts.
Columns, each row ending with `rank_world`:

| proposal | columns |
|---|---|
| adaptive `RandomWalk` | `n, mean_acceptance_probability, log_sigma, trace_C_over_d, shrinkage_delta` |
| adaptive `PCN` | `n, mean_acceptance_probability, beta` |
| adaptive `Hamiltonian` | `m, mean_acceptance_probability, log_step_size, log_step_size_bar`, plus `num_steps` with `integration_time` |

In a DAMH stage `mean_acceptance_probability` is the mean of the sub-chain acceptance
probabilities. For the random walk, `trace_C_over_d` and `shrinkage_delta` are NaN while the
covariance is not re-estimated (too few states, or `RandomWalk(adapt_shape=False)`). For a
`Block` or `Mixture` the file holds the trace of the first adaptive component.

### `installations/` and `versions/` (experimental)

Only with `Stage.installation`. Columns `iteration, version, collector_version`. `versions/`
has one row per surrogate version the chain received, `installations/` one per version it
installed. `version` counts the versions received during the stage; `collector_version` is the
version number of the evaluator (`-1` if it has none).

### `carry_over/<stage>.npz` and `last_sample/<stage>/rank%04d.npz`

`carry_over/<stage>.npz` is written once per stage (shared by all chains). Keys
`carry_over__<key>` hold what the next stage (or a continued run) starts from: the tuned step
(`scale`, `beta` or `step_size`), for a Hamiltonian also `dual_averaging` and
`hamiltonian_mass`, and the pooled posterior statistics (`posterior_statistics`,
`posterior_statistics_n_seen`). Keys `summary__<key>` are for display only. For a `Mixture`
the summary keys are prefixed `summary__component<k>.`.

`last_sample/<stage>/rank%04d.npz` holds `parameters` (the chain's last state, internal
coordinates) and `no_parameters`; a continuation starts from it.

### Surrogate files

- `surrogate_quality.csv`: `snapshots_total, batch_size, rmse, max_abs_error,
  error_bias_norm, error_cov_trace`. One row per batch of new snapshots received by the
  collector: the error of the current evaluator on that batch before it is used for training.
  The last two columns describe its error model (experimental), NaN without one.
- `surrogate_quality_test.csv`: `update_index, snapshots_total, n_test, max_log_posterior, rmse,
  max_abs_error, weighted_rmse, weighted_mean_abs_error, weighted_ess`. One row per retrained
  evaluator, measured on the held-out set (`surrogate_test_data=` of `run_sampling`); the
  weighted columns use the set's posterior weights.
- `surrogate_checkpoint.pt` + `surrogate_training_data.npz`: the updater's state. Written at
  the end of a run made by `continue_sampling`, or by `SurrogateRestart(state_dir).save(updater)`.
  `continue_sampling` restores it by default (see [`running.md`](running.md)).
- `surrogate_evaluator.pkl`: with `evaluator_transfer="file"` and a collector, the newest
  evaluator, updated during the run. It is not the training state. Load it with
  `surrDAMH.modules.evaluator_transfer.load_evaluator_backup(output_dir)`; it takes parameters in
  the space the surrogate was trained in (`Configuration.transform_before_surrogate`). With the
  default `evaluator_transfer_dir`, version files exist in `sampling_output/surrogate_versions/`
  only during the run.

## Run manifest (`run_manifest.json`)

Written at the start of the run and completed at its end. `read_run` and `Samples` refuse a
directory without it. Keys a user is likely to need:

| key | content |
|---|---|
| `format_version` | output format, `2`; another value is refused by the readers |
| `surrdamh_version`, `python_version`, `package_versions`, `git`, `hostname` | provenance |
| `runner` | `"mpi"` or `"local"` |
| `created_at`, `finished_at` | timestamps (`finished_at` is missing if the run did not finish) |
| `configuration` | every `Configuration` field, with the resolved `no_parameters`, `no_observations` |
| `stages` | every `Stage` field of every stage, with its proposal spec |
| `prior`, `likelihood`, `problem`, `solver`, `surrogate` | summaries of the inputs; `problem` holds the sizes and the prior bound |
| `seeds` | the seed formula and every per-rank, per-stage seed; `initial_sample_reproducible` |
| `mpi` | process layout (`null` for a local run) |
| `unverified_options` | options the library changed or could not apply, e.g. disabled surrogate gradients |
| `proposal_resolution` | per stage, how the proposal was built (start step, mass source, posterior-statistics counts) |
| `continued_from` | for `initial_sample_type="continued"`: the source directory and its manifest |
| `lineage` | only for a run made by `continue_sampling` (below) |
| `auto` | only for a run of the automatic mode (experimental): the resolved plan (`mode`, `budget`/`time_limit`, warm-up, chunks, settings, `notes` with the reasons). Its numbers are placeholders that have not been validated. Also `SamplingRun.auto` |

`lineage` keys: `continued_from` (previous run), `generation` (0, 1, 2, ...), `dirs` (all runs,
oldest first), `same_problem` (this run sampled the previous run's `Problem`),
`same_problem_lineage`, `chains`, `stage_index_offset`, `no_stages_lineage`,
`initial_sample_is_carried_over`.

## Reading a run

### `read_run`

```python
import numpy as np
import surrDAMH

run = surrDAMH.read_run("out_my_run")         # the directory that CONTAINS sampling_output/
run.stage_names                                # ['alg0000_MH-adaptive', 'alg0001_DAMH-SMU', ...]
i = run.stage_names.index("alg0001_DAMH-SMU")
rows = np.vstack(run.samples[i])               # all chains of the stage, (n, 2 + p)
multiplicity = rows[:, 0].astype(int)
x = rows[:, 1:1 + run.no_parameters]

mean = np.average(x, axis=0, weights=multiplicity)
cov = np.cov(x, rowvar=False, fweights=multiplicity)
chain0 = np.repeat(run.samples[i][0][:, 1:1 + run.no_parameters],
                   run.samples[i][0][:, 0].astype(int), axis=0)   # chain 0, one row per iteration
```

`RunData` fields, all per-stage lists in stage order: `samples[stage][chain]` (NumPy arrays),
`notes[stage]`, `subchain_stats[stage]` and `adaptive_stats[stage]` (pandas DataFrames; the
last two are `None` where the stage wrote none; a `save_to_file=False` stage has an empty
`samples` list and an empty `notes` frame), `raw_data[stage][chain]` (DataFrames, `None`
without snapshots),
`carry_over[stage]` (`(carry_over, summary)` dict pair), `last_sample[stage_name]`
(`(chains, p)` array), and `surrogate_quality`, `surrogate_quality_test`, `manifest`.
`read_run(output_dir, load_raw_data=False)` skips `raw_data`, the largest output.
`surrDAMH.post_processing.read_lineage(output_dir)` reads a continued run together with the runs
it continues, stages concatenated oldest first.

A directory without `run_manifest.json`, with another `format_version`, or with a CSV header
that does not match raises `surrDAMH.RunFormatError`.

### `Samples` and `write_report`

`surrDAMH.post_processing.Samples(no_parameters, samples_dir)` (`samples_dir`: the run's
`output_dir`) loads a run for statistics and
plots (`get_mean_and_cov`, `calculate_effective_sample_size`, `calculate_gelman_rubin`,
`plot_hist_grid`, `plot_chains`, ...; see `toy_examples/post_processing.py`). Per stage,
`samples.list_of_stages[i]` holds `samples_compressed[chain]`, `weights[chain]` (the
multiplicities) and `samples[chain]` (decompressed).

Built this way, `Samples` applies no selection: its `posterior_view()` contains every stage,
including burn-in stages. `Samples(..., selection=True)` applies
`post_processing_output/selection.json` (created with the defaults if missing), as
`run.write_report()` does.

`run.write_report(...)` writes `report_extended.html` and `summary.csv` and returns the
`Samples` object with every chain loaded; its `.posterior_view()` is what the report's pooled
sections used. In an MPI script call it on every rank, like `run_sampling`: rank 0 writes the
report, the other ranks wait and get `None`; a call on rank 0 only does not return.
For a finished run, `surrDAMH.SamplingRun.load(output_dir, problem=None)`
rebuilds the run object; pass `problem=` to get the report sections that need the prior or the
solver (prior overlay, parameter names, posterior field statistics, best-fit visualization).

For a run made by `continue_sampling`, `include_previous` (of `write_report` and `Samples`)
decides what is loaded: `None` (default) the whole lineage if `same_problem` holds for every
link, else this run only; `True` the whole lineage; `False` this run only.

## Selection mask (`selection.json`)

`post_processing_output/selection.json` decides which chains of which stages form the
posterior (the pooled statistics, histograms, ESS, R-hat, best fits, field statistics). Every
stage and chain is still shown in the per-stage sections and in `summary.csv`.

```json
{"posterior": {"alg0000_MH-adaptive": [0, 0], "alg0001_DAMH-SMU": [1, 1]},
 "note": "..."}
```

- `posterior[stage][c]`: 1 = chain `c` (the `rank%04d` file number) of that stage is in the
  posterior, 0 = it is not. One key per stage.
- `runs` (only for a lineage of several runs): the run directories, for information.
- `drop_first_rows` (optional, never written by default), e.g. `{"alg0001_DAMH-SMU": [5, 0]}`:
  leading compressed rows of each chain to leave out of the posterior.

`write_report()` creates the file on its first call with every chain set to 1, except stages
with `Stage.burn_in=True` or `Stage.is_excluded=True` (0), and reads it on every later call. To
change the posterior, edit the file and re-run:

```python
import surrDAMH
surrDAMH.SamplingRun.load("out_my_run").write_report()
```

`write_report(selection=<path>)` uses another file; `write_report(selection=False)` puts every
chain in the posterior. If no chain of the reported stages is in the posterior, `write_report`
raises `ValueError`. For a lineage the file is in the newest run's directory.

## Report and `summary.csv`

`report_extended.html` opens with the run configuration and a table of the stages, then:
1 Summary Statistics, 2 Overall Analysis (the posterior chains), 3 Individual Stage Analysis,
4 Convergence Diagnostics, 5 Proposal Adaptation, 6 Surrogate Model Quality, 7 Observation
Histograms, the best-fit solver visualization, and "Selection and re-run" (the mask and the
re-run command). Sections are collapsed when the file opens ("Expand all" button). The posterior
field statistics call the solver once per posterior state; set
`write_report(field_statistics_max_samples=N)` to use a random subset of N states.

`summary.csv` has one row per reported stage: the `notes` counters summed over all chains
(except `seed`), `subchain_acc_rate`, `subchain_move_rate`, `outer_acc_given_move`,
`ratio_eval`, `autocorr`, `CpUS`, and `chains_in_posterior` (e.g. `"2/4"`). Its `autocorr` and
`CpUS` use all chains of the stage, while the report's CpUS and diagnostics use the posterior
chains only, so the two can differ.
