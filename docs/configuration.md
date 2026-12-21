# `Configuration` reference

`surrDAMH.Configuration` holds the run-wide settings. Build it identically on every MPI rank
(the same `Configuration(...)` call in the script every rank runs). `Problem.run_sampling()`
compares the fields marked "yes" below across ranks and aborts the job at start-up if a rank
differs. `use_collector` and `use_solvers_pool` decide the role of each rank; the process
counts are in [`running.md`](running.md).

`no_parameters` and `no_observations` can be left at `None`: `surrDAMH.Problem` resolves them
from `Problem(no_parameters=..., no_observations=...)`, a `Solver` instance, or the
prior/likelihood dimension (`Problem.describe()` shows the source). A value given in
`Configuration` must agree with the resolved one, else the run raises `ValueError`.

"Affects samples" = "yes" means the field can change the samples, the acceptance rate or the
reproducibility of a run; `describe()` marks these fields with `*`.

| Field | Type | Default | Meaning | Affects samples |
|---|---|---|---|---|
| `output_dir` | `str` | required | Root directory of all outputs (`sampling_output/`, `solver_output/`, `post_processing_output/`). | no |
| `no_parameters` | `int\|None` | `None` | Number of parameters; `None`: resolved by `Problem`. | yes |
| `no_observations` | `int\|None` | `None` | Number of observations; `None`: resolved by `Problem`. | yes |
| `use_solvers_pool` | `bool` | `True` | `True`: one rank runs a solvers pool that spawns `no_solvers` solver processes; needs `Problem(solver=SolverSpec(...))`. `False`: the solver runs inside every sampler process (`Solver` instance or `SolverSpec`). | no |
| `no_solvers` | `int` | `2` | Number of spawned solver processes (pool only). | no |
| `solver_maxprocs` | `int` | `1` | MPI processes per spawned solver (pool only). | no |
| `use_collector` | `bool` | `True` | `True`: one rank (the collector) trains the surrogate during the run. `False`: no training; see "Runs without a collector" below. | yes |
| `paths_to_append` | `list[str]\|None` | `None` | Directories appended to `sys.path` here and in the spawned solver processes, for modules the solver imports. `PYTHONPATH` works as well. | no |
| `initial_sample_type` | `"lhs"\|"prior"\|"user_specified"\|"continued"` | `"prior"` | How the first sample of each chain is drawn. All types are seeded, i.e. reproducible. | yes |
| `initial_samples_distribution` | `Distribution\|None` | `None` | Distribution of the first sample for `"user_specified"`, in the prior's internal (standardized) coordinates. Reproducible only if its `rvs()` accepts a `generator` argument. | yes |
| `continued_from_dir` | `str\|None` | `None` | Output directory of an earlier run whose last samples start the chains, for `"continued"` (required then). | yes |
| `lhs_scale` | `float\|ndarray` | `1.0` | Spread of the Latin-hypercube design for `"lhs"`, in prior standard deviations (internal coordinates). | yes |
| `stage_index_offset` | `int` | `0` | Set by `SamplingRun.continue_sampling`; leave at the default. Global index of the first stage of a continued run (stage directory names, seeds). | yes |
| `no_stages_lineage` | `int\|None` | `None` | Set by `SamplingRun.continue_sampling`; leave at the default. Total number of stages of all runs in a continuation lineage (seeds). | yes |
| `lineage_generation` | `int` | `0` | Set by `SamplingRun.continue_sampling`; leave at the default. Generation of a continued run (shifts the seeds). | yes |
| `seed_offset` | `int` | `0` | Non-negative integer added to every seed of the run, for repeated experiments; recorded in `run_manifest.json`. Offsets at least `10 * no_stages * no_samplers` apart (e.g. `100_000 * k`) give disjoint streams. Seeds passed elsewhere (e.g. a surrogate updater's `seed`) are not shifted. | yes |
| `min_snapshots_initial` | `int` | `1` | Snapshots needed before the first surrogate is trained. | yes |
| `min_snapshots_to_update` | `int` | `0` | New snapshots needed before each retraining. `0`: retrain whenever the updater says another pass would change the surrogate (the neural network trains continuously; polynomial, RBF and k-d-tree surrogates are refitted only after new snapshots). | yes |
| `transform_before_surrogate` | `bool` | `False` | `False`: the surrogate works on the internal parameters of the chain; `True`: on the physical parameters the solver receives. | yes |
| `use_surrogate_gradients` | `bool` | `True` | Allow Hamiltonian proposals to use surrogate gradients. Turned off with a warning if the surrogate has no gradients; the effective value is in `run_manifest.json`. | yes |
| `save_snapshots_to_file` | `bool` | `False` | Write every proposal (accepted, rejected, pre-rejected) to `sampling_output/raw_data/<stage>/rank%04d.csv`. | no |
| `transform_before_saving` | `bool` | `True` | `False`: `samples/*.csv` stores internal-space instead of physical parameters. | no |
| `max_collected_snapshots_per_loop` | `int` | `1000` | Maximum number of snapshots the collector receives per loop; this also limits how often the surrogate is retrained. | yes |
| `max_sampler_isend_requests` | `int` | `100` | Size of the sampler's buffer of pending snapshot sends to the collector. | no |
| `max_buffer_size` | `int` | `1 << 30` | Bytes reserved on each sampler for receiving a surrogate (`evaluator_transfer="mpi"` only). The collector raises `RuntimeError` if a surrogate does not fit; raise it for a large network. | no |
| `evaluator_transfer` | `"mpi"\|"file"\|"mpi_pull"` | `"mpi"` | How a new surrogate reaches the chains. `"mpi"`: as the MPI message. `"file"`: written once to `evaluator_transfer_dir`, the message carries only its name; faster for large surrogates, every rank must see the directory under the same path; also keeps the newest surrogate in `sampling_output/surrogate_evaluator.pkl`. `"mpi_pull"`: reserved, raises `NotImplementedError`. See [`running.md`](running.md#evaluator-hand-over-through-a-file). | no (timing only) |
| `evaluator_transfer_dir` | `str\|None` | `None` | Directory for `"file"` transfer (a per-run subdirectory is created and removed at the end). `None`: `<output_dir>/sampling_output/surrogate_versions`. On one node `/dev/shm/...` keeps the files in memory. | no |
| `torch_threads` | `int\|None` | `1` | Torch CPU threads per rank (neural-network surrogate). `None` keeps torch's default (all cores per process), which oversubscribes the node when several ranks use the network. See [`running.md`](running.md#torch-cpu-threads). | no |
| `debug` | `bool` | `False` | Print extra diagnostics: the effective settings on rank 0 at start-up, the initial samples, stage hand-overs and the collector's surrogate updates. | no |

Set by the library, not by the user: `no_samplers`, `rank_collector`, `rank_solvers_pool`,
`sampler_ranks` (from the number of MPI processes) and `continued_samples` (loaded at run start
for `"continued"`). For continuing a run use `SamplingRun.continue_sampling`
([`running.md`](running.md#continuing-a-run)); it sets the initial-sample and lineage fields.

The automatic mode (experimental, [`running.md`](running.md#automatic-mode-experimental)) may set
`initial_sample_type` (to `"lhs"`, only if left at `"prior"`), `use_surrogate_gradients`,
`min_snapshots_initial` and `min_snapshots_to_update` (only if left at their defaults); the
manifest's `"auto"` entry records what it changed.

### `Configuration.describe()` / `Stage.describe()`

Both return the effective settings as `name=value` lines, with `*` on the fields that affect
the samples, after all automatic corrections (e.g. `surrogate_model_updates` resolved,
`use_surrogate_gradients` turned off). `run_sampling_local()` prints them at start-up;
`run_sampling()` prints them on rank 0 when `debug=True`.

## Runs without a collector

Without a collector no surrogate is trained in an MPI run. Stages that need a surrogate
(DAMH, or a `Hamiltonian` proposal) then need a fixed, already trained surrogate passed as
`run_sampling(..., surrogate_evaluator=...)`; without it the run stops at start-up with a
`ValueError` (a `surrogate_updater` is not trained without a collector). MH-only stages work with
any `use_collector`/`use_solvers_pool`.

To run in a single process there are two ways; both need `use_collector=False` and
`use_solvers_pool=False`:

- `Problem.run_sampling_local(conf, stages, surrogate_updater=... | surrogate_evaluator=...)`
  runs one chain without MPI. It accepts a `surrogate_updater` and trains the surrogate in the
  same process, so DAMH with surrogate updates works. Examples: `toy_examples/without_mpi.py`
  (MH then DAMH), `toy_examples/post_processing.py` (MH only).
- `Problem.run_sampling` started with `mpiexec -n 1`: one chain; MH stages work, DAMH and
  Hamiltonian stages only with a fixed `surrogate_evaluator`.
