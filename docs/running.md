# Running

Installation (Docker, pip, or the minimal set without MPI and PyTorch): see
[`README.md`](../README.md#installation).

## `Problem` and runs

Build a `surrDAMH.Problem(prior, likelihood, solver)` once (`solver` is a `Solver` instance or a
`SolverSpec`; `problem.describe()` prints the resolved sizes, see
[`configuration.md`](configuration.md)). Then run it:

```python
problem = surrDAMH.Problem(prior, likelihood, solver)
run = problem.run_sampling(conf, stages, surrogate_updater=updater)        # MPI; call on every rank
# or one chain in one process, without MPI:
run = problem.run_sampling_local(conf, stages, surrogate_updater=updater)
run.write_report(observations=...)                                        # after an MPI run: also on every rank
```

By default the prior is truncated to a box of `prior_bound=8.0` scales around its centre
(`Problem(..., prior_bound=None)` for the unbounded prior; see
[`concepts.md`](concepts.md#bounded-prior-prior_bound)).

Both calls return a `SamplingRun` (`.problem`, `.conf`, `.stages`, `.output_dir`,
`.write_report(...)`, `.continue_sampling(...)`). Examples: `toy_examples/minimal_example.py`
(`run_sampling`), `toy_examples/without_mpi.py` and `toy_examples/post_processing.py`
(`run_sampling_local`).

## Process counts and roles

`Configuration` assigns the MPI roles from the size of `MPI.COMM_WORLD` (`size`) and two flags:

| `use_collector` | `use_solvers_pool` | sampler ranks | solvers-pool rank | collector rank | minimum `size` |
|---|---|---|---|---|---|
| `True` (default) | `True` (default) | `0 … size-3` | `size-2` | `size-1` | 3 |
| `True` | `False` | `0 … size-2` | – (solver inside each sampler) | `size-1` | 2 |
| `False` | `True` | `0 … size-2` | `size-1` | – (no surrogate training) | 2 |
| `False` | `False` | `0 … size-1` | – | – | 1 |

For example, `mpiexec -n 4` with the defaults gives 2 samplers, the solvers pool and the
collector; `mpiexec -n 2` with `use_collector=False` gives 1 sampler and the solvers pool. Too few
processes raise an `AssertionError` when `Configuration` is built.

Each sampler rank runs one MCMC chain. The solvers-pool rank spawns `no_solvers` (default 2)
solver processes, each with `solver_maxprocs` (default 1) MPI processes; they are not counted in
`size`. The solvers pool needs `Problem(solver=SolverSpec(...))`; a `Solver` instance works only
with `use_solvers_pool=False`. See [`configuration.md`](configuration.md#runs-without-a-collector)
for which stage types each combination supports.

## `mpiexec` vs `python -m mpi4py`

```bash
mpiexec -n 4 python3 -m mpi4py my_experiment.py
```

`-m mpi4py` installs mpi4py's exception hook. In addition, SurrDAMH itself catches an uncaught
exception on any rank (sampler, collector, solvers pool or a spawned solver process), prints the
traceback and calls `MPI.COMM_WORLD.Abort(1)`, so the job stops instead of hanging.
`KeyboardInterrupt` and `SystemExit` are passed on unchanged.

## Single process / no MPI at all

`import surrDAMH` and `Problem.run_sampling_local` work without mpi4py and without an MPI
library. `run_sampling`, `run_sampling_auto` and `SamplingRun.continue_sampling` then raise a
`RuntimeError` that names the cause. PyTorch is needed only for the neural-network surrogate.

`problem.run_sampling_local(conf, stages, surrogate_updater=None, surrogate_evaluator=None)` runs
one chain in this process and reproduces chain 0 of an MPI run with the same configuration (same
seeds, same output files). `conf` must have `use_collector=False` and `use_solvers_pool=False`.
A `surrogate_updater` is trained in the same process (DAMH with surrogate updates); a
`surrogate_evaluator` is a fixed surrogate. A `SolverSpec` is instantiated in this process.

`run_sampling` also runs under a single rank (`mpiexec -n 1`, both flags `False`), but there DAMH
stages need a fixed `surrogate_evaluator=`, since no collector trains a surrogate.

## Continuing a run

`SamplingRun.continue_sampling(_local)` continues a finished run (returned by
`run_sampling(_local)`, or rebuilt by `SamplingRun.load(output_dir, problem)`) with new stages:

```python
run_b = run_a.continue_sampling(conf_b, stages_b,
                                chains="continue",           # "continue" | "prior" | "lhs"
                                problem=None,                # a different Problem with the same sizes
                                surrogate_updater=None, surrogate_evaluator=None,
                                surrogate_initial_training_data=None, surrogate_test_data=None,
                                surrogate_restart=None)      # MPI, collective like run_sampling
run_b = run_a.continue_sampling_local(conf_b, stages_b, chains="continue", problem=None,
                                      surrogate_updater=None, surrogate_evaluator=None)
```

`conf_b` is a fresh `Configuration` with its own `output_dir` (different from every directory of
the lineage). Leave `initial_sample_type`, `continued_from_dir`, `stage_index_offset`,
`no_stages_lineage` and `lineage_generation` at their defaults: `continue_sampling` sets them
(`ValueError` otherwise). What is carried over:

- **Chain states** (`chains="continue"`, default): every chain starts from the last state of
  `run_a` (`sampling_output/last_sample/`). `run_a` must have at least as many chains as `conf_b`
  (extra ones are dropped with a warning). `"prior"` / `"lhs"` draw new starting points instead.
- **Tuned proposals**, for every `chains`: `RandomWalk()`, `PCN(beta=None)` and
  `Hamiltonian(step_size=None)` in the first stage start from the values adapted earlier in the
  lineage, together with the pooled posterior statistics (dropped when `problem=` is given).
- **Surrogate**, if neither `surrogate_updater` nor `surrogate_evaluator` is given: a surrogate
  state saved in `run_a`'s `sampling_output/` (`surrogate_checkpoint.pt` +
  `surrogate_training_data.npz`) is restored, so a DAMH first stage needs no MH warm-up; with
  `use_collector=False` it becomes a fixed evaluator. Only `NeuralNetworkUpdater` and
  `PolynomialSklearnUpdater` can save their state. A continued run saves its surrogate state at
  the end automatically; a plain run does not, so save it yourself on the collector rank:

  ```python
  if MPI.COMM_WORLD.Get_rank() == conf_a.rank_collector:
      surrDAMH.SurrogateRestart(state_dir=os.path.join(conf_a.output_dir, "sampling_output")).save(updater)
  ```

  Training data without a checkpoint raise `ValueError` naming the fix.
- **Held-out test data** saved in `run_a` (MPI only), unless `surrogate_test_data=` is given.

Stage directories are numbered after all earlier stages of the lineage (`alg0002_...` after a
two-stage run), and all seeds are shifted by `1_000_000 * generation`, so no random stream of an
earlier run is reused. `problem=` replaces the `Problem` (e.g. new observed data with the same
forward model); its sizes must match. `continue_sampling_local` continues chain 0 in this process
and has no held-out test data and no `surrogate_restart`. See `toy_examples/continue_sampling.py`
and, for the lineage in the manifest and the report, [`outputs.md`](outputs.md).

The low-level alternative is `Configuration(initial_sample_type="continued",
continued_from_dir="<previous output_dir>")`: every chain starts from the last stage's saved state
in `sampling_output/last_sample/`, with no other carry-over.

## Surrogate restart

`surrDAMH.SurrogateRestart` starts the surrogate of a run from a saved state instead of from
scratch. It is applied on the collector rank before sampling starts:

```python
restart = surrDAMH.SurrogateRestart(state_dir="out_previous_run/sampling_output", mode="state")
run = problem.run_sampling(conf, stages, surrogate_updater=updater, surrogate_restart=restart)
if MPI.COMM_WORLD.Get_rank() == conf.rank_collector:
    restart.save(updater)     # write this run's state, for the next restart
```

`state_dir` holds `surrogate_checkpoint.pt` and `surrogate_training_data.npz`.

| `mode` | What is restored |
|---|---|
| `"state"` (default) | model, optimizer state and snapshots; a DAMH or Hamiltonian first stage is possible without exact evaluations first |
| `"data"` | the snapshots only; the model is trained again from them |
| `"none"` | nothing |

Missing files only print a message and the run starts cold. An incompatible checkpoint raises
`ValueError`, an updater without state persistence `NotImplementedError` (state persistence:
`NeuralNetworkUpdater`, `PolynomialSklearnUpdater`). `toy_examples/diffusion_grf.py` uses it
(`SURROGATE_RESTART_MODE`).

## Automatic mode (experimental)

`problem.run_sampling_auto(conf, budget=..., mode=...)` (MPI, call on every rank) and
`problem.run_sampling_local_auto(conf, budget=..., mode=...)` (one chain, needs
`use_collector=False, use_solvers_pool=False`) build the stage list and choose a surrogate
(by default a `NeuralNetworkUpdater`) from a budget: either `budget=` (total number of exact
model evaluations over all chains) or `time_limit=` (wall-clock seconds), exactly one of them.
The plan is printed at start-up, the stage list it produced is `run.stages`, and the plan is
recorded as `run.auto` and in `run_manifest.json` under `"auto"`.

- `mode="robust"` (default): the DAMH stages propose with an adaptive `RandomWalk()`.
- `mode="fast"`: the DAMH stages propose with a `Hamiltonian` proposal on the surrogate's
  gradients (needs a surrogate with gradients).

The numbers of the plan (stage lengths, network size, probabilities) are placeholders that have
not been validated.

## Torch CPU threads

`Configuration.torch_threads` (default `1`) sets `torch.set_num_threads()` on every rank that
uses torch (samplers evaluating the network, the collector training it on the CPU). Without it
torch uses all cores in every process, which oversubscribes the node when several ranks use the
network. `torch_threads=None` leaves torch's default. The same value applies on every rank. The
effective count is recorded in `run_manifest.json` as `environment.torch_num_threads` (`null`
when the run does not load torch). This setting affects only speed, not results.

## Evaluator hand-over through a file

By default (`Configuration.evaluator_transfer="mpi"`) the collector sends each new surrogate
evaluator to the chains as one MPI message. A large message can take many sampler iterations to
arrive, notably when the solver runs inside the samplers (`use_solvers_pool=False`). With
`evaluator_transfer="file"` the collector writes each version to a file and sends only its name;
a chain reads the file at its next poll. The chains receive the same evaluator, only possibly
earlier.

- Every rank must see the directory (`Configuration.evaluator_transfer_dir`, default
  `<output_dir>/sampling_output/surrogate_versions`) under the same path. On one node
  `"/dev/shm/<dir>"` keeps the files in memory. On a cluster this needs a shared file system.
  The file mode has not been tested on a cluster, on a network file system or with Open MPI;
  stay with `"mpi"` there unless you have checked it.
- Each run uses its own sub-directory (mode 0700) and removes it at the end. Do not point
  `evaluator_transfer_dir` at a directory other users can write to.
- The newest evaluator is also kept in `<output_dir>/sampling_output/surrogate_evaluator.pkl`
  (see [`outputs.md`](outputs.md)).

## Start-up log

With `Configuration(debug=True)`, `run_sampling()` (on rank 0) and `run_sampling_local()` print
`Configuration.describe()` and one `Stage.describe(i)` block per stage before sampling: the
effective settings. See
[`configuration.md`](configuration.md#configurationdescribe--stagedescribe).

## Surrogate stage before enough snapshots

If a DAMH or Hamiltonian stage starts before the collector has
`Configuration.min_snapshots_initial` snapshots, the collector trains the first surrogate on the
snapshots it has once every sampler waits for it, and prints
`collector: every sampler is waiting for the first surrogate but only N snapshots exist ...`.
Treat this as a configuration warning: lower `min_snapshots_initial` or lengthen the preceding
stage. With no snapshot at all the run stops with a `RuntimeError` that names the fix.

## `./run_tests.sh`

```bash
./run_tests.sh             # unit tests
./run_tests.sh validation  # statistical validation on toy problems
./run_tests.sh mpi         # tests that launch mpiexec
./run_tests.sh pinned      # output-hash tests, valid only in the reference environment
./run_tests.sh all         # everything except pinned
```

`PYTHON` overrides the interpreter (default `/dolfinx-env/bin/python3` if present, else
`python3`). Plain `pytest` runs the unit and validation tests.
