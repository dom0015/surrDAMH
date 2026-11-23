# Plan: surrogate error model on demand, and handing the evaluator to the chains through a file

Written 2026-11-18 for commit `7072522` as a plan; Sections 2 (A1 only) and 3 were implemented the same day (see
Status). It is the plan the author asked for after
the report in `41_evaluator_transfer_delay_report_2026-11-17.md`; the measurements behind it are in
`10_manual_review_notes.md`, item 28 (a)–(f), and are only summarised here.

## Status (2026-11-18, evening)

**Implemented, uncommitted on `working_Kuba`:** A1 (Section 2) and B (Section 3) — what a run with
`surrogate_error_model=False` and `evaluator_transfer="file"` needs. Results and evidence: Section 10.
**Not implemented, planned for later:** A2, A3, C (Sections 2 and 4) and the items of Section 11.

Author's decisions so far (2026-11-18):

- Both hand-over variants (file, and receiving the whole message at once over MPI) are wanted in the long run, behind
  a switch. For now the file variant is enough if the MPI variant is demanding. It is (Section 4), so the plan
  implements the file variant now and only prepares the switch for the MPI one.
- When no stage uses the error model, the error is computed on the held-out test data, if there is any.

## 1. What is wrong today

| # | Defect | Where | Measured |
|---|---|---|---|
| 1 | A retrained evaluator reaches a chain late. It travels as one pickled message; MPICH moves it between processes of one node in 16 KB cells, and a chain takes over about one cell per MPI call, which it makes once per outer iteration when the solver runs inside the sampler. | `communication.py:290–296, 453–459`; `algorithms.py:915, 952` | 12 chains: 15 polls for a 195 KB evaluator, 152 for 778 KB, 1060 for 2.6 MB (medians) |
| 2 | After every training the collector evaluates the new network on all stored snapshots to estimate the error model, whether or not any stage uses it. | `process_COLLECTOR.py:369`, `error_model.py:262–270` | 1.0–2.0 s per pass at 69 490 snapshots against a 0.14 s training; 0.6–3.5 ms on 256 held-out points |

Defect 2 does not delay the delivery (under 1 % of it) but takes most of the collector's time away from training.
Neither defect changes the law of the chain: an evaluator is installed only between sub-chains.

## 2. Change A — error model only where it is used

### A1. The rule (to implement)

One flag for the whole run, `error_model_from_snapshots = any(stage.surrogate_error_model for stage in stages)`.

| Some stage has `surrogate_error_model=True` | Held-out test data given | Residuals used for `Evaluator.error_model` |
|---|---|---|
| yes | yes or no | all snapshots of the updater + held-out set — exactly as now |
| no | yes | held-out set only |
| no | no | none: `error_model = None`, one start-up note |

The flag is per run, not per stage, so a stage that uses the error model never meets one estimated from the held-out
set alone. A continued run decides from its own stage list. Automatic mode sets the flag on every DAMH chunk
(`auto.py:411, 424`), so it keeps today's behaviour and today's cost; see A3.

Code:

- `modules/error_model.py`: `attach_error_model(evaluator, updater, heldout, use_training_snapshots=True)`; with
  `False` the `training` block is not requested from the updater at all.
- `process_COLLECTOR.py`: new keyword `run_COLLECTOR(..., error_model_from_snapshots=True)`, used by the
  `_attach_error_model` closure (lines 240–248, 369); the start-up note at 235–238 also covers "not used and no
  held-out set".
- `core.py:623–628`: pass the flag; `stages` is in scope there (it is the `run_sampling` argument).
- `modules/algorithm_interfaces_local.py` (`LocalSurrogateManager`, lines 261–299, 375–384) and
  `runner_local.py:211–217`: the same keyword and the same flag, so that the local runner stays the reference for
  the MPI run.
- Both new keywords default to `True` (= today's behaviour) so that code and tests which build a collector or a
  local manager directly are unaffected.

What changes for the user, flag off:

- `surrogate_quality.csv`, columns `error_bias_norm` and `error_cov_trace`: computed from the held-out set instead of
  the snapshots, or NaN without one (NaN is already the documented value for "no model", `docs/outputs.md:29`).
- The collector trains more often per unit of wall time, so in an MPI run the surrogate is more accurate at a given
  time. Flag: this changes surrogate accuracy and hence acceptance rates of timing-dependent runs.
- The pickled evaluator is about 1.7 kB smaller when it has no model.
- The chain itself: nothing. With the flag off `_surrogate_likelihood_for` returns the exact likelihood object without
  reading the model (`algorithms.py:854–855`), and Polyak averaging strips the error-model entries
  (`algorithms.py:801–806`).

### A2. Publish on demand (optional, author's decision D4)

Today the collector builds an evaluator, probes it, attaches the error model, checks its pickled size and scores it
on the test set after every training, although a chain asks for a new version far less often (334 trainings, 42
sends in the report). The alternative: train on every pass, but do those steps only when at least one chain has an
unanswered request. It would remove the remaining cost for runs that do use the error model, and the chain would get
the newest weights instead of those of the pass in which the collector last published.

It changes `surrogate_quality_test.csv` (one row per published version instead of one per training) and the
numbering of `Evaluator.version`. Not part of the first step.

### A3. Runs that use the error model (author's decision D5)

For them the cost stays and grows linearly with the number of snapshots. It cannot be made incremental: every
training changes the network, so all residuals change. Options, which can be combined:

| Option | Saves | Changes |
|---|---|---|
| A2, publish on demand | the whole cost for versions no chain asks for (292 of 334 in the report) | see A2 |
| Random subset of at most a few thousand snapshots + held-out set | cost no longer grows with the run (0.07–0.15 s at 10 000 snapshots measured) | the estimated model, hence the first-stage density of those stages (efficiency, not the target) |
| Forward pass on the updater's device instead of the CPU copy | the forward pass (0.8 s of the 1.0–2.0 s for the report's network) when the collector has a GPU | values in the last digits (float32 on another device), so not bit-identical |
| Code tuning of the rest | part of the 0.7 s that even a (64, 64) network costs at 69 490 snapshots (array conversion, residual statistics) | nothing, if done carefully; not profiled yet |

## 3. Change B — hand-over through a file, behind a switch

### B1. Design

The collector keeps answering a chain's request with one message on the same tag, but in file mode the message is a
small token instead of the evaluator:

```
collector                                   chain
---------                                   -----
new version v published
  write <dir>/evaluator_v<v>.pkl (once)
request from chain i pending?
  isend(EvaluatorToken(version=v, path))  ->  poll: get_status() True at the next poll
                                              wait() -> token; read the file; unpickle
                                              request_evaluator()   (as now)
```

The number, order and tags of the MPI messages do not change, so the existing invariants stay as they are: a
`TAG_UPDATE` is consumed only together with a send (`process_COLLECTOR.py:404–406`), the `terminate` bookkeeping
(`communication.py:463–486`), the start-up handshake, `announce_waiting` / `get_newest_evaluator` and the deadlock
breaker. The chain needs no knowledge of the mode: it resolves whatever arrives (an `Evaluator`, a token, or `None`).

Checked in the toy on 2026-11-18 (`v5b_token.py`, session scratchpad): a pickled token sent with `isend` and
received through today's `irecv(buf=...)` + `get_status()` is available at the first poll after the send (12
receivers, 36 receipts per run: always the first poll with a 1.8 s sender loop, at most the second with a 0.02 s
loop); reading and
unpickling 775 785 B took 0.3–1.6 ms from `/dev/shm` and from the container's disk; writing 0.4–1.1 ms.

### B2. The switch

Two new `Configuration` fields in the group `# --- performance / advanced ---`:

| Field | Default | Meaning |
|---|---|---|
| `evaluator_transfer` | `"mpi"` | `"mpi"`: as today. `"file"`: Section 3. `"mpi_pull"`: reserved for Section 4; raises `NotImplementedError` until then. |
| `evaluator_transfer_dir` | `None` | Directory for the version files; `None` means `<output_dir>/sampling_output/surrogate_versions`. On one node `/dev/shm/<something>` keeps the files in memory. |

Both are validated in `__post_init__` (unknown mode raises). Neither belongs to `POSTERIOR_AFFECTING_FIELDS`: the
hand-over changes timing only. `describe()` and the manifest pick new fields up automatically
(`describe.py:65–86`, `manifest.py:184–188`); `docs/configuration.md` has a hand-written table.

The default stays `"mpi"`, so nothing changes for a run that does not ask for it (decision D1).

### B3. Code

- New module `modules/evaluator_transfer.py`:
  - `EvaluatorToken(version, path)`: small picklable dataclass.
  - `FilePublisher(directory)`, collector side: `token_for(evaluator, sampler_index)` writes
    `evaluator_v<version>.pkl` once per version (temporary name, then `os.replace`, so a reader never sees a partial
    file) and returns the token; deletes files no chain can still need; `close()`.
  - `resolve(received)`, chain side: an `Evaluator` or `None` passes through; a token is read and unpickled, with a
    bounded retry while the file is not yet visible, then a `RuntimeError` that names the directory,
    `evaluator_transfer_dir` and `evaluator_transfer="mpi"`.
- `process_COLLECTOR.py`: create the publisher when the mode is `"file"`; in the send loop (lines 404–431) send
  `publisher.token_for(evaluator_instance, i)` instead of `evaluator_instance`, also in the two `terminate` calls;
  skip `_check_evaluator_pickle_size` in file mode (no large message exists). `CommEvaluator_collector` itself needs
  no change.
- `modules/communication.py`, `CommEvaluator_sampler.get_evaluator` (327–333) and `get_evaluator_and_terminate`
  (335–357): pass the received object through `resolve`. `evaluator_is_available` and `request_evaluator` unchanged.
- File format: the same pickle the MPI message carries, so both modes deliver the same object.
- When a file may be deleted: the chain posts its next request only after it has read the previous evaluator
  (`algorithms.py:917–918, 954–955`), so version `v` is no longer needed by chain `i` once the collector sees a newer
  `TAG_UPDATE` from it (`Get_status()` without consuming it) or the chain has stopped. Files announced in
  `terminate` are kept until after the first end-of-run barrier (`process_COLLECTOR.py:469`), when every chain has
  finished. At most (number of chains + 1) files exist at a time.
- The local runner is not touched: it has no hand-over.

By-product (decision D3): the newest version file can be left in place at the end of the run. It would be the first
on-disk copy of the trained surrogate in a plain run, which saves nothing today (`core.py:629–630` saves only in
continued runs). It is an `Evaluator`, not the updater's state, so it does not replace `SurrogateRestart`.

### B4. Limits of the file mode

- The directory must be visible to every rank under the same path. On one node that always holds. On a cluster it
  needs a shared file system; `/dev/shm` does not work across nodes. The library already assumes implicitly that
  `output_dir` is shared (rank 0 writes the manifest and `carry_over`, a continued run reads all chains'
  `last_sample` files on every rank), but no rank reads a file written by another rank *during* sampling today, so
  this is a new dependency.
- Network file systems were not tested: a renamed file can become visible on another node with a delay. The bounded
  retry covers a short delay; a long one ends in the clear error above.
- The files are unpickled by the chains. The directory is created by the collector with mode `0700`; a directory in
  a world-writable place must not be shared with other users.
- `/dev/shm` in a container is often small (64 MB here); with the deletion rule the need is (chains + 1) × evaluator
  size.

## 4. Change C — the whole message at once over MPI (later)

The token of Section 3 is also the announcement this variant needs, which is why the switch is built now:

1. The collector answers a request with `EvaluatorToken(version, path=None)`.
2. The chain sees it at its poll, sends "ready" on a new tag and blocks in `recv`.
3. The collector, at its next look at that tag, sends its current evaluator with a blocking `send`.

Measured in the toy (item 28 (d), (f)): the announcement is seen at the next poll for every size from 84 KB to
2.6 MB; the chain then waits one collector pass, occasionally two; the blocking send takes milliseconds.

Why it is the demanding one and comes later:

- Two new tags and a new blocking state on the chain, to be made consistent with the stop signal, `terminate`,
  `get_newest_evaluator` and the deadlock breaker, in both roles at once.
- The chain's wait is bounded only by the collector's pass, so the collector has to look at the "ready" tag inside
  long trainings (polynomial and RBF updaters), which reaches into the updaters.
- A new version exists almost always, so a chain that fetches every version waits one collector pass per outer
  iteration (1.8 s on a 2.2 s iteration today). It needs A1 first, and either a limit on how often a chain fetches or
  fetching only when the installation rule decides to install (decision D6).
- Not tested across nodes or with another MPI implementation.

## 5. What stays identical and what differs

| Configuration | Identical | Differs |
|---|---|---|
| Local runner, no stage with the error model | samples, notes, all per-rank files (to be shown byte-identical) | `error_model_history` of the local manager |
| Local runner or MPI, some stage with the error model | everything (A1 does not touch this branch) | nothing |
| MPI, `evaluator_transfer="mpi"`, no stage with the error model | chain law; deterministic MPI-against-local tests byte-identical | two columns of `surrogate_quality.csv`; number of trainings per unit of time |
| MPI, `evaluator_transfer="file"` | chain law; the delivered object; message count and order; deterministic MPI-against-local tests byte-identical | the iteration at which a version arrives (earlier); files in the transfer directory; no pickle-size check |

In a run whose result depends on timing (continuous retraining, time limits) samples are not reproducible bit for
bit today either; the changes move the timing, not the algorithm.

## 6. Tests and checks

New unit tests:

- `attach_error_model` with `use_training_snapshots=False`: the residual count equals the held-out size; `None`
  without a held-out set; with `True` the result equals today's.
- The flag is derived correctly from the stage list in `core.py` and `runner_local.py` (one stage on, none on).
- `EvaluatorToken` pickles; `FilePublisher` writes once per version, never exposes a partial file, deletes by the
  rule in B3 and never deletes a file with an unread token; `resolve` passes `Evaluator` and `None` through, retries,
  and raises the named error for a missing file.
- `Configuration` rejects an unknown `evaluator_transfer`.

Existing tests that must pass unchanged: `tests/mpi/test_mpi_s2.py::test_s1_error_model_with_polynomial_updater_and_collector`
(asserts `residuals > 40` and non-NaN columns with the flag on), `tests/unit/test_error_model.py` (694, 720, 636),
`tests/unit/test_evaluator_buffer_size_check.py`, `tests/mpi/test_mpi_protocol.py::test_i12_…`.

MPI tests to run in both modes (parametrise over `evaluator_transfer`): the byte-identity tests against the local
runner in `tests/mpi/test_mpi_posterior.py` (a2, b2, b3, b6–b10, b12, b13), the hang tests in
`tests/mpi/test_mpi_hangs.py` (i3, i3b, i4 — they cover the `None` payload and the deadlock breaker),
`tests/mpi/test_mpi_surrogate.py` (i5, surrogate restart, frozen DAMH after MH), `tests/mpi/test_mpi_s2.py` (S1–S3),
one continuation and one automatic-mode test.

Checks to record with command and observed result:

- Toy: 12 receivers, 775 785 B, one poll per period — polls until available, `"mpi"` against `"file"`.
- A stage like the reported one with a synthetic 2 s solver: 12 chains, network (256, 256, 256),
  `Stage.installation` set so that `versions/<stage>/rank*.csv` is written; rows per chain in both modes, and the
  collector's trainings per minute before and after A1.
- Full suites: `python -m pytest tests -q` and `python -m pytest tests/mpi -m mpi -q`.

Not covered by any of this, to be stated in the docs: a network file system, a multi-node run, OpenMPI.

## 7. Documentation

`docs/configuration.md` (two new rows; `max_buffer_size` matters only in `"mpi"`), `docs/concepts.md:140–155` (where
the error model is estimated), `docs/stages.md:42`, `docs/outputs.md:29` (meaning of the two columns; the transfer
directory), `docs/writing_a_surrogate.md:11–13` (the evaluator is also unpickled from a file), `docs/running.md`
(cluster: shared directory, or stay with `"mpi"`), `CHANGELOG.md`, the `Configuration` and `Stage` docstrings.

## 8. Order of work

| Step | Content | Rough size (library / tests) | Depends on |
|---|---|---|---|
| 1 | A1 | 50 / 100 lines | — |
| 2 | B (switch, token, file mode) | 200 / 250 lines | — |
| 3 | The two recorded checks of Section 6, docs | — | 1, 2 |
| 4 | A2 and A3 if decided | 80 / 100 lines | 1 |
| 5 | C | 300+ lines, both MPI roles and the updaters | 1, 2, 4 |

Steps 1 and 2 are independent and can be separate commits. The sizes are estimates, not measurements.

## 9. Decisions for the author

- **D1** Default of `evaluator_transfer`: stay with `"mpi"` (plan), or make `"file"` the default once it is tested on
  a shared file system.
- **D2** Default directory: under `output_dir` (plan), or require it explicitly in file mode.
- **D3** Keep the newest evaluator file at the end of the run, and under which name.
- **D4** Publish on demand (A2).
- **D5** Runs that use the error model: all snapshots as now, a subset, or A2 only (A3).
- **D6** For C: how often a chain may fetch a version.
- **D7** If a version file cannot be read: raise (plan), or fall back to the MPI message for that version.

## 10. What was implemented on 2026-11-18, and the evidence

Done by two delegated agents (A1: Sonnet; B: Opus); the manager read both diffs and ran the checks marked "manager".

### 10.1 Code

| File | Change |
|---|---|
| `surrDAMH/modules/error_model.py` | `attach_error_model(..., use_training_snapshots=True)` |
| `surrDAMH/process_COLLECTOR.py` | keyword `error_model_from_snapshots=True`; file publisher, token instead of the evaluator at the three send sites, no pickle-size check in file mode, `publisher.close()` between the two end-of-run barriers |
| `surrDAMH/core.py`, `surrDAMH/runner_local.py` | pass `any(stage.surrogate_error_model for stage in stages)` |
| `surrDAMH/modules/algorithm_interfaces_local.py` | `LocalSurrogateManager(..., error_model_from_snapshots=True)` |
| `surrDAMH/configuration.py` | `evaluator_transfer` (`"mpi"` default, `"file"`; `"mpi_pull"` raises `NotImplementedError`), `evaluator_transfer_dir` |
| `surrDAMH/modules/evaluator_transfer.py` (new) | `EvaluatorToken`, `FilePublisher`, `file_publisher_for`, `resolve_received_evaluator` |
| `surrDAMH/modules/communication.py` | `CommEvaluator_sampler.get_evaluator` / `get_evaluator_and_terminate` resolve what arrives; new read-only `CommEvaluator_collector.final_message_owed()` |
| Tests | `tests/unit/test_evaluator_transfer.py` (17), `tests/mpi/test_mpi_evaluator_transfer.py` (5), additions to `tests/unit/test_error_model.py` |
| Docs | `docs/configuration.md`, `docs/running.md` (new section), `docs/outputs.md`, `docs/concepts.md`, `docs/writing_a_surrogate.md`, `CHANGELOG.md` |

Number, order and tags of the MPI messages are unchanged; `process_SAMPLER.py`, `process_SOLVER.py`,
`process_CHILD.py` are untouched.

Deviation from Section 3: the plan made a token at every `terminate` call. That was wrong: when `terminate` sends
nothing (the chain's last request is already answered), a new token would release the file of the previous one,
which the chain may not have read yet. The collector now makes the token only when `final_message_owed()` is true.

Choices where the author had not decided (all can be changed): D1 default `"mpi"`; D2 default directory under
`output_dir`; D7 an unreadable file raises after 60 s. D3 was decided by the author later the same day: Section 10.6.

### 10.2 Identity checks

| Configuration | Compared | Result | By |
|---|---|---|---|
| Local runner, no stage with the error model, before / after A1 | 11 files under `sampling_output/` (md5) | identical | agent |
| Local runner, DAMH stage with the error model, before / after A1 | 11 files | identical | agent |
| MPI (2 chains + pool + collector, frozen polynomial), `"mpi"` before / after B, with and without an error-model stage | 18 files | identical | agent |
| The same in `"file"` mode against `"mpi"` | 18 files | identical; transfer directory gone afterwards | agent |

`run_manifest.json` (time stamps) and, in MPI runs, `surrogate_quality.csv` (its rows are the collector's batches,
which depend on arrival times even before the change) are excluded from the md5 comparison.

### 10.3 Test suites

| Suite | Result | By |
|---|---|---|
| `python -m pytest tests -q` | 945 passed, 1 skipped (67 MPI tests deselected) | manager |
| `python -m pytest tests/mpi -m mpi -q` | 67 passed | manager |
| The whole MPI suite with file mode forced on every `Configuration` that did not set the field (a `sitecustomize` hook on `PYTHONPATH`, no tracked file changed) | 67 passed; 211 configurations in file mode, 2916 tokens resolved | agent |

### 10.4 A stage of the reported size (manager)

`mpiexec -n 13 python -m mpi4py run_realsize.py <name> <mpi|file> <0|1> 240 0.2` in
`/tmp/claude-0/-workspaces-surrDAMH/2c89c1d4-38b3-4a87-bcb2-da41a61d3c15/scratchpad/realsize/` (session-only): 12 chains,
solver inside the sampler (137 parameters, 100 observations, 0.2 s sleep), network (256, 256, 256) on the GPU,
69 490 initial snapshots, held-out set of 256 points, DAMH with continuous retraining for 240 s, one run each.
"Error-model stage" means a short later stage with `surrogate_error_model=True`, which keeps the collector on all
snapshots as before A1.

| Transfer | Error-model stage | Versions received per chain (min / median / max) | Outer iterations between receipts (median, max) | Versions published by the collector | Test RMSE of the last version |
|---|---|---|---|---|---|
| `"mpi"` | no | 8 / 8 / 10 | 200, 259 | 222 | 0.026 |
| `"file"` | no | 110 / 144 / 165 | 12, 64 | 223 | 0.030 |
| `"mpi"` | yes | 7 / 8 / 9 | 212, 304 | 149 | 0.058 |
| `"file"` | yes | 64 / 80 / 105 | 20, 61 | 132 | 0.072 |

- File mode: a chain receives a version about every 12 outer iterations instead of every 200. The remaining gap is
  the collector's own rate (one version per 1.1 s, about 8 iterations of a chain), not the transfer.
- A1: the collector publishes 222–223 versions instead of 132–149 in the same time (training takes about 1 s per
  pass here, so the gain is smaller than it would be with the report's 0.14 s training).
- The two error columns of `surrogate_quality.csv` are filled in all four runs (held-out set present).
- One run per cell; the RMSE column is not a comparison of accuracy.

### 10.6 Backup of the newest surrogate (D3, added later on 2026-11-18)

At the author's request ("keep the last version as a backup of the surrogate"). File mode only; `"mpi"` runs write
no new file.

- `<output_dir>/sampling_output/surrogate_evaluator.pkl`: the pickled `Evaluator` of the newest version. The
  collector rewrites it (temporary file + `os.replace`) whenever it writes a new version file, and at the end of the
  run with its last retrained version if that one was never handed to a chain
  (`FilePublisher(backup_path=...)`, `close(final_evaluator=...)`). Always under `output_dir`, also when
  `evaluator_transfer_dir` points elsewhere.
- `surrDAMH.modules.evaluator_transfer.load_evaluator_backup(output_dir)` loads it.
- It is the evaluator only, not the updater's training state: it does not replace the continuation files
  `surrogate_checkpoint.pt` / `surrogate_training_data.npz`.
- A failed write prints one line and does not stop the run or the hand-over.
- Manager's choices, open to change: the file name and place; file mode only; the file has mode 0600 (from
  `mkstemp`), unlike the other outputs.

Checks: `tests/unit/test_evaluator_transfer.py` 25 passed (manager); `tests/mpi/test_mpi_evaluator_transfer.py` +
`test_mpi_hangs.py` 15 passed (manager); `python -m pytest tests -q` 953 passed, 1 skipped (agent, run while
another session's experiment loaded the machine); whole MPI suite with file mode forced: 68 passed, 2774 tokens sent and resolved (manager).
Killed from outside (manager): the 12-chain stage of 10.4 in file mode, `mpiexec` killed with SIGKILL after 75 s —
`surrogate_evaluator.pkl` (777 600 B) was there, loaded as a `PyTorchNNEvaluator` with version 192, the newest of
the two version files left in `surrogate_versions/run_*/` (191, 192), and evaluated.

### 10.5 Not tested

A cluster or multi-node run, a network file system, OpenMPI, `/dev/shm` as `evaluator_transfer_dir` in a library
run (only in the toy), a full `/dev/shm`, the 60 s wait on a file system that really shows files late, the real
model.

## 11. Left for later

| Item | What | Needs |
|---|---|---|
| A2 | publish a version only when a chain asks | decision D4 |
| A3 | cheaper error model for runs that use it (subset, device, code tuning) | decision D5 |
| C | `"mpi_pull"`: the whole message at once over MPI | A2 or a fetch limit (D6); both MPI roles and the updaters |
| D1 | make `"file"` the default | a test on a shared file system |
| Directory left by an aborted run | `MPI_Abort` skips `atexit`, so an empty `surrogate_versions/run_*` stays; creating the directory at the first token would avoid it for runs that never publish | small |
| Cluster check | file mode on a shared file system, two nodes | access to a cluster |
