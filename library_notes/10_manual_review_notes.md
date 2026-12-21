# Manual review notes — evidence log and still-open list

Compacted 2026-09-18 from the running log kept during the refactor (was 1354 lines). Deleted:
the uncommitted-file tracking table (§1, now moot — the refactor is committed by the author)
and the session-narrative framing around each entry. Kept: every behaviour change with its
evidence, every validation number, and the authoritative open list (§8). Section numbers are
preserved as-is (not renumbered) because `06`, `08`, `09` and `CHANGELOG.md` cite them by
number (`§2.13`, `§5c`, `§7b`, `§8`, …).

Conventions: **[verify]** = something the author may want to check by hand; **[decide]** =
needed an author decision (now resolved unless still marked open); **[bug]** = pre-existing
defect a test pins without fixing. Finding IDs refer to `06_findings_consolidated.md`; G-items
to `08_safe_changes_plan.md` §G.

---

## 2. Behaviour changes, with evidence

Each entry: what changed, what is proven identical, what is proven different, and the test(s)
that pin it. "Configuration" below means "combination of settings", not the `Configuration`
class.

**2.1 `evaluator_is_available()` semantics.** Old: `True` whenever any evaluator exists. New:
`True` only when a *new* one is pending. Only affects `use_collector=False` DAMH-SMU with a
fixed `surrogate_evaluator=`; there only one surrogate version ever exists, so re-scoring with
it changes nothing (`_get_surrogate_observations` evaluates each point independently). Measured:
evaluator calls per run drop ~3× (e.g. K=1 polynomial: 3439→1147); `samples`/`notes`/
`subchain_stats` byte-identical.

**2.2 `run_local()` continuation.** `run_local` now writes `last_sample/<stage>/rank0000.npz`
after every stage, matching `run_SAMPLER`, so a later local or MPI-chain-0 run can use
`initial_sample_type="continued"`. Test: `tests/test_runner_local.py::test_run_local_writes_last_sample_and_can_continue_from_it`.

**2.5 Sub-chain surrogate freeze (finding 1.2).** `_refresh_surrogate_evaluator_if_needed()`
moved to run once before the sub-chain loop instead of at the top of every inner step, so
`correction_log_ratio` telescopes under one surrogate as the DAMH derivation requires. Changes
the sample stream of every DAMH stage with `surrogate_model_updates=True` and
`subchain_max_length>1`. Identical (verified byte-for-byte): `subchain_max_length==1`, all MH
stages, `surrogate_model_updates=False`. Statistically neutral by theory and by V3/V3b (§5). No
`legacy_subchain_refresh` flag was added (decided against, `09` §4 item 5).

**2.6 Exact re-evaluation after `use_only_surrogate` (finding A11).** Both runners route the
carried-over sample through `algorithms.sample_carried_to_next_stage()`, which drops the
surrogate-derived fields so `_prepare_run` re-evaluates with the full model. New failure mode:
a solver failure exactly at that boundary now raises `RuntimeError` (fail-loud) instead of
silently continuing on surrogate values. Test: `test_stage_after_use_only_surrogate_starts_from_exact_observations`.

**2.7 `SurrogateAsSolver.get_observations` shape (finding A20).** Now always returns
`(no_observations,)` regardless of the evaluator's return shape, fixing the `use_only_surrogate`
+ `no_observations>1` crash. Tests: 6 parametrised shape tests + MPI I5 at `no_observations=2`.

**2.8 Run manifest.** Every run writes `sampling_output/run_manifest.json`: format version,
package/git/environment info, full `Configuration`/`Stage` list, seeds, surrogate class +
hyperparameters, MPI layout, `unverified_options`, `continued_from`. Pure addition. Stage names
are now assigned by `stages.stage_name()` on every rank *before* role dispatch — side effect:
an unknown `algorithm_type` now raises on all ranks at start-up rather than only when a sampler
reaches that stage.

**2.9 WS7 fail-fast guards.** None fires for any configuration that ran successfully before
(checked against every `toy_examples/*.py`). pCN now requires a Gaussian internal prior
(`ValueError` otherwise — `FromScipy` stays rejected by decision, §7b #10);
`needs_gradients ⇒ use_surrogate_gradients` enforced for every proposal type including inside a
`BlockProposal`; adaptive RW with all-zero/NaN acceptance weights in a period now skips the
adaptation + warns instead of `ZeroDivisionError` (non-degenerate sequences bit-identical,
pinned). Explicitly not done (would change working sample streams, several are G-items):
covariance shrinkage for `no_parameters>period`, block sub-proposal reseeding (done separately
as G5), block-group gradients at the full state, Hamiltonian refresh inside MH stages.

**2.10 Fail loud on every rank.** `SamplingFramework.run()`'s `_run_role` wrapper and
`process_CHILD.py` turn any uncaught exception into a traceback + `MPI.COMM_WORLD.Abort(1)`
(measured: exit 9 in ~3s from a spawned child, exit 1 in ~2s from a sampler rank; both hung
forever before). `ABORT_GRACE_SECONDS=0.5` (a `time.sleep` before `Abort`) is kept — without it
Hydra discarded the traceback in 3/3 tries; with it, 5/5 survived (decision 9, §7b).

**2.11 Start-up handshake (finding 2.2).** New `TAG_INITIAL_SURROGATE`: the collector tells
every sampler, before its main loop, whether it can already provide an evaluator. A first
DAMH/Hamiltonian stage with none now raises `RuntimeError` on all ranks instead of deadlocking.
Gap unchanged: a first stage with `use_only_surrogate=True` hits a plain `assert`, now a clean
abort via 2.10 but without the diagnostic message. Tests: `test_i4_damh_as_first_stage_fails_fast`
/ `::test_i4_damh_as_first_stage_with_initial_snapshots_runs`.

**2.12 `initial_snapshots` counted once (finding 2.8).** Preloaded rows counted where consumed,
not up-front-and-again. First `snapshots_total` for N=8 is 8, was 16. Behaviour change: runs
that pass `initial_snapshots` reach the retrain thresholds at different iterations → different
DAMH-SMU sample stream for those runs only.

**2.13 G1–G6 + A30 (decided and applied 2026-09-17).** Author: "do G1–G6 as recommended" plus
A30. Suite deltas for the whole batch: unit 149→172 passed (+22, 2 skipped, 0 xfailed), mpi
30→32 passed (1 xfailed remains, unrelated). Per item:

- **G1** (`Stage.adaptive_*` wired): bit-identical with all three fields unset (checked: same
  `sd_or_cov`, same 80 proposals, same checksum). Changes only stages that set the fields — none
  do in-tree. `adaptive_sample_limit` default `None` (unbounded), not the plan's suggested 10.
- **G2** (2-D covariance before the adaptive `Allreduce`): bit-identical where every rank had
  already adapted (checked via `diff -r` on a reference run). A rank that never adapted now
  sends `diag(sd**2)` instead of a 1-D vector — same distribution, different RNG stream, not
  exercised by any in-tree script. `block`+`adaptive` now raises `ValueError` up front.
- **G3** (`lhs_normal` maximin): `maxmin=quality` now assigned. Changes every
  `initial_sample_type="lhs"` run with 3+ chains (2-chain case happened to be unaffected by
  the bug for seed 0). Measured: min pairwise squared distance for an 8-chain, 3-D design went
  0.0347→0.1268.
- **G4** (per-rank seeded initial sample): new formula in `modules/seeds.py`,
  `initial_sample_seed(no_stages, rank) = 10*no_stages*rank + 3`. Every `"prior"` run changes
  (they were never reproducible before, so there's no "before" value to match) — this *is*
  finding 1.9/A14 being fixed. `"lhs"`/`"continued"`/duck-typed distributions unaffected.
- **G5** (`BlockProposal` per-rank/per-stage reseeding): `subproposal_seed(block_seed, index) =
  2**31 + 1000*block_seed + index` — not the plan's `seed + 100*(k+1)`, which collides for 11+
  samplers with 2 groups. Every block-proposal run changes (was a correctness defect: two ranks
  used to draw the identical increment).
- **G6** (line-buffered CSVs): `open(path, "w", buffering=1)`. No content change, no measurable
  timing change.
- **A30** (stage-boundary state counted once): the first row of a stage whose initial state was
  carried over from the preceding stage drops the leading `+1` (weight = rejections in this
  stage). Measured on a two-stage `run_local` reference: stage 2's row-sum went 26→25 (matching
  `acc+rej+prerej` exactly instead of one too many); a 4-rank `template_experiment.py` run's
  three stages sum to 581 = 580 iterations + 1 (was 582). `no_unique_samples` (which was already
  broken, finding 5.2) is fixed in the same change as `np.count_nonzero(weights)`, so a weight-0
  boundary row isn't counted. The weight sent to the collector for surrogate training is
  unaffected (a different bookkeeping path). 5 new/updated tests in `test_algorithms_local.py`.

**[verify]** on external scripts: (a) a script setting `Stage.adaptive_*` now honours it — past
runs that set it ran at 0.25/0.3/unbounded; (b) any `"lhs"` run with 3+ chains starts from a
different design; (c) any block-proposal run changes; (d) the `multiplicity`/weight column of
every multi-stage run's per-stage first row changes — a script assuming
`sum(weight)==acc+rej+prerej+1` per stage must update.

**2.14 Output format v2 (finding 5.6, `BREAKING`).** No compatibility, no converter (decision
6). `samples`/`raw_data` gain headers; `raw_data` becomes rectangular (`obs_*` exact,
`obs_approx_*` surrogate, both NaN where not applicable); `run_manifest.json` `format_version=2`
is required to read a directory (`RunFormatError`, verified by hand on a fabricated v1
directory). `surrDAMH.read_run()` is the single reader; no positional CSV access remains
anywhere in `post_processing`. Full column reference: `docs/outputs.md`. Test delta: 184→199
passed (+14 `test_read_run.py`, +1 golden-file test un-skipped).

**2.15 Post-processing split and cleanliness (WS9b).** `post_processing.py` (2466 lines) →
package `base.py`/`statistics.py`/`plots.py`/`html_report.py`/`loading.py`/`__init__.py`. No
output format changed, no plot redesigned — verified byte-identical `summary.csv` and
mean/cov/ESS/R-hat dumps on the same run directory across three points in the refactor. Nine
`except BaseException`/bare-`except` sites replaced with specific exceptions and real messages
(finding P6; table of old/new behaviour per site was here, now just: none of them silently
mask a configuration error as "data not available" any more). `chains_to_disp` now honoured
everywhere except `plot_acceptance_rates` and the summary table (chain-insensitive by nature,
now documented as such). Test delta: 199→225 passed (+26: `TestFindBestFits`,
`TestLoadPosteriorSurrogateRemoved`, `TestChainsToDisp`, `TestExplicitExceptions`,
`TestAutocorrelationChainCount`, `TestReportConfigurationSection`, `TestFiguresAreNotLeaked`).

*2026-09-18 follow-on*: the four `Samples*` classes were turned from independent mixins into
the linear chain `SamplesStatistics(SamplesBase) → SamplesPlots → SamplesReports → Samples`
(purely structural — fixed 132→2 spurious pyright `reportAttributeAccessIssue` hits, report
byte-identical, unit gate unchanged).

**2.16 Evaluator/Updater contract, weighting, NN normalisation (WS6, `BREAKING`).** Implements
`12_evaluator_contract_spec.md`. Five changes:

- **(a) weighting default `"multiplicity"` → `"uniform"`.** Rejected proposals (multiplicity 0)
  now count once in NN training instead of contributing nothing. Measured on a 24-snapshot
  toy: training loss 12.03 (old / `"multiplicity"`) vs 12.21 (`"uniform"`, new default) —
  `"multiplicity"` is mathematically the old behaviour but not bit-identical (drops zero-weight
  rows before summing instead of after, float32 order differs by ~5e-8). Classical surrogates
  (poly/RBF/kd-tree) are bit-identical under the new default — they always ignored weights
  outright, which is exactly what `"uniform"` does (pinned by
  `test_classical_surrogates_unchanged_under_default_weighting`). `PolynomialSklearnUpdater`
  gained real `sample_weight=` support for `"multiplicity"`; RBF/kd-tree declare
  `supports_sample_weights=False`.
- **(b) output normalisation `"identity"` → `"likelihood"`.** NN targets centred/scaled by the
  likelihood's mean/noise-sd instead of left raw. Measured on a badly-scaled toy: test RMSE
  54.95 (identity) → 7.65 (likelihood) — shows the setting matters, not that it's always better.
- **(c) `Evaluator.__call__` always `(n, no_observations)`.** The two torch evaluators used to
  return a flattened `(n*q,)`; five compensating `.ravel()`/`.reshape()` call sites removed.
  Value-neutral: a fixed reference DAMH-SMU chain (K=5, poly surrogate) produced byte-identical
  output files before/after.
- **(d) `NeuralNetworkUpdaterBasic` deleted** (decision 4). Replacement preset:
  `NeuralNetworkUpdaterMinibatches(solver="lbfgs", batch_size=None, replay_ratio=0.0,
  train_on_added_data=False)`, used by the two migrated toy examples (decision 16). All four
  remaining updaters registered for `SurrogateReused`; checkpoints load with `weights_only=True`.
- **(e) "weight" renamed "multiplicity"** everywhere in the sampler→collector payload and
  downstream (`add_data`, `.npz` key, `initial_snapshots`'s third array). `TestData`'s posterior
  weights are a different, unrenamed concept. `BREAKING` for a custom `Updater` using the old
  keyword, or old `.npz` files.

Also fixed in this pass: `initial_training` no longer persists its synthetic rows as if they
were real snapshots (finding 3.4).

**2.17 Raw-observation MPI path removed (decision 5, `BREAKING`).** `Configuration.pickled_observations`
deleted; only the pickled sampler↔pool transport survives (message sequence unchanged for
everyone who used the default `True` — `grep` confirms no toy example ever set the field).
Fixes finding 2.4/M6 (a negative solver-error tag used directly as an MPI tag). Tests rewritten:
`test_i7_negative_solver_tag_completes_and_rejects` now a plain passing test (was `xfail(strict)`).

**2.18 WS5: `TestData`/`SurrogateRestart`/`describe()`/absolute solver path.** Five changes,
none altering the posterior for an unchanged script:
- (a) `toy_example_hamilton.py` (131 lines, was 257) and `sampling_diffusion_grf.py` (139 lines,
  was 292) now use `TestData`/`SurrogateRestart`/`write_report` instead of local helpers. The
  five superseded `tools.py` helpers are kept (no-delete rule) with "Superseded by …" docstrings.
  **[verify]**: the test-data `.npz` array names changed (`TestData.save()`'s names, not the old
  `test_parameters`/`test_observations`/…) — an existing file from an older run is not readable
  by `TestData.reuse`, delete and regenerate.
- (b) `SurrogateRestart(state_dir, mode="state"|"data"|"none")`, collector-rank only. 7 unit
  tests + 1 MPI test proving a restart lets a DAMH-first-stage run that would otherwise deadlock.
- (c) `Configuration.describe()`/`Stage.describe()` print every field (with posterior-affecting
  ones marked) on rank 0 at start-up — the diagnostic that would have caught the ignored
  `adaptive_target_rate` before G1.
- (d) `SolverSpec` stores an absolute `solver_module_path` (measured: a relative path already
  worked under this container's MPICH/Hydra by accident — a latent portability fix, not a repair
  of an observed failure; made observable by a new test that `os.chdir("/")` between building
  the spec and running).
- (e) `toy_examples/` made `ruff --select F401,F811` clean.

Suite delta: unit 300→315 (+15: `test_surrogate_restart.py`, `test_describe.py`); mpi 30→32.

**2.19 MPI hygiene, tag diagnostic, idle throttle (2026-09-18, findings 2.10/2.11/4.2).** Three
independent changes, none altering the posterior, the sample stream or any output file:
- (a) `CommEvaluator_sampler.get_evaluator_and_terminate()` `Wait()`s its pending `TAG_UPDATE`
  `Isend` instead of dropping the reference (2.10). Same wire protocol (same messages, same tags,
  same order), so no matching change on the collector side. Pinned by
  `tests/mpi/test_mpi_protocol.py` (I12), verified to fail with the fix reverted.
- (b) `communication.check_tag_upper_bound()`, called on rank 0 in `SamplingFramework.run()`
  before role dispatch (2.11): `RuntimeWarning` if the projected tag count
  (`sum(min(max_evaluations, max_samples))` + `TAG_FIRST_SNAPSHOT`) exceeds `MPI.TAG_UB`, or if a
  stage has no evaluation/sample bound and `TAG_UB < 2^20`. Diagnostic only — it swallows every
  exception and returns the message it warned about, and it never changes control flow. Silent on
  every maintained example (this container's MPICH 4.3.1 reports `TAG_UB = 1073741823 = 2^30 − 1`).
- (c) `ServiceLoopThrottle` in the solvers-pool and collector loops (4.2): an iteration that did
  no work counts as idle; 100 consecutive idle iterations spin exactly as before, each further one
  sleeps 1 ms. **[verify]** the only user-visible effect is CPU use and, in principle, latency.
  Measured (4 ranks, MPICH, 32-core container, load ~24 throughout, 3 runs each):
  `typical_example.py` user CPU 4m17–4m27 → 3m36–3m41, wall 55.9–58.2 s → 55.7–57.9 s;
  `minimal_example.py` wall 9.4–11.6 s → 8.6–9.4 s. The spin budget is load-bearing: an
  unconditional 1 ms sleep per idle iteration (no spin) put `minimal_example.py` at 13.6–14.6 s,
  because its analytic solver turns a request around in far less than 1 ms.
- (d) `communication.check_configuration_consistency()`, first call in `SamplingFramework.run()`
  (2.9, 2026-09-18): rank 0 `bcast`s its **requested** values of
  `Configuration.POSTERIOR_AFFECTING_FIELDS` (snapshotted in `__post_init__`, before
  `_configure_surrogate_gradients()` can mutate anything) and every rank compares field by field;
  an `allreduce` makes all ranks raise, `_run_role` turns that into traceback + `MPI.Abort(1)`.
  Requested values are compared precisely because *effective* `use_surrogate_gradients` may
  legitimately differ per rank; MPI-layout fields are excluded (derived from `COMM_WORLD` size).
  Behaviour change **only** for a script whose `Configuration` genuinely differs per rank: that
  used to run (divergent posteriors), hang, or die later somewhere unrelated — verified: with the
  call removed, the deliberate-mismatch driver reaches the sampler and dies in
  `numpy.random` with `shape mismatch: objects cannot be broadcast to a single shape`. No
  maintained script is affected: `./run_tests.sh mpi` (37 passed) and
  `mpiexec -n 4 … typical_example.py` are unchanged. `run_local()` makes no such call.

**2.4 Commit `175059e`'s "no functional changes".** True for §A/§C/§D/§E of
`08_safe_changes_plan.md`; §B is deliberately behavioural only for configurations that
previously hung, crashed later, or ran a dead chain. Posterior/acceptance rate of any
configuration that completed before is unchanged.

**2.20 WS7 efficiency items (2026-09-18, author-approved).** Two independent changes, both
"valid kernel either way, better trajectory now"; neither touches an acceptance formula.
- (a) **Block-group gradients at the full current state.** `BlockProposal` tracks the full
  current sample (`current_sample`, set in `propose_sample`) and its wrapped gradient functions
  fill the inactive groups' coordinates from it instead of zeros. Proven identical for a
  separable (block-diagonal) model and proven different for a coupled one:
  `tests/unit/test_proposals.py::test_block_proposal_gradient_change_is_a_no_op_for_a_separable_model`
  / `…_moves_the_trajectory_for_a_coupled_model`. Affects only stages whose proposal is a
  `BlockProposal` containing a Hamiltonian-family sub-proposal; no maintained example or test
  configuration uses one, so nothing in the tree changes.
- (b) **Surrogate refresh for Hamiltonian proposals inside MH stages.** `Stage.surrogate_model_updates`
  became tri-state (`None` = each stage type's historical default) and may now be `True` on an
  MH stage whose proposal needs gradients; `Algorithm_MH.run` then polls once per iteration with
  `AlgorithmBase._refresh_surrogate_evaluator_if_needed` (moved up from `Algorithm_DAMH`,
  behaviour there unchanged) and re-installs the gradient functions when the evaluator really
  changed. MH stages that do not opt in are untouched — proven in the same MPI run by B10's
  second stage (0 refreshes on both ranks, against ≥ 2 in the opted-in first stage). Posterior of
  both stages within the suite's 4 SE.

**2.21 Adaptive proposals in DAMH stages see pre-rejected iterations (2026-09-20, author-requested;
finding 7.3, `16` §5 item 1).** One statement added in the pre-rejected branch of
`Algorithm_DAMH.run`: `self.proposal.adapt(proposed_sample=<current state>, log_acceptance_probability=-inf)`.
`Proposal.adapt` is `pass` for non-adaptive proposals, so only `DAMH` stages with `adaptive=True`
can change. Pinned by `tests/unit/test_algorithms_local.py::test_damh_adaptive_proposal_sees_prerejected_iterations`
(on the old code: 9 `adapt()` calls for 400 outer iterations). Suites after the change: unit 388 /
validation 14 / mpi 38.
Old-vs-new comparison, same seeds, 4 ranks, old code run from a pre-change snapshot via
`PYTHONPATH` (module path recorded per run): `toy_examples/out_damh_adapt_fix_2026-09-20/RESULTS_COMPARISON.md`
(+ `results_comparison.csv`, `identity_W.csv`, `figs/`, 18 runs, all exited 0, no time limit hit).
- **Author's workflow W** (adaptive MH → DAMH-SMU with the carried covariance, `adaptive=False` →
  fixed-surrogate DAMH): toy — all 27 posterior-bearing files (`samples`, `notes`, `last_sample`,
  3 stages × 3 ranks) **bit-identical**; the 7 files that differ (`subchain_stats` ×6,
  `surrogate_quality.csv`) differ only in `correction_log_ratio` by ≤ 3e-11, and the same files differ
  by the same amount between two runs of *one* version (asynchronous collector retraining), so not
  the change. GRF — bit-identity **could not be checked**: the NN-collector run is not reproducible
  by itself (stage-1 identical in all four runs, stage 2 onwards differs within a version as much as
  across); statistically indistinguishable (stage-3 ESS 438/458 old vs 471/503 new; means within
  1.1–1.8 SE of the pooled reference in all 20 parameters).
- **Adaptive DAMH stage (A1: K=1, A5: K=5)**: old code reproduces the `15` §3.3 divergence on both
  problems — proposal sd inflated ≈70× (toy K=1), ≈160× (toy K=5), ≈5× (GRF), 99.93 % pre-rejection,
  390/9000 (toy) and 400/6000 (GRF) exact evaluations before the `max_samples` net; new code: full
  budget, pre-rejection 63–69 %, outer acceptance 0.31 vs target 0.25, sd 0.49 (toy; posterior sd
  0.3) / 0.36–0.54 (GRF; stage-1 scale 0.43–0.71). A1-long (GRF, 8000 evals/chain): same picture
  (409 vs 24 000 evaluations).
- **Stage 3 with the covariance carried from the adaptive DAMH stage**: old — 8–36 exact evaluations
  of 12 000–60 000, 2–11 distinct states per chain, posterior sd 22–61 % wrong (8.3–22.3 SE off);
  new — like the hand-tuned W stage 3 (toy ESS 19 735 vs 26 362, closed form within 0.37 SE / 0.17 %
  sd; GRF ESS 427 vs 471, 2.1 SE of the pooled reference). K=5 is still over-scaled ≈ 3.3× relative
  to K=1 (valid posterior, 0.71 SE / 1.2 % sd on the toy) and its carried covariance costs the next
  stage 94 % pre-rejection (`docs/stages.md` and the proposal docstring now say so).
- **Cost**: non-adaptive stages unchanged (W wall clocks equal within noise). Adaptive DAMH stages:
  one `adapt()` call per outer iteration instead of per moved iteration, each appending a zero-weight
  row to the unbounded history (`np.cov` re-scan every 10 iterations → quadratic); isolated
  microbenchmark +0.9 s (p=2, 30 k iterations) / +2.1 s (p=20, 17.5 k) — a few per cent of the
  measured 3 s stages here, more for long stages; `adaptive_sample_limit` bounds it.
- **New, expected warnings**: 1–2 per adaptive DAMH stage, at its start, while the history holds ≤ 1
  moved iteration — `np.cov` with a single non-zero weight gives `Degrees of freedom <= 0` /
  `divide by zero` / `invalid value`, caught by the WS7 degenerate-weights guard, which keeps the
  previous covariance and emits its `RuntimeWarning`. (The guard sums the whole history, so this
  cannot recur later in the stage.) Not a failure; documented in the proposal docstring.
  Listed in §8(b) as a candidate for silencing. (Moot since §2.22: the guard and its warning were removed
  with the rewrite.)

**2.22 Adaptation reachable through `Proposal.adapt()`: random walk rewritten, pCN and Hamiltonian step
size new (2026-09-20, author-requested; `16` §5 items 2, 4 (step size only), 6).** Implemented by an
opus agent from the manager's specification, reviewed line by line against the pre-change snapshot;
one correction by the manager (below). Suites after the change: unit 397 / validation 14 / mpi 40.
- **Hook.** `Proposal.adapt(proposed_sample, log_acceptance_probability, current_sample,
  subchain_log_acceptance_probabilities=None)`, called AFTER the accept/reject decision in
  `Algorithm_MH.run` and in both DAMH branches (`current_sample` = post-decision state; DAMH also
  passes the sub-chain's per-step surrogate acceptance probabilities, returned as a fourth value of
  `_propose_new_sample_using_subchain`). Moving the call was proven stream-neutral with the OLD adapter
  still in place: identical sha256 of all `samples/*.csv` for an `MH-adaptive → MH(None)` and an
  adaptive DAMH `run_local` chain before/after the move.
- **`GaussRandomWalk_adaptive`.** Welford `(n, mean, M2)` of post-decision states; every 10 calls once
  `n ≥ 100`: `C = M2/(n−1)`, `δ = min(1, 2d/n)`, `C ← (1−δ)C + δ(tr C/d)I`,
  `base = (2.38²/d)(C + 1e-6 (tr C/d) I)` (relative ridge — the prototype's absolute `1e-6` assumed
  whitened parameters); `log σ += n^-0.7 (α − 0.234)` every call; draw `x + e^{log σ} L z`.
  `sd_or_cov` kept equal to `e^{2 log σ} base` (2-D) for every existing reader. Removed: `corr_limit`
  clip, `sample_limit` window, `coef` feedback, sample/weight history, degenerate-weights guard.
  Unit measurement (d10 κ10 Gaussian, 20 000 steps from `sd = 1`): acceptance 0.228, shape error 0.078,
  scale 1.12× the `2.38²/d·C` optimum.
- **`PCN_adaptive`.** `logit β += n^-0.7 (α − 0.234)`; unit: acceptance 0.234, β 0.128 on a κ = 100 toy.
- **`Hamiltonian_adaptive` / `HamiltonianInfinite_adaptive`** (mixin `_DualAveragingStepSize`).
  Hoffman–Gelman Alg. 5, δ = 0.8, γ = 0.05, t₀ = 10, κ = 0.75, `μ = log(10 ε₀)`; one update per
  sub-chain step in DAMH (surrogate acceptance), one per iteration in MH; frozen value `ε̄`; `|log ε − μ|`
  clipped at 50 (overflow guard, never fires when converged). `HamiltonianInfinite` recomputes its
  rotation angles from `step_size` per call, so nothing is stale. Unit (d10 Gaussian, exact gradients,
  mass I, 4000 steps): acceptance 0.80, `ε̄` 0.280 from `ε₀ = 0.01` vs 0.277 from `ε₀ = 1.0`, stability
  limit 0.447. Mass and `num_steps` untouched.
- **Hand-over.** `adapted_state()` (fixed-length float64) → one `Allgather` on the sampler communicator
  → `set_pooled_state()` (RW: Chan et al. combination of `(n, mean, M2)` = statistics of the concatenated
  chains, mean `log σ`; pCN: mean logit β; Hamiltonian: mean `log ε̄`) → `carry_over()` dict keyed by
  Stage field name, merged into `carried` and consumed by `build_proposal` for every field left `None`
  (`proposal_sd_or_cov`, `pcn_beta` (else 0.5), `hamiltonian_step_size` (else 0.1)). Replaces the
  `Allreduce` average of covariances (`15` §2.4: 6–17× rank disagreement). Single-row pooling keeps the
  chain's own state exactly (`run_local` ≡ MPI chain 0). Buffer shapes are fixed per class, so the I6
  shape-mismatch hazard cannot recur (the three I6 tests pass unchanged).
- **`Stage`.** `adaptive_corr_limit`/`adaptive_sample_limit` removed (`TypeError` if passed);
  `pcn_beta`/`hamiltonian_step_size` tri-state with the old defaults as fallback (no existing
  configuration changes value); the pCN `adaptive=True` force-off removed; `adaptive_target_rate=None`
  → class default 0.234/0.234/0.8.
- **Output.** `adaptive_stats/<stage>/rank%04d.csv`, one row per period (columns per class + `rank_world`),
  loaded by `read_run`/`Samples` (`None`/empty for non-adaptive stages); `docs/outputs.md`.
- **Manager's correction.** The agent had routed a Hamiltonian stage's `proposal_sd_or_cov=None` through
  `carried` too, i.e. a random-walk covariance became the mass; the old code fell back to `1.0` and
  `16` §4.3 measured `M = Σ̂` at 0.06–1.2 of oracle. Reverted to the unconditional `1.0`
  (`proposal_builder.py`, `docs/stages.md`, CHANGELOG); carrying `Σ̂⁻¹` remains `16` §5 item 5's decision.
- **Agent's deviations accepted:** `rank_world` column in `adaptive_stats`; RW skips installing a
  covariance when `tr C/d ≤ 0` (chain never moved) silently; B12 checks only the frozen stage's
  posterior (the adaptive stage's own covariance is 5.8 SE high during warm-up — a transient, shrinking
  along the chain, and unbiased with exact gradients; documented in the test).
- **Tests.** `test_proposals.py` +9 / −4 (target-rate-scale-shape, pooling identities, all-`-inf` period,
  pCN target, dual averaging ×2, builder resolution, `TypeError` on the removed fields);
  `test_algorithms_local.py` +2 `run_local` hand-over runs (adaptive RW → fixed, adaptive pCN → fixed:
  frozen acceptance in band, posterior within 4 SE) and 2 extended; MPI B5 rewritten to the pooled
  hand-over, B11 (adaptive pCN → `pcn_beta=None`) and B12 (adaptive Hamiltonian → `step_size=None`) new.
- **Efficiency** (`toy_examples/out_adaptivity_impl_2026-09-20/RESULTS_EFFICIENCY.md`; 63 runs, 5 chains
  + collector, serial, module path recorded per run; closed-form toys d2 and d10 κ10, GRF 20-D;
  references = fixed-parameter grids on the baseline package, best cell marked; frozen stage after a
  3000-evaluation adaptive stage with the carried parameter; ESS = min-over-parameters batch means):
  | | adaptive RW old rule | adaptive RW new | adaptive pCN | adaptive HMC step (after §2.23) | best grid cell |
  |---|---|---|---|---|---|
  | d2 ESS/eval | 0.097 | 0.122 | 0.121 | 0.576 | RW oracle 0.108 · pCN β 0.5 0.105 · HMC ε 0.01 0.088 |
  | d10 ESS/eval | 0.018 | 0.024 | 0.016 | 0.268 | RW oracle 0.028 · pCN β 0.3 0.014 · HMC ε 0.5 0.015 |
  | GRF ESS/eval | 0.016 | 0.020 | 0.056 | 1.233 | RW sd 0.5 0.016 · pCN β 1.0 0.091 · HMC ε 0.02 0.113 |
  | carried acceptance | 0.23 / 0.24 / 0.17 | 0.24 / 0.23 / 0.20 | 0.24 / 0.24 / 0.24 | 0.83 / 0.81 / 0.87 | |
  RW: 1.13 / 0.88 / 1.25 × the best grid cell (old rule 0.90 / 0.65 / 1.08, and it missed the acceptance
  window on GRF); toy posteriors within 1.7 SE, sd within 3 %; the old rule's 5 non-PSD warnings on GRF
  gone. pCN: 1.16 / 1.08 / 0.61 × — the GRF miss is the target, not the rule: the ESS optimum there is the
  independence sampler β = 1.0 (acceptance 0.20), which a 0.234 target cannot express. HMC step: ≥ 6.6 ×
  the best fixed step everywhere, tuning-stage acceptance 0.80 on all three against the 0.8 target,
  carried ε 0.294 / 0.279 / 0.209 — **confounded upward**: the H frozen stage's surrogate saw twice the
  training data of a grid cell's; the direction is not in doubt, the factor is. **Intended GRF workflow**
  (pCN → DAMH-SMU + HamiltonianInfinite + NN updates → DAMH frozen), example as shipped vs every step
  size adapted: shipped β 0.2 / ε 0.05 accepts 97 % and pre-rejects 0.6 % (the screening does nothing);
  adapted β 0.85 / ε 0.27 accepts 0.82–0.85, pre-rejects 20 %, **ESS/eval 0.106 → 0.92–1.21 (8.8–11.4 ×),
  ESS/s 29.5 → 221–284** (two runs; the GRF NN run is not reproducible, §2.21). GRF posterior: self-
  consistency only (the two workflow runs agree with each other, sds within 3–5 %; their SE-distance to
  the pool is large because the pool is dominated by far poorer runs). Cost: RW/pCN stages unchanged
  in wall clock; ESS/s comparable only within a problem. Before-fix Hamiltonian traces kept in
  `runs_before_fix/`.
- **Not done / open:** `T` parametrisation and mass carry-over (`16` §5 items 4b, 5), pCN per-mode
  variances, ESS in `summary.csv` (item 3), K > 1 over-scaling of the RW in DAMH (structural).

**2.23 Non-finite proposals and non-finite surrogates are now guarded (2026-09-20, found by the §2.22
efficiency study; finding 3.12 in `06`).** The adaptive Hamiltonian collapsed on two of three problems
(step size → 1e-22, 0 accepted; `toy_examples/out_adaptivity_impl_2026-09-20/RESULTS_EFFICIENCY.md`
§2.3, before-fix traces kept in `runs_before_fix/`). Causal chain, each link verified from the run
outputs: (1) dual averaging's first iterations overshoot upward by design (`μ = log 10ε₀`), and with
the example's 100 leapfrog steps a few early trajectories ran off to astronomically large or
non-finite positions; (2) such a proposal is rejected with probability 1, but the library still
evaluated it exactly (GRF: `exp` overflow in the solver) and forwarded it to the collector as a
training snapshot; (3) the NN updater's weights went NaN on it (`surrogate_quality.csv`: rmse = nan
from snapshot 19 874 (d2) / 10 124 (GRF, ≈ 25 iterations into the stage) onward — none of the 18
fixed-step grid runs sharing the same bootstrap ever did); (4) the collector published the NaN
evaluator, the stage (`surrogate_model_updates=True`) installed it, every gradient became NaN, every
proposal non-finite, acceptance probability 0 at ANY ε, so the recursion drove ε to its clamp; the
frozen stage inherited the NaN model. A pre-existing robustness gap (nothing rejected a NaN
evaluator anywhere), exposed by the new adaptation. Fixed by an opus agent, manager-specified,
without touching the adaptation rule:
- `AlgorithmBase`: a proposal with non-finite parameters is rejected WITHOUT calling the solver and
  without a snapshot, through the existing failed-solver path (`solver_tag = -2`,
  `SOLVER_TAG_NONFINITE_PROPOSAL`, `log_likelihood = -inf`); `Algorithm_MH` sets `log α = -inf`
  explicitly (a Hamiltonian's momentum term would be NaN), so `adapt()` gets the Stan-style
  "divergent transition" signal α = 0; the DAMH sub-chain skips the surrogate for such a step and
  appends `-inf` (RNG consumption unchanged). Counter `counter_nonfinite_proposals`, one
  `RuntimeWarning` per stage, stage-end line extended (`notes` CSV untouched).
- `Hamiltonian._leapfrog` / `HamiltonianInfinite._leapfrog` abort once `q` or `p` is non-finite
  (saves the remaining surrogate-gradient calls); bit-identical on finite trajectories — pinned by
  20 unit cases against the verbatim old loop body.
- Collector: a retrained evaluator that is non-finite on the newest snapshot batch is NOT published
  (previous evaluator kept, one print per failure streak and one on recovery). NN updater: `add_data`
  drops non-finite rows (after the float32 cast); `train()` snapshots the weights and rolls back —
  weights AND optimizer (manager's addition: Adam moments from NaN gradients would re-poison) — when
  the pass produced non-finite weights.
- Sampler: `_refresh_surrogate_evaluator_if_needed` probes the arriving evaluator at the current
  state (one call + one `vjp` when gradients are used) and refuses a non-finite one unless it is the
  first; `counter_nonfinite_evaluators`, one warning per stage.
- Tests: +32 unit (non-finite MH proposal: no solver call, no snapshot, `-inf` to `adapt`; DAMH
  sub-chain; leapfrog identity/abort; updater skip + rollback; refresh guard; collector probe).
  Suites: unit 429 / validation 14 / mpi 40. Unverified: the collector's keep-previous branch through
  a full MPI collector loop (helper-level test only). The optimizer-rebuild line was added after the
  agent's mpi run; it lives in the rollback branch only and is covered by the unit rollback test.
- Remaining limitation (documented, not fixed): a proposal that is astronomically large but FINITE
  is still evaluated exactly and still reaches the NN as a snapshot; the NN has no input
  normalisation or outlier guard (Tier 3). The dual-averaging overshoot that produces such
  proposals is bounded in practice by the α = 0 feedback (d10 recovered by itself).
- Efficiency after the fix: see the §2.22 efficiency bullet / `RESULTS_EFFICIENCY.md` (rerun of the
  four Hamiltonian runs).

**2.24 Adaptive random walk: effective covariance made continuous across a covariance install;
starting `proposal_sd_or_cov` no longer required on an adaptive stage (2026-09-21, author-reported:
a `proposal_sd_or_cov=0.001` adaptive stage "did not adapt to reasonable values").** Diagnosed and
fixed by the manager directly (small diff). Suites after the change: non-MPI 454 passed + 1 skipped
(unit and `tests/test_runner_local.py`; the validation suite passed in the same-day combined run), mpi 40 passed (`./run_tests.sh mpi`).
- **Cause.** `log σ` of §2.22 is learned relative to `base_cov`. From sd 0.001 on a unit-scale
  target the recursion raises `log σ` by ≈ ln 1000 during the warm-up; at `n = warmup` the empirical
  estimate (≈ unit scale) replaced `base_cov` and `log σ` was kept, so `e^{2 log σ} base` jumped by
  the trace ratio. Measured (d = 4 unit Gaussian, optimum sd ≈ 1.19, plain MH loop, 5000 steps):
  start 0.001 → effective sd 0.81 at n = 99, **776** at n = 100, 92 at 500, 10 at 2000, 1.78 at 5000,
  chain frozen meanwhile; start 0.01 → 1.03 → 121; mirror case start 1.0 on posterior sd 1e-3 →
  3.7e-6 at n = 1000. A fixed "reasonable default" start would therefore not have fixed it (units
  differ per problem) — the author's first idea, argued against and withdrawn.
- **Fix.** `_install_covariance_from_statistics` shifts `log σ += ½ log(tr base_old / tr base_new)`,
  so `tr(e^{2 log σ} base)` is unchanged by the install: shape update = shape only, scale stays with
  Robbins–Monro. After the fix every start 0.001 … 100 ends at effective sd 1.37–1.41, acceptance
  0.20–0.22 (target 0.234); the posterior-1e-3 mirror case ends at 1.42e-3 (optimum 1.19e-3).
- **Hand-over consequence (caught by the existing pooling test).** With `log σ` base-relative, the
  §2.22 "mean `log σ`" pooling gave each rank a different pooled proposal (each rescaled against its
  own previous `base`). `adapted_state()`'s last entry is now the effective log-scale
  `log σ + ½ log tr base` (same length → same `Allgather` buffers); `set_pooled_state` averages it and
  converts back against the pooled base. Single-row pooling still keeps the chain's own state exactly
  (`run_local` ≡ MPI chain 0 unchanged).
- **Default start.** `build_proposal`: RWMH stage with `proposal_sd_or_cov=None` and nothing carried →
  `adaptive=True`: prior covariance × `2.38²/d` (`Normal`, `PriorIndependentComponents` via
  `get_covariance()`; 1-D returns are STANDARD DEVIATIONS, so scaled by `2.38/√d`), or sd 1.0 with a
  printed warning for `FromScipy`/`GaussianMixture`; `adaptive=False`: `ValueError` naming the two
  ways out (was a bare `AssertionError`). `Stage.describe()` prints the resolution as a `[note]`.
  `toy_examples/template_experiment_manual_test.py` (adaptive first stage with `None`) now runs as
  written; the template itself was not touched.
- **Affected configurations.** Every `adaptive=True` random-walk stage and every later stage taking
  its covariance from one: the warm-up trajectory differs; a start at the right scale sees only a
  small shift (start 1.0: n = 100 effective sd 1.48 before → 1.33 after). Non-adaptive proposals
  byte-identical (not touched). Tests: `tests/unit/test_proposals.py` (+8: continuity at the install,
  exact trace invariant, recovery from 100× too large / mirror case, default start from `Normal` sd /
  matrix / `PriorIndependentComponents`, `FromScipy` fallback + warning, carried beats default,
  non-adaptive raises), `tests/test_runner_local.py` (+1 end-to-end `MH-adaptive(None) → DAMH(None)`).
- **Not checked:** a multi-sampler MPI run with a deliberately wrong start (only the unit-level
  pooling identity and the unchanged `tests/mpi` suite cover the hand-over).

**2.25 The adaptive hand-over is persisted and reported (2026-09-21, author-requested: "report the
resulting covariance matrix and other adapted parameters used by the subsequent stage").**
Implemented by a sonnet agent from the manager's specification; diff reviewed line by line, two
corrections by the manager (below). Not posterior-affecting: no sampling code path changed, one new
file per adaptive stage.
- **File.** `sampling_output/carry_over/<stage>.npz`, written once per adaptive stage by sampler rank 0
  (every rank holds the identical pooled state) and by `run_local`; unconditional like `last_sample/`.
  Keys `carry_over__*` = `Proposal.carry_over()` (exactly what `build_proposal` consumes:
  `proposal_sd_or_cov` | `pcn_beta` | `hamiltonian_step_size`) and `summary__*` = new diagnostic-only
  `Proposal.adapted_summary()` (RW: `base_cov`, `log_sigma`, `n_pooled`, `mean`; pCN: `beta`;
  Hamiltonian: `step_size`). Each value keeps its own dtype (0-d arrays read back via `item()`).
- **Readers.** `RunData.carry_over[stage]` / `Samples.carry_over[stage]` = `(carry_over, summary)` or
  `None` (non-adaptive stage, or a run predating the file — never an error).
- **Report.** Section 5 per adaptive stage, after the trace: "Carried over to the next stage, consumed
  by stage <name>" (or "this was the last stage"); scalar table (`log_sigma`, `exp(log_sigma)`,
  `n_pooled`, `tr/d`), proposal sd vector, and for d ≤ 20 the full covariance and correlation matrices;
  for d > 20 the sd vector and the 10 largest |correlations| with a pointer to the npz. Shown even when
  the `adaptive_stats` trace is missing. Verified on a real `run_local` MH-adaptive → DAMH report.
- **Manager corrections.** (i) The missing-file notice blamed `save_to_file=False`, which cannot be the
  cause (the write is unconditional) — reworded. (ii) Scalars were saved as float64 and re-typed by an
  `is_integer()` heuristic (`beta == 1.0` would have come back as `int`) — replaced by dtype-preserving
  save + `item()`; round-trip test extended with an integral-valued float.
- **Tests.** +4 unit (`adapted_summary`), +3 loader round-trip / `read_run`, +3 report (section present,
  last-stage sentence, missing-file notice), +1 `run_local` end-to-end (file for stage 0 only, SPD,
  `base_cov·e^{2 log σ} ≈ proposal_sd_or_cov`). Suites: non-MPI 480 passed + 1 skipped, mpi 40 passed.
- **Not covered:** no MPI test asserts on the new file (the MPI suite only proves nothing broke; the
  rank-0 write path is exercised by every adaptive MPI test but its content is not checked there).

**2.26 Intuitive-usage pass (2026-09-21, author-requested via `toy_examples/template_experiment_intuitive.py`):
`Solver.set_parameters` default validates; `Configuration` fields regrouped.** [read]
The author's own script failed for two reasons that are the script's, not the library's: it
never called `SamplingFramework.run()` before `write_report()` (`RunFormatError`: no manifest
yet), and its only stage was `Stage(max_evaluations=200)`, i.e. a non-adaptive random walk with
no `proposal_sd_or_cov` (raises in `build_proposal`, §2.24 rule). A third latent problem: the
solver's random linear map was unseeded, so with `use_solvers_pool=False` every sampler rank
would have sampled a different forward model. All three fixed in the script; it runs with 1 and
2 ranks (`mpiexec -n 2`, scratch output, 200 evaluations, report written).
Library changes, all documented in `CHANGELOG.md` (Additions / Documentation):
- `Solver.set_parameters` default now does `np.asarray` + size check against `no_parameters`
  (when set), `Solver.__init__` takes optional `no_parameters`/`no_observations` and stores
  `solver_id`/`output_dir`. Evidence that nothing else changes: every `Solver` subclass in
  `surrDAMH/`, `toy_examples/`, `tests/` overrides `set_parameters` or already receives a
  `(no_parameters,)` array (`grep -rn "set_parameters" surrDAMH`: sampler passes
  `prior.transform(sample.parameters)`, child passes `.reshape((conf.no_parameters,))`);
  `pytest tests` (unit + validation): 480 passed, 1 skipped.
- `Configuration` field order changed (same 24 names/types/defaults, verified against
  `git show HEAD:` programmatically). Consequence: `Configuration.describe()` prints the fields
  in the new order and the configuration block of `run_manifest.json` has a new key order.
  Not posterior-affecting; no test depends on the order (`tests/unit/test_describe.py` checks
  membership only).
- Docstrings only: `SamplingFramework`, `SolverSpec`, `Stage` (lead), `Normal`, `Distribution`,
  `docs/writing_a_solver.md` snippet. Maintainer content of the old `Configuration` docstring
  moved to a comment block above the dataclass.

**2.27 `Stage.adaptive` default = "adapt unless pinned"; warning instead of error for a fixed random
walk without a step (2026-09-21, author decisions after §2.26).** [read]
Author's instruction: "make adaptive=True the default; when adaptive=False and no step and no previous
adaptive stage, warn and use a default". A plain `adaptive=True` default was tried first and measured:
25/464 unit tests fail (stage directories renamed to `alg####_MH-adaptive`, fixed-proposal
assumptions), 12/13 maintained examples switch to adaptive proposals -- because the examples pin
`proposal_sd_or_cov`, not `adaptive` (the manager's earlier statement that they "set the field
explicitly" was wrong and was corrected to the author). The author had no preference between the
two semantics offered, so the recommended one was implemented: `adaptive=None` -> `True` iff the
proposal's own step field is `None` (`_step_is_unpinned()` in `stages.py`), `False` for block.
Evidence: no maintained example changes (all 13 give the step; the two Hamiltonian examples give
`hamiltonian_step_size=0.05`); `pytest tests` 481 passed / 1 skipped; the seven tests that used a
step-`None` stage as a frozen carry-over consumer were pinned with `adaptive=False`
(`test_runner_local.py` x2, `test_algorithms_local.py`, `test_config_stages.py`, `test_describe.py`,
`test_proposals.py` x2 incl. one renamed from `..._raises` to `..._warns_and_uses_default`, plus
`tests/mpi/test_mpi_posterior.py` B5/B11 -- MPI run status: see the session report). New test:
`test_config_stages.py::test_adaptive_default_is_adapt_unless_the_step_is_pinned`. Docs:
`docs/stages.md` rows `adaptive`/`proposal_sd_or_cov`; design follow-up in
`17_stage_proposal_objects_design_2026-09-21.md` (author chose "proposal objects", not implemented).

**2.28 `Stage` redesigned around proposal specs (`surrDAMH.proposals`); `Configuration.solver_returns_tag`
removed (2026-09-21, author decisions; design `17_stage_proposal_objects_design_2026-09-21.md`).** [read]
Author's answers to the design's §4: short names, one `Hamiltonian` spec with a flag (named
`integrator="leapfrog"|"split"` rather than `infinite`), new `surrDAMH/proposals.py`, no string
shorthand; `solver_returns_tag`: remove. Core by the manager (stages.py rewritten, proposals.py new,
proposal_builder dispatch on spec type incl. `Block` sub-proposals built from specs with the prior
sliced per group, carry-over keys `scale`/`beta`/`step_size` with a legacy-key map in
`load_carry_over`, manifest nests the spec as `{"type", fields}`, describe/html_report adapted,
process_CHILD detects tuple returns). Sweeps by three sonnet agents (toy_examples+docs, tests/unit+
validation, runner_local+tests/mpi); every diff reviewed by the manager.
Bug caught by the examples sweep and fixed: `process_SAMPLER.py:188` still read `.algorithm_type`
(the manager's sed only matched `stage.algorithm_type`) -- every multi-stage MPI run would have
aborted after stage 0. Doc error caught in review: the swept `docs/stages.md` described
`is_excluded` backwards; corrected.
Evidence, all on the final tree: `pytest tests` 482 passed / 1 skipped (unit + validation +
runner_local; the validation golden numbers and `test_post_processing` golden file reproduce
exactly, i.e. one-to-one translation is not posterior-affecting); `pytest -m mpi
tests/mpi/test_mpi_posterior.py` 14 passed in one invocation; the other six MPI files 26 passed
(agent run, after the line-188 fix); `mpiexec -n 2 own_solver.py` (3 stages MH -> DAMH-SMU -> DAMH)
completes; `template_experiment_intuitive.py` runs with `Stage(max_evaluations=200)`.
Deliberately kept: the `subchain_stats` CSV column is still named `subchain_max_length` (output
format v2 unchanged; noted at the writer in `algorithms.py` and in `docs/outputs.md`).
Left for the author: none from this pass. The dolfinx/GRF/TSX scripts were translated but not run
(slow); their `Stage(...)` lines are one-to-one.

**2.29 `__init__` audit: two documented import paths were broken, four names were unreachable
(2026-09-21, author-requested: "check all init files to see if user sees what he should see").** [read]
Findings, all confirmed by running the documented spelling:
- `surrDAMH.runner_local.run_local(...)` -- spelled out in `docs/running.md` §"no MPI" and in the
  `template_experiment.py` / `template_experiment_manual_test.py` docstrings -- raised
  `AttributeError`: `__init__.py` never imported `runner_local`. Fixed (bug-fix entry in CHANGELOG).
- `docs/writing_a_surrogate.md` told users to subclass `surrDAMH.surrogates.parent.Updater`; `parent`
  is an internal module name. `Updater`/`Evaluator` are now exported from `surrDAMH.surrogates` and
  the doc uses that.
- `Stage` and `SolverSpec` were reachable only as `surrDAMH.stages.Stage` /
  `surrDAMH.solver_specification.SolverSpec`, while their peers `Configuration`, `Solver`,
  `Distribution` were top-level. Both added top-level (the submodule spellings still work).
- Module docstrings added to `surrDAMH`, `.distributions`, `.stages`, `.surrogates`: each says which
  name to reach for, for what, with a runnable snippet -- this is what a user sees on hover/`help()`.
Raised here and decided the same day:
- the aliases `Uniform`/`Lognormal`/`Beta`/`Normal` of `distributions/independent_components.py`
  (`Normal = NormalComponent` COLLIDED with `surrDAMH.distributions.Normal`, the full Gaussian):
  **author said remove**, done -- only the `*Component` names remain (CHANGELOG "Breaking changes").
- `surrDAMH.core`, `.configuration`, `.process_SAMPLER/SOLVER/COLLECTOR`, `.modules` appear in
  `dir(surrDAMH)`/autocomplete as a side effect of the imports `core.py` itself needs at runtime
  (`surrDAMH.process_SAMPLER.run_SAMPLER(...)`). They are excluded from `__all__`; hiding them from
  autocomplete would need a lazy `__getattr__` and was not attempted.
Evidence: `pytest tests` 482 passed / 1 skipped; `pytest -m mpi tests/mpi/test_mpi_basic.py
tests/mpi/test_mpi_transport.py` 9 passed; all `toy_examples/*.py` parse;
`template_experiment_intuitive.py` runs clean.

**2.30 `Solver.no_parameters`/`no_observations` declared as `int` so Pylance sees them
(2026-09-22, author chose this of three options offered).** [read]
Problem reported by the author from the IDE: after §2.26 gave the base class
``no_parameters: int | None = None``, ``Configuration(no_parameters=solver.no_parameters, ...)``
does not type-check. Measured with the bundled pyright (the engine behind Pylance) on
``toy_examples/template_experiment_intuitive.py``: **6 errors**, two on the ``Configuration`` call
and four where ``self.no_observations`` reaches numpy shape arguments inside the user's own solver.
Options offered, all three verified to type-check clean in a scratch file: (a) bare declaration
``no_parameters: int`` with no class-level value; (b) required keyword-only constructor arguments;
(c) properties over private ``int | None`` storage. Author chose (a). Rationale that decided it:
the library never reads ``solver.no_parameters`` (everything internal uses ``conf.no_parameters``,
grep-confirmed) and **no** Solver subclass in the repo calls ``super().__init__()``, so a
declaration-only attribute changes nothing for existing solvers while removing a real trap -- an
unset attribute used to travel as ``None`` into ``Configuration`` and fail far away.
Implementation: declaration only; ``set_parameters`` reads it via ``getattr(self, "no_parameters",
None)`` so a solver that never set it just gets no size check.
Evidence: pyright on the template 6 -> 0 errors, on ``surrDAMH/solvers.py`` 0; the four solver
styles checked at runtime (``super().__init__`` sets them; the size check still raises; direct
assignment -- the existing style -- unchanged; a forgetful solver raises
``AttributeError: 'Forgetful' object has no attribute 'no_parameters'``); ``pytest tests`` 482
passed / 1 skipped; ``template_experiment_intuitive.py`` runs clean.
``SurrogateAsSolver`` subclasses ``Solver`` and sets neither attribute -- safe, it overrides
``set_parameters`` and nothing reads them from it. ``docs/writing_a_solver.md`` updated.

**2.31 Example-solver contract cleanups found by type-checking the examples (2026-09-22).** [read]
Running the bundled pyright over `toy_examples/` (the engine behind the author's Pylance) surfaced
three genuine contract slips, all fixed:
- `own_solver.py::Own_solver.get_observations` was annotated `-> npt.ArrayLike` (an incompatible
  override of `Solver.get_observations -> npt.NDArray`) and actually returned a numpy **scalar**,
  not the `(no_observations,)` array the contract asks for. Now returns `np.array([res])`.
- `solvers.calculate_artificial_observations` declared `parameters: npt.NDArray` while the example
  passed the natural `[-2, 2]`; widened to `npt.ArrayLike` + `np.asarray` inside. Its
  `observations.ravel()` also assumed the solver returned a numpy object -- `np.asarray(...).ravel()`
  now tolerates a plain float.
- `template_experiment_intuitive.py`: `__del__` removed (author: "if not necessary, remove"). It is
  not necessary -- every row is flushed on write and Python closes the file object itself -- and it
  was actively harmful: skipped on `MPI_Abort`, and it masked a failing `__init__` behind
  `AttributeError` during garbage collection (observed while debugging §2.32 below).
**Behaviour evidence for the return-shape change** (scalar -> shape `(1,)`), per the author's
"prove identical per configuration" rule: `own_solver.py` under `mpiexec -n 2`, output redirected to
scratch (no `out_*` touched). The **MH stage is byte-identical** before vs after
(`samples/alg0000_MH/rank0000.csv`, `cmp` clean; 110 accepted / 390 rejected both times), i.e. the
exact-model chain and the solver's numbers are unchanged. The DAMH stages differ -- but they differ
**between two runs of the unchanged code too** (DAMH-SMU 441/59 vs 488/12 accepted/rejected), because
DAMH-SMU retrain timing depends on collector message arrival; the changed run (496/4) sits inside
that spread. So: not posterior-affecting, only the declared container shape changed.
`pytest tests` 482 passed / 1 skipped afterwards.
Remaining pyright noise in `toy_examples/`: `Import "mpi4py" could not be resolved`, environmental
(the CLI pyright is not pointed at `/dolfinx-env`; the IDE resolves it). A `pyrightconfig.json`
pinning the interpreter would silence it -- not added, the author's IDE already selects it.

**2.32 `Solver.output_dir` created lazily; the `solver_id`/`output_dir` injection kept
(2026-09-22, author decision after the manager laid out reasons for and against).** [read]
Facts established first: the two values are NOT `SolverSpec` fields -- `get_solver_from_spec`
injects them into the subclass constructor call; nothing in the library reads them back from an
instance (zero readers); the same class works as `solver_instance=` and dies with
`TypeError: __init__() got an unexpected keyword argument 'solver_id'` as a spec (demonstrated);
the directory used to be created eagerly per instance, leaving empty `solver_output/rank*/` dirs.
Author: keep the injection, make the directory lazy. Implemented as a property on `Solver`
(getter creates on first read, setter stores; `core.py` and `process_SOLVER.py` pass the path only).
Evidence: `pytest tests` 482 passed / 1 skipped; pool run with a solver that never writes -> no
`solver_output/`; pool run with a writing spec-solver -> only the child that served requests
created its dir (2 children, 1 sampler: `rank0` 41 calls, `rank1` nothing); pyright clean on
`solvers.py`. The `Solver` docstring sentence about "keep the solver_id/output_dir keyword
arguments" is still to be rewritten (plan agreed in conversation, awaiting the author's go).

**2.33 Three corrections from the author's template notes + the template made runnable
(2026-09-22, author: "do these three corrections; fix the intuitive template so it runs").** [read]
Source: comments the author left in `toy_examples/template_experiment_intuitive.py` while trying the
API. (1) `register_updater` typed `type[Updater] -> type[Updater]` erased every updater's own type
for Pylance (pyright `reveal_type` -> `type[Updater]`, "No parameter named hidden_layer_sizes");
made generic, now `type[NeuralNetworkUpdater]` / `PolynomialSklearnUpdater`. (2) `target_rate` with
`adaptive=False` was silently ignored (only a `describe()` note); the specs now warn at construction
(`tests/unit/test_config_stages.py::test_target_rate_with_adaptive_false_prints_a_warning_at_construction`).
(3) `NeuralNetworkUpdaterMinibatches` -> `NeuralNetworkUpdater`, 64 occurrences in code/examples/
tests/current docs (historical `library_notes/` and older CHANGELOG entries left as written);
checkpoint tolerance via `LEGACY_SURROGATE_TYPE_NAMES` (checked on both read paths, `load_state`
and `SurrogateReused`), verified with a forged old-name checkpoint.
Template: the author's `list_of_stages.append(surrDAMH.stages.RandomWalk(...))` failed deep in
`run()` (`AttributeError: 'RandomWalk' object has no attribute 'algorithm'`). Root cause was an
import leak (`surrDAMH.stages.RandomWalk` resolved); closed with a private alias in `stages.py`,
plus `stages.check_stage_list` called by `SamplingFramework.__init__` and `run_local` so the mistake
fails at construction with the fix in the message. The template line itself is now
`Stage(proposal=RandomWalk(scale=0.5, adaptive=False, target_rate=0.5), max_evaluations=100)`, kept
deliberately so the new warning shows; the two answered comment lines were removed.
Evidence: pyright clean on `stages.py`, `proposals.py`, `reuse.py`, the template (environmental
`torch`/`mpi4py` import notices aside); `pytest tests` 485 passed / 1 skipped (3 new tests);
`pytest -m mpi tests/mpi/test_mpi_surrogate.py` -- see the session report for the count; template
on `mpiexec -n 2`: both stages finish on both ranks, per-rank logs 303/302 rows, the target_rate
warning printed once per rank.

**2.34 Updater constructors: all parameters typed, regrouped by importance, user-facing class
docstrings (2026-09-22, author: "some of the types are Unknown now; sort by type and importance").** [read]
pyright `reveal_type` on the five `__init__`s before: only `NeuralNetworkUpdater` had `Unknown`
(`no_parameters`, `no_observations`, `hidden_layer_sizes` unannotated); the other three were typed.
After: 0 `Unknown` across all four. Order after the two sizes: model -> training -> data ->
runtime (NN: hidden_layer_sizes, activation, seed | solver, learning_rate, iterations_batch,
loss_target, batch_size, weight_decay, gradient_clip_norm, shuffle_batches | weighting,
replay_ratio, replay_max_old_samples, train_on_added_data, output_normalization, output_mean,
output_scale | device, verbose; RBF: kernel, smoothing, epsilon, degree | max_neighbors,
neighbors | dedup_tolerance, weighting | verbose). Safe because every repository caller passes
these by keyword (grep for a 3rd positional argument: only `**kwargs` forwarding in
`tests/unit/test_surrogates.py`). No name, default or behaviour changed.
Class docstrings rewritten the Configuration way: short lead + `Args:` grouped (Pylance shows
the class docstring on the constructor call); the long maintainer paragraphs (finding 3.10 degree
rule and ridge rationale, finding 3.3 max_neighbors, WS6 weighting/normalization history, L-BFGS
preset) live on as comment blocks above each class. Evidence: `pytest tests` 486 passed / 1
skipped (new guard test); template runs; all examples parse; pyright: the four modules have 6
PRE-EXISTING errors in untouched code (`model.fit` on a possibly-None model x2, torch RNG state
"possibly unbound" x3, `save_state` override signature) -- not addressed, listed here for §3.

**2.35 Template comments answered: docstring corrections, early solver-hand-over check
(2026-09-22, author: "check comments in template, make docstring corrections, delete solved ones").** [read]
Every question the author left in `template_experiment_intuitive.py` was checked against the code
before answering (collector retrain rule `process_COLLECTOR.py:299-303`; consumers of `no_solvers`,
`torch_threads`, `debug`, `paths_to_append`; `surrogate_test_data` normalized once and read-only;
`Normal` has no `transform` -> internal space == parameter space). Changes: CHANGELOG Additions
(three entries). New library behaviour: `SamplingFramework.__init__` raises on pool-without-spec /
no solver / both solvers (was an assert on the pool rank in `run()`; the author had flipped the
template to `use_solvers_pool=True` with a `solver_instance` to test exactly this).
Evidence: `pytest tests` 486 passed / 1 skipped; template on `mpiexec -n 2` both stages finish;
pool+instance driver on 2 ranks -> ValueError on both ranks, exit 0; pyright on the edited modules
clean except the 3 pre-existing duck-typed `field_builder`/`coords`/`measurement_points` accesses
in `core.py` (hasattr-guarded at runtime). Template cleaned of the answered comments; the author's
notes docstring untouched.

**2.36 Author's five decisions on the template review: `Normal` priors standardized; `dim`;
`surrogate_initial_training_data`; field docstrings cleaned (2026-09-22).** [read]
Decisions: (1) `mu/sigma` vs `mean/sd` -- later; (2) `d` -> renamed `dim`; (3) `initial_snapshots`
-> renamed `surrogate_initial_training_data` (author's own suggestion); (4) `SolverSpec` paths --
recommendation given, decision later (§8a); (5) standardize `Normal` priors -- done.
Design of (5): `Normal` is dual-use (prior AND likelihood), so its `logpdf` must stay the physical
density; the internal-space view is a separate `StandardizedNormal` wrapper applied by every entry
point that receives a prior (`SamplingFramework.__init__`, `run_local`, `TestData.generate`,
`TestData.compute_log_posterior_and_weights`) via `standardize_prior()` (idempotent, other priors
pass through). `_prior_is_gaussian` accepts it (pCN now exact for any Normal); the manifest records
the user's `Normal` plus `standardized: true`. Consequences listed in CHANGELOG (sample stream,
`lhs_scale`/`initial_samples_distribution` units, surrogate inputs, continuation from pre-change
runs invalid for Normal priors). Evidence: closed-form check (prior N(8,5) x N(-1,0.5), linear
model, noise 0.7): chain mean [9.94, -0.98] / sd [0.85, 0.50] == closed form [9.94, -0.98] /
[0.85, 0.50]; `pytest tests` 490 passed / 1 skipped (4 new `TestStandardizedNormal` tests);
MPI posterior/surrogate/hang files -- see session report; template on 2 ranks OK.
Also this round: Configuration field docstrings -- first attempt (attribute docstrings) DUPLICATED the
hover text, because Pylance extracts the `Args:` entry for the parameter hover as well; final state
(§2.37 below): Args only, each entry ending with the default. `docs/concepts.md`,
`docs/configuration.md` updated.

**2.37 Parameter hovers of `Configuration`/`Stage`: Args entries end with the default; attribute
docstrings removed (2026-09-22, author: "tooltips duplicated, default still not shown").** [read]
Learned from the author's IDE (not reproducible from the CLI pyright): a dataclass constructor
parameter's hover shows (a) the `Args:` entry parsed out of the CLASS docstring and (b) the field's
attribute docstring if there is one -- so the two texts I had were shown twice -- and it does NOT show
the signature default. Fix: attribute docstrings deleted; a script appends `Default: ``<repr>``.`
(`Required.`; `unlimited` for maxsize/inf) to every Args entry of both dataclasses from the actual
field defaults (23 + 12 entries, none left unmatched). `pytest tests` and pyright clean (see report).
Lesson recorded in `.claude/skills/api-intuitiveness-check/SKILL.md`.

**2.38 Deadlock fix: surrogate stage starting before `min_snapshots_initial` (2026-09-22, found by the
GRF scheme study's smoke run, `toy_examples/out_scheme_study_2026-09-22/runs/smoke`).** [read]
Symptom: 3 ranks (2 samplers + collector), stage 1 = 300 evaluations/chain, `min_snapshots_initial=2000`,
stage 2 = DAMH: stage 1 finished at 2.4 s, then nothing until the 200 s kill. Cause traced in
`process_COLLECTOR.py`: `sampler_got_last_evaluator` starts `True`, so the initial TAG_UPDATE request
is served only after the first training, and `cond_init` needs `min_snapshots_initial` snapshots that
the blocked samplers can never send. The WS8 start-up handshake covered only a surrogate FIRST stage.
Fix: new `TAG_EVALUATOR_NEEDED` announcement from the algorithm's blocking wait
(`Algorithm_DAMH._initialize_current_approximation` -> `EvaluatorProvider.announce_waiting`), collector
trains on what it has once all active samplers are blocked (warning), `RuntimeError` with zero
snapshots; same rule in `LocalSurrogateManager.get_evaluator`. Evidence: the smoke scheme now completes
in 4.0 s with the warning; `tests/mpi/test_mpi_hangs.py` 9 passed incl. the new `test_i3b`;
`tests/unit/test_algorithms_local.py`, `test_communication.py`, `test_runner_local.py` 59 passed.
Wire protocol: one new tag (7), one int, Irecv posted per sampler on the collector and cancelled in
`sampler_stops`/`terminate` (same pattern as TAG_UPDATE/TAG_STOP_UPDATING).

**2.39 GRF sampling-scheme study (2026-09-22, author-requested) -- record in `18_sampling_schemes_grf_2026-09-22.md`;
library side-effect: `stages.wasted_snapshot_notes`.** [read]
16 runs, 4.37 M exact evaluations, one run per scheme. Headline: adaptive pCN is the stage-1 proposal
(ESS/eval 0.065 = 8.6x the maintained example's fixed beta 0.2, beta adapts to 0.89); DAMH with a 5-step
pCN sub-chain reaches 0.69 ESS/eval on a degree-2 polynomial surrogate (10.6x MH), 8.8x RBF, 8.3x network;
1-step sub-chains only 2.1-2.5x; k-d tree (RMSE 0.05 > noise 0.03) 0.9-2.6x; Hamiltonian(0.05x100) on the
network 4.8x. Every scheme reproduces `R_ref` (v1 sd 0.208-0.212 vs 0.2116; per-parameter mean deviations
<= 0.043 ref sd, within MC error). Two observations for the author: adaptive pCN saturates at beta = 1.0
inside a DAMH sub-chain on this near-prior posterior (target 0.234 unreachable from above; not a bug, but a
boundary note from the proposal would help); the frozen final stage streamed 60 000 useless snapshots and
the collector refit RBF/KD-tree 30 times for nothing -> `wasted_snapshot_notes` start-up note (CHANGELOG
Additions), quantified by the `*_nosend` reruns (frozen stage 831 -> 386 s RBF, 555 -> 243 s KD-tree; ESS/eval
unchanged). `pytest tests` 491 passed / 1 skipped after both library changes of the day (§2.38, this).

**2.40 `min_snapshots_to_update` default 0 with the `Updater.needs_retraining` hook (2026-09-23).** [read]
Author asked whether an identical-model guard already existed: only `PolynomialSklearnUpdater`
skipped the *fit* when the snapshot count was unchanged, and still returned a fresh evaluator that
the collector pickled and sent; `RBFInterpolationUpdater` refit and `KDTreeUpdater` rebuilt the tree
on every `get_evaluator()`; the collector had no change check at all. So a plain default of 0 would
have refit RBF on every collector loop. Implemented: `Updater.needs_retraining(new)` (default
`new > 0`; NN: `True` once it has data), consulted in `process_COLLECTOR` and
`LocalSurrogateManager._maybe_update_evaluator` together with `min_snapshots_to_update`; default
changed 1 -> 0 (Configuration field, Args, docs row, surrogate contract table). Equivalence for the
interpolating updaters: `new >= 0 and new > 0` == `new >= 1`. Evidence: two new unit tests (CHANGELOG);
full suite -- see the session report. The MPI helper `_collector_retrainings` in
`tests/mpi/test_mpi_posterior.py` mirrors the old rule but is only used with explicit large
thresholds where both rules agree (rows exist only when a batch arrived, i.e. new > 0).

## 3. Pre-existing bugs the new tests pin but do not fix — [bug] / [decide]

Each test asserts *today's* behaviour with a docstring citing the finding; flip the assertion
when the bug is fixed. None are regressions; strikethrough items below have since been fixed
and their test flipped from pinning the bug to pinning the fix.

| Where | What | Test | Status |
|---|---|---|---|
| `distributions/gaussian_mixture.py` | `grad_logpdf`=0, `logpdf`=−inf far from components (1.11); `rvs()` shape `(1,d)` | `test_distributions.py` | still open |
| `surrogates/polynomial_sklearn.py` | weights discarded before WS6 | — | fixed, G-independent (WS6) |
| `modules/lhs_normal.py` | `maxmin` never assigned (3.8) | `TestLHSNormal` | fixed (G3) |
| `modules/proposals.py::BlockProposal` | sub-proposals not reseeded (1.9/A13) | `test_block_proposal_subproposals_reseeded_per_rank` | fixed (G5) |
| `modules/proposals.py::GaussRandomWalk_adaptive` | all-zero weights → `ZeroDivisionError` | `test_adaptive_random_walk_all_zero_weights_skips_adaptation_and_warns` | fixed (WS7) |
| `modules/proposals.py::PCN` + non-Gaussian prior (1.10) | targeted wrong measure silently | pCN guard tests | fixed (WS7), `FromScipy` stays rejected by decision |
| `surrogates/torch_perceptron*.py` | flattened evaluator output (3.5) | `test_surrogates.py` | fixed (WS6) |
| `torch_perceptron_minibatches.py` | `initial_training` persisted synthetic rows (3.4) | `TestInitialTrainingSyntheticRows` | fixed (WS6) |
| `post_processing` `find_best_fits` | missing log columns → silent `-inf` (P10) | `TestFindBestFits` | fixed (WS9) |
| `post_processing` `Samples(load_posterior_surrogate=True)` | `IndexError` | — | fixed: option removed (WS9) |
| `process_SAMPLER.py` adaptive `Allreduce` + `BlockProposal` | `AttributeError` | `test_i6_adaptive_block_proposal_allreduce` | fixed (G2) |
| `process_SAMPLER.py` adaptive `Allreduce` + DAMH | shape mismatch, nondeterministic | `test_i6_damh_adaptive_allreduce_shape_mismatch` | fixed (G2) |
| `process_COLLECTOR.py` | `initial_snapshots` double-counted (2.8) | `test_i9_initial_snapshots_are_counted_once` | fixed (WS8) |
| raw-buffer path + negative solver tag | `Invalid tag` MPI exception | `test_i7_negative_solver_tag_completes_and_rejects` | fixed: path removed (decision 5) |
| `SurrogateAsSolver` + `use_only_surrogate` | shape mismatch (A20) | shape tests + MPI I5 | fixed (WS3) |
| `AlgorithmBase._prepare_run` after `use_only_surrogate` | surrogate obs leaked into next stage (A11) | `test_stage_after_use_only_surrogate_starts_from_exact_observations` | fixed (WS3) |

**[bug] Frozen DAMH stage directly after an MH stage uses the stale first evaluator (found
2026-09-29, `19_efficiency_study_2026-09-28.md` §4.4, not fixed).** `Stage(algorithm="DAMH",
surrogate_model_updates=False)` placed right after an MH warm-up installs, in
`AlgorithmBase._initialize_current_approximation`, whatever evaluator message is waiting for the
request posted at start-up — the first network the collector trained (on `min_snapshots_initial`
snapshots) — and never polls again. Measured: surrogate-vs-exact RMSE 0.13–0.14 in that stage
(noise 0.01; 0.0006 in a frozen stage that follows a DAMH-SMU stage), 0 accepted of 400 000
proposals with a Hamiltonian proposal, 0.5 % with a random walk. A DAMH-SMU stage replaces the
stale evaluator within a few iterations, and a frozen stage after an SMU stage inherits a current
one, so the layouts used so far were unaffected. Fix: at the start of a non-updating DAMH stage,
drain pending evaluator messages and take the newest (or post a fresh request and wait for its
answer). Also worth a warning: a DAMH stage whose exact acceptance is exactly zero after ~1 000
iterations. Diagnostic runs: `tmp_efficiency_study_2026-09-28/runs/{D_frozen_only,
D_frozen_only_eps,X_smu_eps,X_frozen_rw}`.

**Fixed 2026-09-30.** A stage with `surrogate_model_updates=False` that fetches the chain's first
evaluator itself (frozen DAMH, and — same bug, confirmed — an MH stage with a Hamiltonian proposal
using surrogate gradients only) now calls `AlgorithmBase._install_newest_evaluator` right after that
fetch: `CommEvaluator_sampler.get_newest_evaluator` re-sends the existing `TAG_EVALUATOR_NEEDED`
int (idx of the outstanding request) and blocks; the collector
(`CommEvaluator_collector.sampler_waits_for_answer`, drops announcements whose idx was already
answered) replies at once with its current evaluator, the same one again if it has not retrained.
Stages after an SMU stage (evaluator already held), DAMH-SMU stages and `run_local` (its
`get_evaluator` already returns the newest) take no new path. The suggested "drain pending messages"
variant would not work: the newer evaluator is only sent after a new request, so nothing newer is
ever pending. Verified: manual check (MH 300 → frozen DAMH 300, `Solver_illustrative_local` with
2 ms delay, polynomial updater, `min_snapshots_initial=4`, 2 samplers + collector) frozen stage
0/300 accepted per chain and RMSE(obs_approx, obs) 7.55 before, 289/300 and 292/300 accepted with
RMSE 0.021 after; Hamiltonian MH stage 0/200 → 165/200 and 154/200 accepted; deterministic layouts
(single training on initial data) bit-identical before/after in `samples` and `raw_data`, incl.
SMU → frozen and MH → SMU → frozen; regression test
`tests/mpi/test_mpi_surrogate.py::test_frozen_damh_after_mh_uses_the_newest_evaluator` fails on the
old code (RMSE 7.21) and passes on the new. Not done: the suggested warning for a DAMH stage with
zero exact acceptance; a frozen stage after `SMU → MH` still inherits the evaluator the SMU stage
last installed (not the collector's newest).

**[bug] `toy_examples/grf_diffusion.py::Solver_diffusion_GRF.get_observations` (found 2026-09-28,
not fixed yet, author to decide).** The solution is evaluated with `cells = np.zeros(...)`
("dummy cell indices"), i.e. every measurement point is evaluated in mesh cell 0. dolfinx then
returns the bilinear extrapolation of cell 0's four nodal values to each point, not the solution
there. Consequences, all verified with a scratch script on 2026-09-28: (i) with a constant field
the profile is linear, so the extrapolation coincides with the truth and the error is invisible;
(ii) for a random field the observations differ from the true point values by up to 0.045 on the
3×3 grid (noise sd in the examples: 0.03); (iii) cell 0 touches the left Dirichlet boundary, so
only two of its nodal values are free and **the forward map has rank 2 for any number of
observation points** — this is why notes 14 §1.1 and 18 §1.1 measured "only v₁ constrained, v₂
weakly" and why adaptive pCN ran to β = 1 there. Fix: compute the colliding cells once in
`__init__` (`geometry.bb_tree` → `compute_collisions_points` → `compute_colliding_cells`) and pass
them to `eval`. The fix changes the posterior of every GRF example and the artificial observations
(`generate_artificial_observations` calls the same method), so the sampling numbers in notes 14 and
18 describe the rank-2 problem, not the diffusion problem they claim; their *relative* conclusions
(sub-chain length dominant, surrogate accuracy ceiling) are not affected in kind, but the
"posterior ≈ prior in 18 of 20 directions" statement is an artefact of the bug.

**[read]** the testing plan's item 8 prediction (`matrix_rank(sd_or_cov) ≤ 10` for `period=10`)
is wrong: `self.samples` accumulates across periods, so rank eventually reaches full.
`test_adaptive_random_walk_reaches_full_rank_covariance` asserts the real behaviour; corrected
in `07_testing_plan.md`.

## 4. Documentation corrections — [read]

- **API friction (WS5):** `use_collector=False` forecloses DAMH-SMU entirely (an `Updater` can
  only be driven by the collector rank); a no-collector DAMH stage needs a pre-trained fixed
  `surrogate_evaluator=`. Hitting `assert commEvaluator is not None` with no pointer to the fix
  is a known rough edge, documented in WS11's docs, not otherwise fixed.
- Four items from the deleted per-subsystem notes (01–05) were confirmed already fixed and
  annotated accordingly before deletion: `no_unique_samples` (C11), kd-tree exact hit (C4),
  `Evaluator.jacobian` docstring (D10), the import crash / `TestData` call (A1/A3).

## 5. Validation results and their limits (`tests/validation/test_gaussian_toy.py`)

Verified 2026-09-16, `algorithms.py` byte-identical to the pre-change tree (nothing was changed
to make this pass); tolerance 4 batch-means SE fixed *before* the runs.

| run | evaluations | max \|deviation\|/SE vs closed form | vs V1 (MH) |
|---|---|---|---|
| V1 MH | 2·10⁵ | 1.12 | — |
| V2 DAMH, wrong fixed surrogate `A'=1.3A`, K=1/5/20 | 10⁵/10⁵/6·10⁴ | 0.59/1.14/2.49 | 1.00/1.14/1.66 |
| V3 DAMH-SMU, retrained degree-1 polynomial, K=1/5/20 | 2·10⁴/2·10⁴/10⁴ | 1.82/0.87/0.68 | 2.04/1.18/0.78 |
| V3b DAMH-SMU, retrained 3-NN kd-tree (wrong *and* changing), K=1/5/20 | 3·10⁴/3·10⁴/1.5·10⁴ | 0.76/2.21/1.47 | 0.88/1.84/0.97 |

**Conclusion: the DAMH correction is correct for a fixed surrogate at K=1,5,20, and DAMH-SMU
with a surrogate refreshed inside running sub-chains also reproduces the posterior at K=1,5,20**
(`state_dependent_approximation=False`). V3 alone is weak evidence (a degree-1 fit becomes exact
for this linear toy, so outer rejections → 0); V3b (kd-tree) is the variant that stresses
finding 1.2, with 351–477 real outer rejections, and it passes too — so on this toy the
mid-sub-chain refresh produces no detectable bias; WS3's fix is a derivation-cleanliness fix
with a regression test, not a fix for an observed bias. Validation chains start from the
closed-form posterior mean (`initial_sample_type="user_specified"`) to avoid burn-in bias;
`"prior"` was unseeded before G4 and `"lhs"` visibly biased K=20 in a first sweep.

**5b. Re-run after the WS3 sub-chain freeze.** 10 passed. V2/K=1 rows identical to §5 by
construction; V3/V3b at K=5,20 run on the new frozen-sub-chain kernel and still match (V3b outer
rejections 477/472/351).

**5c. MPI communication + posterior correctness across configurations (10 tests, ~85s).**
Tolerance 4 batch-means SE, 2 sampler chains, `lhs` starts, 10% burn-in, Gelman–Rubin R̂.
**Transport is bit-exact** (pool vs in-process solver, A1; collector-shipped evaluator vs
`run_local()`, A2). **Posterior vs closed form** (mean `[0.6154, −0.3416]`):

| case | evals/chain | max dev/SE mean·cov | R̂ |
|---|---|---|---|
| B1 MH + pool | 25 000 | 1.57·1.89 | 1.000 |
| B2 MH→DAMH-SMU K=5→DAMH, poly (SMU / frozen) | 12 000 | 0.76·1.05 / 0.93·1.63 | 1.000 |
| B3 … kd-tree, wrong & changing (SMU / frozen) | 12 000 | 1.35·0.71 / 0.63·0.33 | 1.000 |
| B4 MH pCN β=0.5 | 30 000 | 0.60·0.91 | 1.000 |
| B5 adaptive MH → MH with `Allreduce`d cov | 25 000 | 1.15·1.18 | 1.000 |
| B6 in-process solver + collector, DAMH-SMU K=1 | 15 000 | 0.46·0.39 | 1.000 |
| B7 DAMH-SMU K=20 as *first* stage, `initial_snapshots` | 10 000 | 2.66·0.95 | 1.000 |
| B8 MH → Hamiltonian on NN-surrogate gradients | 8 000 | 2.42·1.63 | 1.000 |

B7/B8's 2.4–2.7 SE deviations shrank to 0.86/1.32 SE at 4× the evaluations (Monte-Carlo noise,
not bias). **No communication or correctness problem found.** Not covered here: block proposals
(`state_dependent_approximation=True` was the other gap; the feature was removed 2026-09-18).

**5d. Multi-stage DAMH with an NN surrogate built on the fly (author question, 2026-09-17).**
Closes a gap: earlier B2/B3 used poly/kd-tree, B8 only used NN gradients inside MH. Three tests
(`test_b9_mh_then_damh_smu_then_damh_with_nn_surrogate`, `test_V3c_damh_smu_with_nn_surrogate_matches_mh`,
`test_V3d_mh_then_damh_smu_then_frozen_damh_with_nn_surrogate`), NN budget deliberately capped
(50 optimizer steps/train) so it stays short of exact — outer rejections 482–707, so the
correction term is load-bearing.

| case | max dev/SE mean·cov | R̂ |
|---|---|---|
| B9 SMU / frozen stage (3 runs) | 1.19·0.73 / 1.53·0.46 (worst of 3) | 1.000 |
| V3c K=1/5/20 | 1.75·0.71 / 0.55·1.30 / 0.81·1.19 | n/a (single chain) |
| V3d SMU / frozen | 0.55·1.30 / 1.11·0.60 | n/a |

V3d additionally proves the frozen stage keeps using the SMU stage's last evaluator even though
training continues in the background: evaluator #100 got 117 283 calls, every evaluator built
after it got zero. Limits: the forward model is the 2-parameter linear toy, so this shows "a
poor, constantly-rebuilt NN surrogate does not bias the posterior," not NN accuracy on a real
problem; DAMH-with-NN-*gradients* (as opposed to NN-in-MH-only) is still untested.

**5e. GRF diffusion solver — long-run validation (2026-09-18).** Full report:
`14_grf_validation_2026-09-17.md`; outputs in `toy_examples/out_grf_validation_2026-09-17/`
(**14 GB, off-limits, delete only when the author reviews it**).

| check | result |
|---|---|
| mechanics (6 runs) | exit 0, 0 orphans, manifests finalized |
| R-A reference (pCN, 6×10⁶ states) | R̂ max 1.00017, pooled ESS ≈ 40 000 |
| **DAMH ≡ MH** (R-B Hamiltonian/NN; R-C pCN K=5/NN; R-C frozen) | max \|Δmean\|/SE ≤ 2.65, max \|Δvar\|/SE ≤ 2.06, **0/120 beyond 3 SE** |
| efficiency (ESS/eval) | MH 0.0066, DAMH-Hamiltonian 0.254 (38×), DAMH-pCN×5 0.031 (4.7×) |
| reproducibility | two identical runs byte-identical; continuation bit-exact |

Findings: **F1** `write_report`'s field-statistics loop over every state made a 37-min report
for 6.5 min of sampling → fixed with `write_report(field_statistics_max_samples=...)` (default
`None`=old behaviour). **F2** surrogate pre-rejects only 0.3–0.5% (the DAMH gain here is
proposal quality, not saved solver calls). **F3** the example is effectively rank-2 in 20
unknowns (no individual KL mode informed above 7.5% shrinkage) — any future "mode k is
informed" assertion on it would fail. **F4** (weak, flagged) one variance estimate 3.1 SE off,
not reproduced elsewhere, consistent with reference-run noise.

## 6. MPI checks (automated in `tests/mpi/`)

| Item | Fix | What the test shows |
|---|---|---|
| I1 | — | `-n 2/3/4`: exit 0, `n-1` non-empty output files |
| I2 | — | `-n 1`, no pool/collector: bit-identical to `run_local()` |
| I3 | B1 | collector never trains, `min_snapshots_initial=1e9`: exit 0 in ~5s (hung before) |
| I4 | WS8 handshake | DAMH first stage, no `initial_snapshots`: fails fast with a message (used to hang) |
| I5 | C1 | `[MH, DAMH-SMU, MH(use_only_surrogate=True)]`: surrogate available in the last stage |
| I6 | G2 | adaptive `Allreduce` + block / + DAMH: fails fast / completes, no shape mismatch |
| I7 | decision 5 | `solver_returns_tag ∈ {False,True}` incl. a `tag=-1` solver: all exit 0, rejected correctly |
| I8 | C9/C10 | continuation bit-for-bit across a pool-mode run |
| I9 | WS8 | `initial_snapshots` counted once, not twice |
| I11 | A3 | `TestData` object as `surrogate_test_data`: exit 0 |

**Not done**: I12 (2-rank protocol tests for `communication.py` — ties to finding 2.10's open
half), I10 (an MPI-integration test asserting pool vs local mode report parity — finding 2.7's
content gap itself is fixed 2026-09-18, but no automated test compares the two reports;
manual check only, see finding 2.7), I13–I15 (`TAG_UB`/RSS/busy-wait diagnostics, not
correctness tests).

## 7. Decisions — pointer

The full decision log (what was decided, when, and why) lives in `09_improvement_plan.md` §3
(round 1, 2026-09-13) and its "round 2" subsection (2026-09-16/17, decisions 9–22) plus the
2026-09-18 additions (torch threads, `field_statistics_max_samples`). Not duplicated here.
Two items from the spec drafts (`11_output_format_v2_spec.md`, `12_evaluator_contract_spec.md`)
that shaped a decision but aren't in 09's table: A30 was decided as "neither (B) nor (C)" from
the two options `11`'s draft weighed (see finding 5.7); `12`'s draft asked whether classical
surrogates should get a weighted refit or stay document-only — decided: `PolynomialSklearnUpdater`
gets a real weighted fit, RBF/kd-tree stay document-only (`supports_sample_weights=False`).

The `13_dead_code_report.md` "safe to delete" table was **not acted on** — decision 19: do not
delete dead code, some of it is implemented for planned use; that report stays a reference only.

## 8. Still open — the single authoritative list

Cross-checked against the current code on 2026-09-18 (not just against the 2026-09-17 text).
Corrections from that check are marked **⚠**. See `06_findings_consolidated.md` for the
finding-by-finding version and `09_improvement_plan.md` §1/§4/§6 for the workstream version.

### (a) Needs the author's decision

- **From the 2026-09-22 template review, still open:** (1) parameter names `mu`/`sigma` on the
  components vs `mean`/`sd` on `Normal` -- author: "later". (4) import paths for spawned solver
  processes: `Configuration.paths_to_append` CAN reach the children (they unpickle `conf`, so
  `process_CHILD` could `sys.path.extend(conf.paths_to_append)` before `get_solver_from_spec`),
  but the manager recommends moving the field to `SolverSpec` instead (applied inside
  `get_solver_from_spec`, which runs wherever the solver is built) and removing it from
  `Configuration`; author: decide later. (5a) `min_snapshots_to_update` default 0: author wants
  it for the NN; proposal: `Updater.needs_retraining(new_snapshots: int) -> bool` hook (default
  `new_snapshots > 0`, NN overrides to `True`) consulted by the collector, so a 0 default costs
  the interpolating updaters nothing -- **done 2026-09-23 (author's go after note 18 §3.1); CHANGELOG
  "Behaviour changes", §2.40.**
  Done: (2) `dim`, (3) `surrogate_initial_training_data`, (5) standardization (§2.36).

- ~~**Component aliases `Uniform`/`Lognormal`/`Beta`/`Normal` in
  `distributions/independent_components.py`**~~ **Closed 2026-09-21 -- author: remove them, keep only
  the `*Component` names.** Done the same day (CHANGELOG "Breaking changes"); no in-repo caller
  remained, `pytest tests` 482 passed / 1 skipped afterwards.

- ~~**Finding 1.1** (`state_dependent_approximation=True`): needs a derivation of the correct
  shifted sub-chain kernel and a V4 validation.~~ **Closed 2026-09-18 — feature removed**
  (decision 26, `09` §3 round 4). The derivation was attempted and fails: the shift is also
  arithmetically wrong for `subchain_max_length > 1`, and a state-dependent cheap density breaks
  delayed acceptance at `subchain_max_length = 1` too, so the previous "only K>1 is in question"
  framing (here and in `docs/`) was wrong. Field, warning and shift branch deleted; V4 dropped.
- **Finding 5.8 / decision 2** (adaptive proposal target in DAMH: second-stage rate vs overall
  rate): a real design choice with a re-tuning consequence for `adaptive_target_rate` defaults.
- **`Samples.html_report` / `load_snapshots` / `_load_snapshot_parameters_and_observations`**:
  the remaining pieces of "is the legacy (non-extended) report path still wanted?" —
  `pdf_report` (its sibling) was deleted 2026-09-18 (decision 24, `09` §3), but these three were
  explicitly **not** included in that decision and still need an author call. Newly relevant:
  `html_report` (the method) now also has **zero callers** in the tree — the one script that
  used it, `toy_examples/post_processing_example.py`, was archived as a duplicate in WS10, after
  this note was last written. `load_snapshots`/`_load_snapshot_parameters_and_observations`
  were already caller-less. If the answer for all three is "delete", it's the same shape of
  change as `pdf_report` (`grep` confirmed 0 callers, `./run_tests.sh unit` as the safety check).
- **Intuitive-usage pass, 2026-09-21 (`template_experiment_intuitive.py` notes): all closed** --
  default step size (§2.27), `Stage` proposal specs and `solver_returns_tag` removal (§2.28).

### (b) Decision-free, not done

- ~~**Finding 2.7's silent report-content gap**~~ — **fixed 2026-09-18**: `core.py` prints a
  `RuntimeWarning:`-prefixed stdout message when pool mode leaves rank 0 without a live
  `Solver`, and the report itself now says "Not available: pool mode (`use_solvers_pool=True`)
  has no live Solver object on the reporting rank." in place of `par_names`, posterior field
  statistics, and the (newly added) best-fit solver visualisation section. See
  `06_findings_consolidated.md` finding 2.7.
- ~~**Finding 2.10's sampler-side half**~~ **Closed 2026-09-18**: `get_evaluator_and_terminate()`
  now `Wait()`s the pending `TAG_UPDATE` `Isend` before dropping it. Wire protocol unchanged, so no
  matching change anywhere else. Pinned by the first I12 test
  (`tests/mpi/test_mpi_protocol.py`, 2 ranks, asserts the handle is `MPI.REQUEST_NULL` afterwards;
  checked to fail with the fix reverted).
- **Finding 4.7** — ⚠ **confirmed still present, not "unverified"** (2026-09-18): the unguarded
  `print(..., end="\r")` progress line is still on every rank (`algorithms.py:450,646`);
  matplotlib still reaches every sampler rank via a module-level import in `core.py` (not via
  the kept-by-decision `tools.py` helpers, as previously guessed).
- **WS4 seed architecture, the last mile**: `torch.manual_seed`, `initial_training`'s
  `np.random.randn`, and the save/restore-global-state pattern in `tools.py`/`test_data.py` still
  touch global RNG state. Cleanup, not a bug fix — WS4's tested acceptance criterion (two
  identical runs → identical files) is already met via `modules/seeds.py`.
- **WS2's "no `mpi4py` import" half** — ⚠ **newly listed** (2026-09-18): `Configuration` still
  imports and calls `mpi4py.MPI`; harmless in practice (auto-inits a size-1 world under plain
  `python`) but the acceptance criterion as written isn't met.
- ~~**WS6 classical-surrogate hardening**~~ — **done 2026-09-18** (author-approved): RBF
  de-duplication + `max_neighbors=50` cap + shift-fallback removal (3.3); polynomial
  `StandardScaler → PolynomialFeatures → Ridge(alpha=1e-6)` + minimum-snapshot rule (3.10).
  **Changes the exact numbers of every RBF/polynomial run** — see the two CHANGELOG
  behaviour-change entries for the evidence (condition numbers, RMSE, fit times).
- ~~**WS7 efficiency items**: block-group gradients at the full state (not zeros); Hamiltonian
  refresh inside MH stages.~~ **Both done 2026-09-18** (author-approved): `BlockProposal` fills
  the inactive groups from the tracked current sample, and an MH stage with a gradient-based
  proposal may set `surrogate_model_updates=True` to keep re-polling the collector. Sample
  stream changes only for block+Hamiltonian proposals on a non-separable model and for MH
  stages that opt in; see §2.20 and the two CHANGELOG entries.
- **WS7 adaptive-covariance regularisation** for `no_parameters>period` (3.7): the crash cases
  are fixed; singularity in high dimensions needs numerical design (shrinkage target/strength).
- **WS8 performance items**: two-step evaluator transfer instead of the 1 GiB `irecv` buffer
  (4.1), batched snapshot `vstack` (4.3).
  Performance/hardening, out of this refactor's correctness-first scope. ~~busy-wait sleep
  (4.2)~~, ~~`MPI.TAG_UB` check (2.11)~~ and ~~cross-rank `Configuration` consistency
  broadcast+assert (2.9)~~ **done 2026-09-18**, see §2 for the evidence; a
  blocking `Waitany` instead of the spin-then-sleep throttle was **not** done (it would change the
  loop structure, not just its timing).
- **WS8's I12** (2-rank protocol tests): **started 2026-09-18** —
  `tests/mpi/test_mpi_protocol.py` has the first one (the evaluator-communicator shutdown
  handshake, which closes 2.10). The rest of the protocol surface (snapshot tags, the
  `TAG_INITIAL_SURROGATE` handshake) still has no dedicated 2-rank test.
- **WS9 bullet 5 remainder**: ~~`write_report` stage selection still by index, not name~~ —
  **done 2026-09-18** (`Samples._resolve_stages` also accepts stage names). Still open: no
  general warnings-raised-during-the-run report section (only `unverified_options` shown).
- **Finding 3.9 remainder**: no input normalisation, no validation split, early stop still on
  one minibatch's loss.
- **Finding 4.5**: no cached Cholesky for correlated `Normal.logpdf`; torch evaluator still
  casts the whole module to float64 and back on every gradient call.
- **Finding 4.6 remainder**: `pd.concat` in loops, Python-loop `decompress` (the `chains_to_disp`
  half is fixed).
- **`algorithm_interfaces*.py` TODO banners**: not shortened.
- **Write-only flags** (`Updater.supports_*_persistence`, `_request_pending`,
  `snapshot_count_since_last_update`, `communication.PendingRequest.active`/`max_requests`,
  possible unfinished logic — `13_dead_code_report.md` §c/§d): **decided 2026-09-18 (decision
  25) to track as a low-priority backlog item rather than investigate now.** Not a decision to
  revisit unless it becomes a priority.

### (b2) Added 2026-09-18 by the adaptivity study (`15_adaptivity_study_2026-09-18.md` §4.3, `06` Tier 7) — decision-free unless marked

- **Ungate the covariance install** in `GaussRandomWalk_adaptive.adapt()` (7.1), **replace
  the correlation clip by shrinkage + indefinite-covariance warning** (7.2), **make
  `adaptive=True` in a DAMH stage safe or impossible** (7.3), **guard `adaptive_sample_limit`
  / bound the adaptation cost with a running covariance** (7.4), **pre-rejection / no-move
  guard** (7.5), **persist the adapted covariance + per-period `adaptive_stats.csv`, ESS per
  evaluation and per second in `summary.csv`** (7.6), recent-window acceptance for the
  hand-over and pooling ranks instead of averaging covariances.
- **Needs a decision:** carry-over of the adapted covariance into a Hamiltonian mass (7.7 —
  the right transform depends on proposal class and target; toy and GRF disagree for
  `HamiltonianInfinite`), and any step-size adaptation for the Hamiltonian family (the
  acceptance rate is uninformative there; it would have to maximise expected squared jump
  distance per evaluation).
- **Not worth doing** on this evidence: exposing `period`; a windowed acceptance estimate on
  its own; textbook adaptive Metropolis in place of the `coef` loop.
- The 4 GB `toy_examples/out_adaptivity_study_2026-09-18/` is the author's to keep or delete.

### (b3) Added 2026-09-20 by the adaptivity literature research (`16_adaptivity_options_research_2026-09-20.md` §5) — items 1, 2, 4 (step size), 6 implemented the same day (§2.21, §2.22); (b2) above is superseded where §2.22 says so (7.1, 7.2, 7.4 gone; 7.6 partly)

- **Decision-free, with literature + prototype evidence:** ~~(1) in `Algorithm_DAMH` feed `adapt()` every
  outer iteration, scoring a pre-rejected one as α = 0~~ **done 2026-09-20 (author-requested)** — one
  call added in the pre-rejected branch of `Algorithm_DAMH.run`; unit test
  `test_damh_adaptive_proposal_sees_prerejected_iterations` (fails on the old code); unit 388 /
  validation 14 / mpi 38 green; example comparison old vs new in §2.21 (prototype: 17/18 → 0/18
  divergences for every adaptation rule; theory: `α₂|₁` → 1 has no optimum, Sherlock–Thiery–Golightly
  2021); (3) report
  ESS/evaluation, ESS/second, surrogate-call count, `η`, `α₁`, `α₂|₁` per stage + a pre-rejection
  guard; ~~(6) Robbins–Monro on `pcn_beta` to 0.234~~ **done 2026-09-20** (`PCN_adaptive`, §2.22); (7) warn when the
  DAMH exact-stage acceptance leaves [0.2, 0.4] (Lykkegaard et al. 2021).
- **Decided and done 2026-09-20 (author chose after the manager's recommendation):** (2) the combination
  (shrinkage-regularised covariance of post-decision states + Robbins–Monro scale, `2.38²/d` kept,
  relative ridge, target field kept at 0.234, pooled hand-over) — not RAM; RAM stays the documented
  fallback if a real problem misbehaves (§2.22 and the efficiency comparison). (4) the step-size half:
  dual averaging at fixed `num_steps`, δ = 0.8, on the sub-chain acceptance in DAMH.
- **Still needs the author's decision:** (4b) parametrise the Hamiltonian by integration time `T`
  (user-facing: `T` instead of `num_steps`; the prototype's δ = 0.65 vs 0.8 question is open at fixed `T`); (5) mass carry-over
  as `Σ̂⁻¹` (or the surrogate's Gauss–Newton `F̃ + I`) for both Hamiltonian classes, only together
  with (4) — this **closes the 7.7 "evidence is split" question**: the GRF `Σ̂` win was an
  effective-step artefact at ε = 0.05 (16 §3.3(c), §4.3); (8) adaptive Gaussian error model on the
  surrogate likelihood; (9) ChEES trajectory-length adaptation across ranks.
- **Retracted from `15` §4.3 on prototype evidence:** items 1–2 "ungate + vanishing shrinkage" (0.03
  of oracle at d20κ100, worst hand-over; the `coef` feedback is the defect) and the §2.6 suspicion that
  textbook AM collapsed because of proposed-sample estimation (it is the missing ridge: 16–19×).
- ~~Small follow-ups from the §2.21 comparison (degenerate-weights warning; quadratic history cost)~~ —
  both gone with the §2.22 rewrite (no weight history, running statistics).
- **From §2.23 (decision-free):** `torch_perceptron_minibatches.py:168` `overflow encountered in cast`
  (float32 narrowing of the vjp vector) — 5–6 per GRF Hamiltonian run, benign so far, should be looked
  at; `surrogate_quality.csv` records NaN rmse rows for batches whose non-finite observations the
  updater then drops (cosmetic; 332 rows in `new_grf_H`); the leapfrog abort (guard b) has no counter or
  message, so whether it fired cannot be read from a log; astronomically large but FINITE proposals
  still reach the exact solver and the NN (input normalisation / outlier guard, 3.9).
- **New small follow-ups from §2.22 (decision-free):** put the carried values (covariance / β / `ε̄`) into
  the run manifest so a `None`-field run is reproducible from it (7.6's remaining half); the pCN
  `adaptive=True` initial `pcn_beta` must be strictly inside (0, 1) — `Stage.__post_init__` could say so
  before the run starts instead of `PCN_adaptive` raising at stage start.
- Design caveat recorded by the manager (not from a paper): parameters adapted for a K > 1 sub-chain
  must be frozen for the duration of one sub-chain (composition of differently-parametrised reversible
  kernels is not `π_a`-reversible, and the surrogate-transition acceptance needs reversibility).
- Raw material: `toy_examples/out_adaptivity_research_2026-09-20/` (three reviews with per-reference
  verification, prototype scripts, `results_proto.csv` 1605 runs, 13 figures) — an `out_*` directory,
  the author's to keep or delete.

### (b4) Added 2026-09-29 by the efficiency study (`19_efficiency_study_2026-09-28.md` §7) — decision-free unless marked

- **Silent dead DAMH chain.** The stale-evaluator bug above produced a chain that accepted 0 of
  400 000 proposals for 20 minutes with nothing but the per-iteration progress line. Suggest a
  warning when a stage's exact acceptance is exactly zero after N (say 1 000) iterations, and a
  start-up warning when a non-adaptive Hamiltonian/pCN/RandomWalk stage has nothing to carry from
  (it silently falls back to the library default step; §4.4).
- **[decide] Adaptation target of RandomWalk/pCN inside a DAMH sub-chain.** Both adapt on the *outer*
  acceptance probability, which pre-rejection keeps near the target while the sub-chain accepts 1–2 %
  of its steps (σ inflates to 1.5–1.8 with sub-chain 20–100). An option to score the sub-chain
  acceptance instead (note 16's α-scoring item) would test the alternative (§4.2). **Measured
  2026-09-29 (`21_pcn_investigation_2026-09-29.md` §4):** with a 200-step pCN sub-chain the adaptive
  β runs to 0.25 (sub-chain acceptance 0.3 %, 0.027 ESS/eval) while a fixed β = 0.10 (sub-chain
  acceptance 11 %) gives 0.063 — 2.3×. The defect is real and grows with the sub-chain length.
- **[design] Generalised pCN.** pCN is isotropic in the prior's internal space; on the corrected GRF
  posterior (eigen-sd 1.02 → 0.087) it is 10–16× behind the covariance random walk at both proposals'
  optima, and 10× behind the Hamiltonian proposal in DAMH at equal surrogate cost (note 21). A pCN
  whose reference Gaussian is the learned posterior covariance (with the corresponding prior-ratio
  correction in the acceptance) would remove the handicap; the library has no such proposal. **Side-tested 2026-09-30 (note 21 §8,
  stand-alone script, no library change):** with the covariance the adaptive random walk actually
  learned, gpCN at β 0.4–0.6 gives 2–2.5× the covariance random walk and 25× plain pCN on P1; the
  `I + low rank` form (prior in the uninformed directions, keeps the function-space robustness) is as
  good as the full one; β = 1 is only good with the exact posterior covariance. ≈ 30 lines +
  a posterior-recovery test if implemented.
- **Frozen-stage slowdown of random-walk DAMH.** With `surrogate_model_updates=False` and
  `send_snapshots_to_collector=False` the frozen stage took 2–3× the wall time of the DAMH-SMU stage
  doing the same surrogate work (`B_rw_50`: 491 → 1497 s; `E_rw_50`: 383 → 3042 s); Hamiltonian
  schemes show no such gap. Unexplained; needs a profile of the sampler loop in that configuration (§6).
- **Polynomial/RBF + `min_snapshots_to_update=0` at 10⁵ snapshots stalls the samplers.** Degree-3
  polynomial: 552 s for a 20 000-evaluation MH warm-up that takes 22 s with the network, 8 176 s for
  the DAMH-SMU stage; RBF (50 neighbours) timed out after 4 h. The default `0` is right for the
  network (trains continuously on the idle collector) and wrong for refit-from-scratch updaters when
  the snapshot count is large; a start-up note, or a size-dependent default for those updaters, would
  help (§4.3).

### (c) Future work by design (deliberately deferred, not "not done")

- **Output-format converter** for pre-v2 `out_*` directories — decision 6 says no converter
  unless actually needed.
- **`refresh_within_subchain=True`** as a studied DAMH-SMU variant — deliberately not added (no
  feature flags by default).
- **Thread pinning under other MPI launchers** — superseded: the 2026-09-18 decision made
  `torch_threads` explicit regardless of launcher instead of re-measuring per launcher.
- Adaptive-target-rate semantics and `HamiltonianInfinite` parametrisation also appear in (a) —
  not contradictory: *whether* to resolve them needs a decision; *if* resolved, the work itself is
  future work either way. (`state_dependent_approximation` was in this list too until its removal
  on 2026-09-18.)

### Not code, the author's own call

`library_notes/`, `tests/`, `pytest.ini`, `run_tests.sh`, `CHANGELOG.md` and `CLAUDE.md` were
untracked as of 2026-09-17; per CLAUDE.md this session makes no git commits — committing (or
not) any of this remains the author's call, as it always was.

## 2026-10-08 — Problem split, continuation, lineage report (flagged for the author's review)

Implemented (uncommitted, `working_Kuba`), all byte-identical for plain runs (md5 of samples/notes vs pre-change
references; local and 2-rank MPI), unit+validation suite green, MPI suite with only the 3 pre-existing failures:

- `SamplingFramework` -> `Problem(prior, likelihood, solver)` + `run_sampling`/`run_sampling_local` -> `SamplingRun`
  (`write_report`, `load`). Sizes resolved explicit > solver instance > prior/likelihood dimension; dimension-free
  `Normal(mean=scalar)` broadcast; checks C2 (child declared sizes, new gather in `process_CHILD`/`process_SOLVER`)
  and C3 (first-evaluation shape). `Configuration(output_dir, no_parameters=None, no_observations=None, ...)`.
- `SamplingRun.continue_sampling(_local)(conf, stages, chains=..., problem=..., surrogate_*)`: lineage stage numbering
  (`alg%04d` continues), seeds `+ 1_000_000 * generation` (disjoint from earlier runs while
  `10 * no_stages_lineage * no_samplers < 1e6`), carry-over of the last adaptive state, surrogate reuse from the
  checkpoint, test data reuse, A30 flag across runs. New `Configuration` fields `stage_index_offset`,
  `no_stages_lineage`, `lineage_generation` (set by `continue_sampling` only).
- Lineage report (`include_previous`, default = lineage iff same Problem throughout) and the selection mask
  `post_processing_output/selection.json` (`write_report(selection=...)`, re-run via `SamplingRun.load(dir).write_report()`).

Items the author should look at:
1. **Pre-existing MPI test failures** b5/b11/b12 (`test_mpi_posterior.py`): they expect carry-over lines that
   `process_SAMPLER` prints only with `conf.debug=True` since c518457. Fix = `debug=True` in the three drivers or
   ungate the print. Not touched.
2. **Behaviour change in reports**: `is_excluded` stages are now dropped from the default report (selection default
   include=0). Numbers change for runs with such stages. Pass `selection=False` for the old content.
3. **`LocalSurrogateManager`** no longer re-adds snapshots an updater already restored (a reused network in a local
   run was trained on its data twice before). Behaviour change for that pattern only.
4. **Seed decision taken by the manager** (not the author): generation offset 1e6 per continuation; `chains="lhs"`
   in a continuation draws a new design (LHS seed shifted). Old manual `initial_sample_type="continued"` unchanged.
5. **Surrogate persistence**: `PolynomialSklearnUpdater` gained `save_state`/`load_state`; RBF and k-d tree have none,
   so a continuation of such a run starts without a surrogate (a DAMH first stage is refused by the deadlock check).
   Plain runs do not auto-save their surrogate; continued runs do. `SurrogateRestart.save()` is a silent no-op with
   zero snapshots.
6. `SamplingRun.load(dir)` without a `Problem` then `continue_sampling(problem=...)` records `same_problem=False`
   even if it is the same problem (pass `problem` to `load` instead).
7. Docs agent fixed a stray token in `toy_examples/sampling_diffusion_grf_simplified.py` (`...dim=no_parameters)sd`).
8. Specs used for the work: `<scratchpad>/API_SPEC_{problem_split,continuation,lineage_report}.md` (session
   scratchpad, not in the repo); the decisions they encode are in the chat of 2026-10-08.

### 2026-10-08 (later) — automatic mode `run_sampling_auto` / `run_sampling_local_auto` (flagged)

Implemented per note 25 §5 with today's components (no S1/S2 yet): `surrDAMH/auto.py` (planner `plan_auto`, constants
documented as placeholders), `Problem.run_sampling_auto(conf, budget|time_limit, mode="robust"|"fast",
surrogate_updater=, surrogate_test_data=)`, manifest `auto` entry, `run.auto`. Tests: 25 unit + 3 MPI; suites green;
plain paths byte-identical. Smoke run on the GRF problem (d=20, 6000 evaluations, 2 chains, default network): both modes
complete; robust pre-rejects ~70 %, fast ~20 %; posterior means differ at the Monte-Carlo level of that budget
(not a validation — note 25 §6 is the plan). Items:
1. **Placeholder numbers** (`auto.py` constants): warm-up `clip(20d, 5 %, 25 %)`, 4 chunks, `50d` per-chain floor,
   held-out `min(256, max(2d, 2 % budget))`, `min_snapshots_initial = min(10d, n0·C/2)`, `min_snapshots_to_update =
   max(20, 2d)`, network `(64, 64)` silu adamw seed 0, Hamiltonian `num_steps=30` dimension_robust. All chosen by the
   manager; to be tuned by the validation plan.
2. Auto sets `initial_sample_type="lhs"` when the user left `"prior"`; keeps user-set `min_snapshots_*`; **fast mode
   raises** on `use_surrogate_gradients=False` / `transform_before_surrogate=True` (deviation from the spec: a note
   would not have prevented the run-time failure).
3. Held-out data are generated on the collector only and only with an in-process solver (pool mode: none, a note);
   the local runner saves but does not monitor them.
4. The default network is constructed on every rank (only the collector trains it) — as in user scripts.
5. `continue_sampling_auto` does not exist; Auto refuses lineage fields.
6. **Report bug fixed (found by the auto example):** `write_report` raised `IndexError` when the first stage was not
   displayed (`stages_to_disp=[1,…]`, or an `is_excluded` warm-up dropped by the default selection). Pre-existing;
   fixed in `core._write_report_rank0` (the in-memory summary keeps all stages); regression tests in
   `tests/unit/test_report_stage_subset.py`. The lineage tests had not caught it because they pass
   `include_expensive_sections=False`.
7. **Auto is preliminary (author's question 2026-10-09):** exact per installed surrogate, but the NN retraining is an
   adaptive component without A4/A5 (note 18); S2/S3/D4 not implemented. Stated now in `docs/running.md` and the
   CHANGELOG. Whole-process matrix 2026-10-09 (`<scratchpad>/matrix_driver2.py`, linear-Gaussian, closed form): plain,
   continuation (lineage), auto robust, auto fast × {Solver instance (-n 3), SolverSpec + pool (-n 4)} all complete with
   reports; every posterior mean within 0.05 posterior sd of the exact one; instance and pool chains byte-equal for
   the plain run. In pool mode Auto has no held-out set (noted in `run.auto["notes"]`).
8. **`is_excluded` semantics and the Auto warm-up (2026-10-09, author question):** `is_excluded` makes the NEXT stage restart
   from the state the excluded stage started at (throwaway/exploration semantics). Auto's warm-up used it, so chunk 1
   restarted at the LHS point (verified on the 2026-10-09 runs). Fix per author decision: new `Stage.burn_in` (chain
   continues; samples not in the posterior by default), used by Auto and the Hamiltonian example; `is_excluded` unchanged.
9. **Report redesign (author decision 2026-10-09):** every chain of every stage is loaded and shown; the selection mask
   decides only the posterior set (`Samples.posterior_view()` feeds the pooled sections); badges "in posterior / not in
   posterior (burn-in stage | excluded stage | excluded by user)"; user-note box (top of the overall section and in
   "Selection and re-run") with the exact file path and re-run command; `summary.csv` lists all stages + column
   `chains_in_posterior`; `write_report` now returns the full `Samples` (masked subset via `.posterior_view()`).
   Numbers unchanged for runs without exclusions (regression tests + manual check). `summary.csv` autocorr/CpUS are over
   all chains (the HTML 4.4/4.8 use the posterior). Removed the `print("Stages:", ...)` line from `calculate_CpUS`.

### 2026-10-09 — S0 bounded prior `Problem(prior_bound=8.0)` (flagged for the author's review)

1. **`notes` CSV is not byte-identical:** the spec appends the column `out_of_bounds`; plain runs keep `samples`,
   `raw_data`, `subchain_stats`, `last_sample` byte-identical and the first five `notes` columns byte-identical (always
   `out_of_bounds=0` there). `Samples.summarize` used to drop the LAST notes column assuming it was `seed`; now drops
   `seed` by name, so the summary/HTML table gains an `out_of_bounds` column.
2. **Priors other than Normal / PriorIndependentComponents / GaussianMixture / FromScipy(multivariate_normal)** now
   raise `ValueError` at `Problem(...)` unless `prior_bound=None` (spec named only FromScipy; no guessing from
   `mean`/`get_covariance()` was added). Two stub-prior tests in `tests/unit/test_problem.py` now pass `prior_bound=None`.
3. **Spec figure corrected:** removed mass for R = 8 is `d * 1.24e-15` = 1.2e-13 at d = 100, slightly ABOVE the spec's
   "below 1e-13 for d <= 100"; docs state the exact figure.
4. **Fix beyond the spec (DAMH):** a sub-chain none of whose steps was evaluated (all non-finite or out of bounds) right
   after a new evaluator arrived left the chain state scored with the OLD surrogate for the next sub-chain (stale
   `log L~(x)` in its first ratio -> the DA correction did not telescope under one surrogate). Pre-existing for the
   non-finite case, much likelier with a small box; now carried over (`_surrogate_rescore_pending`). Cannot occur in a
   run without such proposals (byte identity holds). Test `test_prior_bound.py::test_damh_rescores_...`.
5. Sub-chain out-of-box steps each write a `prerejected` raw_data row (tag -3) — with a tiny box and a large scale,
   `raw_data` grows by up to `subchain_length` rows per outer iteration (manual MPI check: 8587 such rows in 40 evals).
10. **S2 implemented (2026-10-09, author decisions in chat):** `Stage.exact_step_probability`, `Stage.audit_prerejected`
    (DAMH only; MH resets with a warning); own adaptive random walk for the exact step (seed `seed0+5`, not pooled/carried);
    kernel-choice/audit stream `seed0+4`; `subchain_stats.kernel`, `notes` columns `exact_steps, exact_accepted, audited,
    audit_hidden`, `raw_data` state type `audited`; audits count toward `max_evaluations`; Auto chunks use 0.05 / 0.05
    (placeholders). Byte-identical with both fields 0 (42 md5s). Items for the author: (a) the placeholder weights;
    (b) one audit draw per pre-rejected iteration even when nothing is auditable (keeps the stream simple);
    (c) `Samples.load_snapshots` keeps `audited` rows with its approximate row-position weights; (d) the non-finite
    warning inside an exact step names the stage proposal's class, not the exact random walk; (e) the exact step scores
    with the installed evaluator and does not poll for a newer one (the next sub-chain does).
11. **S3 implemented (2026-10-09):** `Stage.polyak_averaging` (off by default; Auto chunks on); `Evaluator.averageable_state()` /
    `with_averageable_state()`; one install point `AlgorithmBase._install_evaluator` (average, then finiteness check);
    `notes` column `polyak_updates`. Byte-identical with the flag off (18 files incl. Hamiltonian). Items for the author:
    (a) **chains can receive different evaluator sequences** (the collector answers only posted requests), so their
    averaged networks may differ — each chain stays exact per installed surrogate, but note 18's "same kernel on every
    rank" wording does not hold for the averaged network; (b) in a frozen stage the newest evaluator REPLACES the start-up
    one in the average (k stays 1); (c) the `use_only_surrogate` `as_solver()` path still uses the raw evaluator;
    (d) float64 networks cannot be evaluated at all (pre-existing: `PyTorchNNEvaluator.__call__` is float32).
12. **S1 implemented (2026-10-09):** `surrDAMH/modules/error_model.py` (`estimate_error_model` LW-shrunk full cov for m ≤ 50,
    diagonal above; `corrected_likelihood` = `Normal(mean = y − ε̄, cov = Σ_noise + Σ_surr)` with the RELATIVE normalisation
    −½ log det Σ_tot + ½ log det Σ_noise so log L̃ stays on the exact scale — agent's choice, affects raw_data and the audit
    statistic; confirm); `Stage.surrogate_error_model` (off by default; Auto chunks on); the model travels on the pickled
    evaluator; estimated on the collector/local manager from all snapshots ∪ held-out residuals; `surrogate_quality.csv`
    columns `error_bias_norm`, `error_cov_trace`; averaged by S3 when both flags are on. Exactness with a biased surrogate
    verified (posterior within 1 SE; stage-2 acceptance 0.39 → 0.74). Items: (a) `use_only_surrogate` stages are not
    corrected; (b) the collector evaluates each new surrogate on all snapshots once per retraining (cost O(n), even when
    no stage uses S1); (c) local runs keep the error-model history in memory, no CSV; (d) a scipy `cho_solve` with
    non-finite input now passes with `check_finite=False` (divergent trajectories).
13. **Study 2026-10-09 (`27_s3_s1_efficiency_study_2026-10-09.md`), items for the author:**
    (a) **Robust-mode layout is the weak point**: RW DAMH with sub-chain length 1 reaches MH-level ESS/eval on GRF
    (0.015–0.021) while the same RW with sub-chain 20 reaches 0.139 (6.8×) and the fast mode 0.66–0.70. The sub-chain
    length 1 was chosen because of the S6 defect (sub-chain proposals adapt on the OUTER acceptance, note 21 §6 item 4).
    Proposal: implement S6, then set the robust chunks to a sub-chain length placeholder (~20) — a decision.
    (b) **Polyak costs 2.3–4.2× in the FIRST chunk on P1** (network still learning), nothing afterwards; proposal: start
    the average only after the first k0 networks of a chunk, or skip it in chunk 1 — a decision (theory: the first chunk
    is then a non-diminishing phase of finite length; harmless for the asymptotics).
    (c) **Error model**: 2.4–3.6× on P1 robust, `audit_hidden` 0 vs ~290 per 5 runs; free on GRF. Keep on.
    (d) **Fast-mode Hamiltonian trajectories leave the ±8 box in 2–7 % of DAMH iterations** on posteriors with sd ≤ 1:
    most likely the dual-averaging restart at each chunk (`mu = log(10·ε0)` overshoot) — to investigate; carrying the
    dual-averaging state across chunks would remove the restarts.
    (e) **The shipped GRF example is a near-prior posterior** (rank-2 forward map, note 14 F3; reference sd 0.8–1.0): P2b
    produced no blind spot, so "S1 in a blind spot" is COULD NOT CHECK on it; use the harder GRF of note 19 for the
    validation plan.
14. **S6 implemented (2026-10-10): adaptive `RandomWalk`/`PCN` in a DAMH stage adapt on the sub-chain's own acceptance**
    (note 21 §6 item 4; CHANGELOG "Behaviour changes" 2026-10-10). `GaussRandomWalk_adaptive`/`PCN_adaptive.adapt`: one
    Robbins-Monro scale step per sub-chain step (new counter `n_scale`); shape/period/`adaptive_stats`/pooling keyed on
    outer calls `n` as before; MH path bit for bit. Adapted step at the end of a 20 000-evaluation DAMH stage, 2-D
    linear-Gaussian, exact surrogate, 3 seeds (raw: session scratchpad `s6/`):

    | proposal | K | BEFORE | AFTER | best fixed (ESS per sub-chain step) | ESS/eval BEFORE → AFTER |
    |---|---|---|---|---|---|
    | RW sd | 1 | 0.587 | 0.724 | 0.45 | 0.376 → 0.438 |
    | RW sd | 5 | 1.50 | 0.715 | 0.45 | 0.622 → 0.654 |
    | RW sd | 20 | 3.03 | 0.716 | 0.45 | 0.665 → 0.855 |
    | pCN β | 1 | 0.579 | 0.708 | 0.45 | 0.376 → 0.470 |
    | pCN β | 5 | 1.000 | 0.705 | 0.6 | 0.700 → 0.653 |
    | pCN β | 20 | 1.000 | 0.705 | 0.45 | 0.878 → 0.876 |

    Items for the author: (a) **pCN K = 5 loses 7 % ESS per exact evaluation** on this exact-surrogate toy (gains 1.5× per
    sub-chain step) — ESS/eval with free pre-rejections rewards over-large steps; confirm that is acceptable; (b) K = 1
    adaptive DAMH stages also change (pre-rejected iterations: 0 → sub-chain probability; with an inexact surrogate the
    moved iterations too); (c) naming: the spec asked for `n` = scale counter and `n_outer` = shape counter; implemented
    the other way round (`n` keeps its meaning everywhere — adapted_state, adaptive_stats, pooling — and `n_scale` is new),
    so no reader of `n` changes; (d) the residual ≈ 1.6× above the per-step optimum is the 0.234 target in d = 2 (MH has it
    too); (e) the robust-mode sub-chain length (item 13 (a)) is now unblocked but unchanged — a decision; (f) the HTML
    report's adaptation-section text was updated to the new signal; not re-checked visually.
15. **Study 2026-10-10 (`28_illustrative_2d_efficiency_2026-10-10.md`), items for the author:**
    (a) **A DAMH stage stopped only by `max_evaluations` can effectively never end**: with a fixed Hamiltonian step 0.4,
    96 % of proposals left the ±8 box and were rejected without an exact evaluation (~2 exact evaluations per second),
    so the stage hung until the 900 s timeout (`runs/eps0.4*`). Needed: a stall guard (stop or demote after N consecutive
    iterations without an exact evaluation, or an iteration cap derived from `max_evaluations`) — part of S5; Auto must
    never be able to hang.
    (b) **The illustrative posterior is bimodal** (modes (−1.81, 0.11) and (1.39, −0.80), saddle 11 nats below, left arm
    30 % of the mass). Hamiltonian settings without exact steps trap one chain in the narrow arm (12 of 27 round-1 runs);
    with S2 exact steps the Hamiltonian is correct 5/5 but slow (cand2 1.6× MH); adaptive pCN with sub-chain 1 on the
    (32,32) network is the best (5.3× MH per evaluation, 5/5 correct). Neither Auto mode tries pCN; Auto fast 1/5
    correct, Auto robust 1/5 correct (sub-chain 1, 73 % pre-rejection, safeguards 27 % of the budget).
    (c) The audit found hidden mass only in Auto robust runs (1–37 per run); Hamiltonian runs 0–1.
    (d) Repetitions shifted seeds via `lineage_generation` (a misuse of that field for a seed offset) — a proper
    `seed_offset` for repeated experiments would be cleaner.
    (e) Pending items (dual-averaging state and Welford statistics across chunks, delayed Polyak) affect the chunked and
    safeguarded configurations; the numbers of those rows may change.
16. **C1 (2026-10-11): one persistent posterior-covariance estimate, `mass="covariance"`, `integration_time`, carried
    dual averaging** (CHANGELOG 2026-10-11 has the evidence tables; scratchpad `c1/` of that session). Items for the author:
    (a) **Statistics are never discarded, burn-in included** (spec): the shape keeps the warm-up's initial transient; on the
    10-D anisotropic problem the long MH → DAMH stage-2 shape error went 0.039 → 0.046 (others improved or unchanged).
    A burn-in-aware reset or down-weighting would be a decision.
    (b) **Covariance mass + `T = 3` is antithetic**: ESS/eval of the mean 67-72× the identity mass, of second moments only
    1.6-2.2× (with `M ≈ Σ⁻¹` and `T ≈ π` the flow maps x → −x in whitened coordinates). Jittering `T` (note 16 §5 item 4)
    is the standard fix; not in the spec, not implemented. `AUTO_FAST_INTEGRATION_TIME = 3.0` is a placeholder.
    (c) **Beyond the spec**: `num_steps` derived from `T` is capped at 1000 (`INTEGRATION_TIME_MAX_STEPS`) so a transiently
    tiny dual-averaged step cannot make one proposal unboundedly expensive; the `num_steps` trace column is appended only
    for an `integration_time` stage (existing traces and the B12 column check unchanged); every stage now writes a
    `carry_over/<stage>.npz` (non-adaptive: the statistics only) and `run_manifest.json` gains `proposal_resolution`.
    (d) The S2 exact step's own random walk keeps PRIVATE statistics (so S2 stages stay byte-identical); it could read the
    shared object instead — a decision.
    (e) The dual-averaging carry continues only on an equal resolved mass; with `mass="covariance"` the statistics grow
    during every stage, so consecutive covariance-mass stages always restart ("mass changed") — continuation in practice
    happens for explicit masses only. The integrator is not part of the "same mass" test (per spec).
    (f) Spec `Hamiltonian.num_steps` default changed from `10` to `None` (resolved to 10 in `__post_init__`), so the
    printed spec and the manifest still show 10; `integration_time` appears as a new field in `describe()`/manifest.
    (g) Not checked visually: the HTML report's new carry-over rows.
17. **C1b (2026-10-11): jitter, dual-averaging continuation across a mass change, burn-in discount, S2 exact step on the
    shared statistics** (CHANGELOG 2026-10-11 "C1b" has the evidence tables; scratchpad `c1b/` of that session). Items for
    the author:
    (a) **Burn-in discount vs. shrinkage**: the weight discount (`n ← max(100, 10 d)`) also feeds the estimator's shrinkage
    `δ = min(1, 2d/n)` = 0.2, so a `mass="covariance"` stage right after a burn-in starts from a more isotropic mass (10-D:
    cond of the preconditioned target 4.4 → 10.6, mean-ESS −16 %); from a far start both versions are poor. Options: the
    spec's alternative (rebuild from the second half of the burn-in states), or a separate "shrinkage count" kept at the
    undiscounted `n`. Not decided, not implemented. The RW shape gains clearly (C1 item 16 (a) resolved).
    (b) **Step-rescaling factor**: derived `(det M_new / det M_old)^(1/(2d))` — the spec's tentative
    `sqrt(det Σ̂_new / det Σ̂_old)^(1/d)` has the inverse exponent (checked analytically and by a leapfrog equivalence test).
    The geometric mean is a compromise: identity → Σ⁻¹ on the 10-D problem predicts ×6.3, the dual averaging ends at ×15.
    (c) **T = π/2 (Auto placeholder)** loses the antithetic "super-efficiency" for the mean (10-D Auto: x 0.67 → 0.22) while
    x² gains 3.6×; T = 3 with jitter 0.5 gives x / x² = 0.85 / 0.25 there. Which functional to optimise is a decision.
    (d) In Auto the chunk-2 restart persists (r = 2.2-2.4 in 10-D with the discount, 0.23-0.32 without; 0.8 in 2-D): the
    warm-up's statistics and chunk 1's differ by more than 20 %. Chunks 3-4 continue.
    (e) **Beyond the spec**: the discount is applied AFTER the adaptive hand-over (so the burn-in stage's carried random-walk
    scale stays byte-identical); the exact random walk installs its shape at construction when ≥ 100 states exist (the
    stage random walk waits for its first period boundary); `proposal_resolution` gains `mass_change_r`,
    `integration_time_jitter`, `posterior_statistics_discounted_from_n`, and `"fresh (mass changed)"` became
    `"restarted (mass changed)"`; jitter > 0 without `integration_time` raises.
    (f) S on the 2-D S2 setups is neutral (within seed spread); no anisotropic S2 case was measured.
18. **Stage-end pooling fix + `n_seen` shrinkage (2026-10-11; CHANGELOG "Bug fixes" 2026-10-11; scratchpad `c1c/`).**
    (a) Bug: the stage-end `Allgather` pooled the ranks' FULL statistics, each containing the shared start, so with `R`
    samplers the history was counted `R` times per boundary (2 samplers, 3 stages: n = 1200/3600/8400 vs true
    1200/2400/3600). Fixed with `begin_stage()` / `stage_increment_vector()` / `finish_stage(rows)` on
    `PosteriorStatistics` (the increment is a second Welford object fed by `update()`, so every algorithm update point is
    covered without touching `algorithms.py`). With ONE row `finish_stage` keeps the former single-row formula on the
    full object (bit-identity of local / one-sampler runs) instead of `start ⊕ increment` — mathematically equal, not
    bitwise. Any multi-stage multi-sampler result produced since C1 (incl. Auto runs with ≥ 2 chains) used biased
    statistics.
    (b) Decision 1 implemented: shrinkage δ from `max(n, n_seen)`; resolves item 17 (a). The 10-D burn-in case gets the
    pre-C1b mass back exactly (cond 4.35); its ESS/eval (1.43 ± 0.44, 3 seeds) is within the seed spread of both
    1.60 (pre-C1b) and 1.34 (C1b) — not resolved with 3 seeds.
    (c) Not changed, for the author: `proposal_resolution["mass_source"]` still prints `covariance (n=<discounted n>)`
    and `posterior_statistics_n_end` is the discounted `n` (no `n_seen` in the manifest; it is in `carry_over/` and the
    HTML report's carry-over rows, the latter not checked visually). `merge()` now sums `n_seen`; `from_rows` sets
    `n_seen = n`. Carry-over files gain `carry_over__posterior_statistics_n_seen` on every stage.

19. **Step-size tuning study, Part 1 only (2026-10-12; `29_step_size_tuning_study_2026-10-12.md`; Parts 2/3 on the exact
    safety kernel not run — author decision 2026-10-12). Flagged, nothing changed in the package beyond prerequisites P1
    (`Configuration.seed_offset`) and P2 (`Stage.exact_step_scale`, unexercised by any run):**
    (a) **MH-stage adaptive Hamiltonian step collapse — low priority, not a planned usage** (note 29 §2.6; cause
    corrected 2026-10-12, the first version said "untrained network at start", which is wrong): with
    `algorithm="MH"`, `surrogate_model_updates=True` and the Hamiltonian on network gradients, the exact acceptance
    has a ceiling below 1 as ε → 0 (the trajectory conserves the surrogate energy, not the exact one; ≈ the DAMH outer
    acceptance: 0.5 on L10, 0.2–0.3 on B2). With the ceiling under the target 0.9 the dual averaging drives the step to
    10⁻⁵–10⁻⁴ within 10 updates; `num_steps = T/ε` saturates at the 1 000-step cap, the effective trajectory shrinks to
    0.01–0.5 and only then reaches the target; a 3 000-evaluation stage took 996 s (B2) / 671 s (L10) vs 10–27 s in
    DAMH. DAMH is immune (sub-chain acceptance, surrogate vs itself, goes to 1). Supported and documented (WS7) but
    built by no example or Auto layout. Options when it matters: sharpen the `docs/stages.md` warning (adaptive step
    unsuitable here), warn or fix the step at stage construction, or stop adapting and report at the step cap.
    (b) **Non-terminating DAMH stage with a too-large fixed step** (note 29 §1.2, §3): fixed `step_size ≥ 2 ε*` pre-rejects
    45–100 % of proposals (out-of-box), `p1fix_B2_T3_f2_r0` ran 328 816 iterations for 1 726 of 3 000 evaluations per
    chain before being killed; the scan needed `time_limit = 90 s`. Same failure as note 28's ε = 0.4. Decision needed:
    a default cap on pre-rejections per accepted sample (or per exact evaluation) that ends the stage with a reported
    failure instead of running forever.
    (c) **B2 dual averaging not converged at 3 000 evaluations per chain** (note 29 §2.4): the live and frozen step still
    fall 24–39 % during the second half of the stage, replicates differ 2× in `eps_bar`, and the first ~500 updates run
    at 10–100× the final step (`mu = log(10 ε₀)` start, largest live step 673 at a = 0.6) with out-of-box pre-rejections
    up to 18 %. On L10/G20 the transient is ≤ 2× and the drift ≤ 4 %. Information for the note-26 plan (eps dual
    averaging): the start-up overshoot is problem dependent and the per-stage freeze may be too early on rough posteriors.
    (d) **Surrogate error model (S1) costs 2.4× ESS/eval on L10 — confirmed 2026-10-12 with 3 + 3 runs** (note 29 §2.7;
    first seen in the single runs of §2.5): on at a = 0.9, T = 5: 0.113 ± 0.026; off: 0.267 ± 0.051; every "off" replicate
    beats every "on" one; outer acceptance 0.52 → 0.77, adapted step and trajectory length unchanged; all 6 pass the
    posterior check. Opposite sign to note 27's P1 (S1 gives 2.4–3.6× in robust mode). **Decision needed**: S1 is on by
    default in both Auto modes (note 25); it pays when the surrogate is biased and costs 2.4× when it is accurate. The
    obvious candidate is a conditional default (on only while the held-out residual covariance is large relative to
    the noise covariance, re-decided at each chunk start) — not implemented, not specified.
    (f) **Fixed `exact_step_scale` (P2) inherits the warm-up's covariance error** (note 29 §2.7, smoke runs): the exact
    random walk's covariance is `scale · 2.38²/d · Σ̂` with Σ̂ the discounted statistics at stage start; on L10 Σ̂'s
    trace was 3.20 vs the true 0.62 (the prior-scale warm-up has not resolved the 0.05–0.5 posterior sds), so at scale 1
    the exact step accepted 2.6 % (B2 7 %, G20 28 % with Σ̂ within 20 % of the truth). Non-adaptive by design, so
    nothing corrects it within the stage. Information for Part 2 (scale grid must reach ~0.05 on L10) and for the S2
    default in Auto: an exact step scaled from the previous chunk's end statistics, or the adaptive exact walk
    (`exact_step_scale=None`), is safer than a fixed scale from the warm-up. All P2 manifest/notes/subchain_stats
    fields verified present and consistent in the three smoke runs; no code change needed for P2 itself.
    (e) **Information, not a defect**: "steps are forced too small" is false for ESS per exact evaluation — the adapted
    step at a = 0.9 is ≥ 4× larger than the best fixed step on L10/G20 (sub-chain acceptance 0.99, scan edge), while
    per second the adapted step is the best; the right target depends on the cost ratio, which is the note-26
    `K*`/cost-model question. Low targets a ≤ 0.7 gave biased runs on B2/G20 in 8 of 16 cells; not separated from the
    step size itself (G20 diagnostic with the same step fixed: 1 of 3 poor vs 3 of 3).
20. **C2 combined proposal implemented (2026-10-12; CHANGELOG 2026-10-12; note 25 §9 status line). Flagged for review:**
    (a) **Two cuts from D8, approved by the author in session**: V1 carry-over keying (flat keys, two adaptive components of
    one type refused) instead of positional keys; trace of the first adaptive component only instead of per-component
    files. Both can be added later without breaking what exists (positional keys would be a new carry-over key; per-
    component trace files a new directory layout).
    (b) **Pinned-hash byte-identity test** (`tests/unit/test_mixture.py::test_fixed_block_runs_are_byte_identical_to_before_c2`):
    MD5 of every output file of three fixed-Block stages, recorded in this container from the pre-C2 code. It proves the
    C2 diff changed nothing for fixed Blocks, but the hashes are environment-specific (BLAS/float formatting): on another
    machine it may fail without a regression. Decision: keep as is, or demote to a documented manual check.
    (c) **Adaptive Block sub-proposals keep private group-dimension statistics** that are not pooled across ranks (a Block
    hands nothing over, so harmless), and the HTML report's carry-over block does not show the `component<k>.*` summary
    keys (no crash). Cosmetic; add a display when a mixture stage appears in a report that matters.
    (d) **`Stage.describe()` now prints component lines also for existing fixed Blocks** (console only, not in any file).
    (e) Not changed, by design: the DAMH sub-chain of one outer iteration uses the component drawn for that iteration for
    all its steps (sub-chain length > 1 does not re-draw per step).
    (f) **One existing MPI test inverted**: `tests/mpi/test_mpi_hangs.py::test_i6_adaptive_block_proposal_allreduce` asserted the
    G2 refusal (finding 2.5); it is now `test_i6_adaptive_block_proposal_pools_and_finishes` (2 sampler ranks pool the adaptive
    sub-proposal, exit 0, no carry-over, `adaptive_stats_component == 0`). Full MPI suite after C2: 59 passed.
21. **C3 tempered-trajectory Hamiltonian implemented (2026-10-12; note 30; CHANGELOG 2026-10-12). Flagged for review:**
    (a) **Manifest `stages` entries gain `tempered_fraction: 0.0`, `tempered_beta: 1.0` for EVERY `Hamiltonian` spec**
    (`_json_safe` writes all dataclass fields, as C1's `integration_time*` did): additive keys in `run_manifest.json` of
    existing configurations; `proposal_resolution` gains keys only when tempering is on. Accept or special-case.
    (b) **`tempered_skipped` is a conditional last `notes` column** (only when the stage proposal or a component tempers);
    readers select by name. The local runner's `StageResult` has no counter field; the stage-end print has it.
    (c) **Pinned-hash byte-identity test** for untempered Hamiltonian runs (both integrators), environment-specific like
    item 20(b); same decision applies.
    (d) **Crossings cannot be attributed to a mixture component** (no component column in `subchain_stats`, C2 cut);
    study 31 reports totals only. ~10 lines to add the drawn component index as a column when wanted.
    (e) Design limits, not defects: a tempered component never adapts (D-C3-2), tempers nothing when `L < 2`
    (counted), and takes the DEFAULT step 0.1 when no adaptive Hamiltonian stage precedes it (a warm-up random walk
    carries no `step_size`) — the recommended layout is an adaptive Hamiltonian stage/chunk before the mixture.
    (f) **Study 31 (`31_c3_efficiency_study_2026-10-12.md`): a tempered component at the CARRIED adapted step mostly proposes
    outside the ±8 prior box** (B2: out-of-box ≈ 0.33 of all iterations at every tempered setting; M3-20: 0.2–0.3), so within
    the specified grid the component crosses 4–17× more than plain H but 1.3–13× LESS than the prior draw `PCN(beta=1)`,
    and 46/48 tempered B2 runs are poor. With the tempered step pinned at ½ the adapted step and β = 0.001 (6 follow-up
    runs, M3-10/M3-20), all pass, crossings are 3.5–3.9× the prior draw's and 170–420× plain's, ESS/eval 2.9–3.3× the
    prior draw's, at ~2× plain's wall time (115–146 leapfrog steps per tempered trajectory). **Decision needed**: a
    relative-step option for pinned components (`step_size="carried/2"`-like, or `step_factor=0.5`) so the C6 placeholder
    (p_t 0.3, β 0.001, f 0.35, T_t = 3 T, step ½ carried) can be expressed; today only an absolute step can be pinned.
    (g) **The `Hamiltonian` docstring's "climb a barrier of order log(1/β) nats" understates the runs** (β = 0.03 did not
    cross Δ = 10 reliably, β = 0.001 with the half step did); the relation between β, f, T and the crossable barrier is not
    settled (3-D only; note 30's "scales with dimension" claim untested). Docstring wording to soften.
    (h) **`ess_min_per_eval` rewards non-mixing on multimodal problems** (plain H on M3-20: the study's highest ESS/eval,
    1.21, with 20/24 chains never crossing and 3/3 poor). Study 31 adds a "mode ESS" from the per-chain mode fractions;
    the S5 verdict (C6) should use a between-chain statistic, not the min-over-parameters ESS alone.
22. **Flattened-likelihood Hamiltonian + `subchain_stats` component column (2026-10-13; note 32; CHANGELOG 2026-10-13).
    Flagged for review:**
    (a) **Every `Hamiltonian` spec's repr/manifest `stages` entry now shows `likelihood_weight=1.0`** (additive, as the C1/C3
    fields); `proposal_resolution` only when τ < 1.
    (b) **`component` column only for Mixture DAMH stages, not Block** (keeps the C2 pinned-hash test and matches D-32-3's
    wording); exact-step rows carry −1 (the exact random walk proposed, not a component). To extend to Block stages: drop
    `is_mixture` in `AlgorithmBase._component_column` and re-record two hashes of the C2 fingerprint test.
    (c) **Relative-step option (item 21(f)) declined for now by the author (2026-10-13)**; study 33 pins absolute half steps.
    (d) Design limit, not a defect: a flattened component never adapts (same rule as C3); τ = 0 allowed (prior dynamics).
23. **Study 33 (`33_flattened_vs_tempered_study_2026-10-13.md`, 252 runs, raw in `toy_examples/tmp_flattened_study_2026-10-13/`):**
    (a) **Result**: the flattened-likelihood component with τ = 0.05 (or 0), T_t = T, carried step, p = 0.3 mixed on all six
    problems (18/18 runs; 90–100 % of the crossings made by it; cheapest per crossing in evaluations, gradients and
    seconds; needs no halved step); the tempered-momentum reference fails on B2 (out-of-box 0.33) and falls 20× from d = 3
    to d = 30; the prior draw collapses with d as predicted. Note 32's prediction that momentum tempering would not fall
    with d is NOT confirmed. **Caveat (manager's)**: on the symmetric M-family the τ → 0 component with T ∋ π is the
    antipodal prior rotation u → −u, which maps mode onto mode exactly; the result is not a generic one until an
    asymmetric likelihood-made barrier in d ≥ 10 is tested. B2 (asymmetric, d = 2) supports it: 3/3 mixed, 3× the prior
    draw's crossings.
    (b) **Recommendation pending that test**: C6 placeholder = flattened component `likelihood_weight=0.05`, T_t = T,
    `step_size=None`, p = 0.3, instead of the tempered one; the C3 code stays (valid, documented) but would not be the
    Auto default. Decision for the author.
    (c) **Half-step definition**: "½ carried step" = half of `step_end_stage1` (the carried value), not of the measured
    stage's end step; study 31's numbers were already that. Recorded in `half_steps.json`.
    (d) **Wall times of the M3-10/M10-10 blocks inflated** by other load on the host (load average up to 27); ESS/s and
    s/crossing there are pessimistic. Network-training overflow warning in 50/252 logs, pre-existing, not investigated.
    (e) **"ok" posterior verdict vs "mixed" disagree in 40 runs, all "ok but not mixed"**: the min-ESS-based posterior check
    passes stuck runs (item 21(h) confirmed); the mixing verdict must come from the mode R-hat / mode ESS in C6.
    (f) **Study 34 (2026-10-14, `34_asymmetric_barrier_quick_study_2026-10-14.md`) ran the test of (a)**: on the asymmetric
    likelihood-made barrier (`bimodal_asym.py`, d = 10/30) the flattened τ = 0.05 component mixes 5/5 with crossings 9.6 → 9.1,
    the tempered reference 10.3 → 3.9 (far-mode mass 0.175/0.111 vs 0.141 at d = 30, 2–3× wall time, 3–4 % out-of-box
    even at the halved step). The note-33 result is NOT a symmetry artefact. **Decision for the author**: remove the
    tempered-momentum option (fields `tempered_fraction`/`tempered_beta`, the two integrator branches, the `tempered_skipped`
    notes column/print, `describe()` line, 22 tests, docs/CHANGELOG entries; ~1 h; untempered streams unchanged so the
    pinned-hash tests stay valid) or keep it as a documented, non-default option. Untested for both mechanisms: a
    likelihood informing many directions with a barrier between modes; d > 30.
24. **Defensive-mixture exact step (2026-10-21; `35_defensive_mixture_exact_step_2026-10-21.md`; nothing implemented, author
    does not plan it soon).** Replace `PCN(beta=1)` by an exact independence sampler with proposal `g = (1-a)p + a h`:
    same containment guarantee as the prior step (bound `e^{B+}/((1-a)Z)`, no condition on `h`), but the exact
    evaluations become useful (mode jumps, minorisation constant up to ~`a` where `h` fits). Differs from the three-kernel
    mixture `Mixture([DAMH, PCN(beta=1), Independence(h)])` (separate acceptances; there `h` contributes nothing to
    containment and needs no normalisation; `g` needs `h` normalised relative to `p` and keeps accepting where `h ~ 0`).
    Needs an `Independence(density)` proposal spec and a `DefensiveMixture` density (~150-250 lines + tests).
25. **Paper §6.5 mechanisms implemented (2026-10-23; `37_paper_mechanisms_implementation_2026-10-23.md`; CHANGELOG
    "Additions"; uncommitted; flagged for the author's review).** `Stage(exact_step_proposal="prior")`,
    `Stage(installation=RandomisedInstallation(n_lambda, a_lambda) | AveragedInstallation(j0, a_zeta, weight_box))`,
    deferred sub-chain adaptation (`Proposal.set_deferred_adaptation` / `apply_pending_adaptation`, applied at
    installs under the randomised rule), `NeuralNetworkUpdater(input_clip=b)`, seed stream `seed0 + 6`,
    `installations/` CSV and two `notes` columns (only when a rule is set). All off by default; CSVs byte-identical
    at defaults; `run_manifest.json` gains keys. Decisions the manager took, to revisit: (a) the install coin is drawn
    at the top of every outer iteration i >= 1 BEFORE the S2 kernel choice (exact-step iterations included), so the
    kernel of every step is the mixture; (b) `AveragedInstallation` follows Def 6.7 literally (stage-start network =
    theta-bar_0, j-th RECEIVED version gets zeta_j; `AveragedInstallation(1, 1.0)` therefore differs from the legacy
    `polyak_averaging=True`, which keeps the start network in its mean; the two are refused together, the legacy flag
    is unchanged); (c) `AveragedInstallation` + Hamiltonian proposal allowed with a `describe()` note (paper covers
    density sub-chains only); (d) `Auto` still uses the S2 random walk + legacy Polyak -- switching its production
    chunks to the paper's step (prior step + randomised rule) is the author's call; (e) `exact_step_proposal="prior"`
    + `exact_step_scale` raises also on an MH stage (treated as a user error, not reset). Not verified: a real
    NN-collector run where versions arrive faster than the coin (the MPI test installed 101/101 received versions);
    efficiency of any of it (paper §8). Section 6.5 of the paper rewritten to the interface (PLAN.md 2026-10-23).
26. **Paper Section 8 rework (2026-11-10/11; note `40_section8_redesign_2026-11-10.md`; nothing in the library changed).
    Flagged for review:** (a) *Step size in non-adaptive Hamiltonian stages.* The mass matrix is re-estimated at the start
    of every stage (`process_SAMPLER.py:142–147`, `proposal_builder.py:107–126, 220`), but a non-adaptive stage uses the
    carried step size unscaled (`proposal_builder.py:212–214`); only an adaptive stage rescales it by
    (det M_new / det M_old)^{1/(2d)} (`proposal_builder.py:238–257`). On P1 the frozen samplers therefore run with a step
    of about 0.08 instead of 0.25 (about 20 instead of 6–8 leapfrog steps per trajectory, sub-chain acceptance 0.99,
    production wall time per exact evaluation 26–27 ms against 11.5–13.5 ms). Costs surrogate evaluations only.
    **Decision for the author:** rescale the carried step also for non-adaptive stages (changes the behaviour of every
    frozen Hamiltonian stage after a mass change; needs the evidence rule) or keep and document. (b) *Network of a frozen
    stage after a randomised-installation stage:* the stage start installs the newest version received
    (`algorithms.py:713–728`, `communication.py:329–332`), which may never have been installed in the previous stage
    (`algorithms.py:944–960`); intended? It makes the tail ESS blind to the installation lag (paper §8.1 now says so).
    (c) *Step log under deferred adaptation:* `adaptive_stats` has one row per 10 dual-averaging updates, so with rare
    installations ((3, 1): 2 rows per chain, (1, 1): 0.5) the live step size cannot be reconstructed, and a chain with
    fewer than 10 updates writes no file. A row per installation would fix it (output-format change). (d) *Errors in the
    old report* `pdf_reports/paper_experiments_2026-10-23/report.pdf` (not corrected; superseded by paper §8): the text
    of tab:B8y / note 39 §19 omits the F1 d = 30 small-w crossings of tab:B8a; tab:B2-K10 quotes the lazy-chain value
    0.76 (τ at w = 0.2) where τ at w = 0 gives 0.74. The `proposal_builder.py` lines under (a) were re-read by the manager on 2026-11-11; the
    other line numbers are as reported by the verifying agent.
27. **Production-readiness check for a d = 80, 1 s model (2026-11-13; nothing in the library changed).** Four delegated
    checks: MPI/solver robustness audit (with four confirmation runs), d = 80 scaling audit, sweep of the open items,
    and an empirical run. *Verified automatically:* `pytest tests/unit tests/validation -q` 901 passed, 1 skipped
    (reason not looked up); `pytest tests/mpi -q -m mpi` 62 passed (`pytest.ini` deselects MPI tests by default); Auto
    robust/fast on an 80-parameter linear-Gaussian toy with 20 observations, 4 chains, 39 748 exact evaluations: both
    finish, sample sd / exact sd median 0.74 (robust, not converged) and 0.97 (fast), `write_report` works (106.5 s);
    1 s sleep solver, 8 chains, 328 evaluations: in-sampler solver 41.5 s (ideal 41 s), solver pool 82.0 s (cause not
    found). Scripts and runs were in the session scratch folder (not kept in the repository).
    **[bug]** (a) Snapshots are received with `irecv` without a buffer (`communication.py:558, 605`), so mpi4py's 32 KiB
    default applies: at 80 parameters a snapshot with about 3 997 or more float64 observations aborts the job ("Message
    truncated"; measured by the audit agent, code lines re-read by the manager). (b) Non-finite observations returned
    with tag >= 0 are rejected but still sent to the collector (`algorithms.py:563–566`, only `tag < 0` is filtered); the
    network updater skips non-finite rows, the polynomial updater raised "Input y contains NaN" and the job aborted.
    (c) `SamplingRun.load` + `continue_sampling` resumes from a killed run without a warning (`finished_at` is never
    checked); the partial stage stays in the lineage next to the continued one, both starting from the same state; a
    kill during stage 0 gives `FileNotFoundError`. (d) `check_tag_upper_bound` sits under the `_auto` branch
    (`core.py:550–559`), so plain runs skip it. (e) `RBFUpdater` default `max_neighbors=50` fails for d >= 50 (scipy
    needs at least d + 1 points for degree 1); polynomial surrogate raises its degree to 3 above 91 881 snapshots at
    d = 80 (design matrix about 67 GB, computed not run). (f) Shape of the observations is checked only on the first
    evaluation of a stage; a later length-1 result broadcasts silently in `Normal.logpdf`. (g) Local mode with
    `(None, tag < 0)` hits an `AssertionError` (`algorithms.py:356`); pool mode substitutes zeros.
    **[decide]** (h) No per-evaluation timeout and no stall guard (C4 postponed): a hung solver or a stage with nearly
    all proposals pre-rejected never ends unless `time_limit`/`max_samples` is set; make `time_limit` mandatory in
    practice or implement C4. (i) The trained surrogate is never checkpointed by a plain run and `raw_data` stores
    physical-space parameters while `surrogate_initial_training_data` expects internal ones, with no helper; a killed
    job loses the network. (j) Report diagnostics: "overall" ESS is the mean over parameters, R-hat is not split, the
    acceptance grade (10–50 %) mislabels Hamiltonian DAMH; at d = 80 a minimum-ESS verdict is needed. (k) Sampler ranks
    busy-wait while waiting for the pool (78–99 % CPU measured in pool mode).
    **[read]** (l) `library_notes/README.md:23–25, 81` still list findings 2.7 and 2.10 as open; the audit reports both
    fixed in code (`communication.py:351–353`, `core.py:1256–1262`; not re-read by the manager). (m) `docs/running.md:388`
    contradicts `:282–284` on which updaters can save state (not re-read by the manager). (n) Untested: any d = 80
    posterior informed in all directions, OpenMPI/SLURM, a spawned child killed by a signal, the cause of the 2× pool
    overhead, collector load with 10^5 snapshots and the error model on.
    (o) *Suggested production layout, smoke-run by the manager 2026-11-16* on the same 80-parameter linear toy (8 chains +
    collector, in-sampler solver, network (128, 128), `min_snapshots_initial=800`, continuous retraining): MH adaptive
    random walk 1000 (burn-in) -> DAMH-SMU 3000 (burn-in; Hamiltonian `dimension_robust`, `mass="covariance"`, T = 3,
    jitter 0.5, target 0.9, sub-chain 5, audit 0.05) -> DAMH-SMU 5000 with `RandomisedInstallation(10, 1)` + prior
    step 0.05 -> frozen DAMH 5000 with a fixed-scale exact random-walk step 0.05 (`exact_step_scale=1.0`). Finished in
    391 s (28 ms per exact evaluation in total); stages 2 and 3 against the closed form: sample sd / exact sd
    0.992–1.011, |mean error| / sd at most 0.017; prior step accepted 0 of about 2 000; exact random-walk step accepted
    22–29 %; 28–34 of 115–124 received versions installed per chain; out-of-box proposals 5–14 per chain in stage 1
    only. Linear forward map, so the surrogate is nearly exact: this checks the mechanics, not the efficiency on a
    nonlinear model. **[decide]** target 0.9 (note 29, grid edge), schedule (10, 1) (note 40, not adopted by the author)
    and the prior step in production are the manager's choices.

28. **Retrained surrogates reach the chains late (report `41_evaluator_transfer_delay_report_2026-11-17.md`; assessed
    2026-11-17 at 7072522; nothing in the library changed).** Session-only scripts and logs:
    `/tmp/claude-0/-workspaces-surrDAMH/2c89c1d4-38b3-4a87-bcb2-da41a61d3c15/scratchpad/transfer_toy/` (delegated, Opus;
    the manager re-ran the unchanged baseline) and `.../scratchpad/collector_pass/time_pass.py` (manager).
    *Confirmed.* The mechanism is in the code as described: one `irecv` per chain polled by one `get_status()` per outer
    iteration (`communication.py:290–296`, `algorithms.py:915, 952`), one pickled `isend` per chain
    (`communication.py:453–459`). The toy reproduces in this container (MPICH 4.3.1 ch4:ofi, mpi4py 4.1.1, 32 cores):
    775 785 B needs 50 polls with 1 receiver and 50–232 polls with 12 (manager's rerun: round 1 50–191, round 2
    139–232); 118 000 B with 12 receivers 10–14 polls; the count of polls, not the wall time, is what matters (poll
    period 0.5 s gives the same counts).
    **[bug]** (a) *The collector's pass is slow because of the error model.* `attach_error_model`
    (`process_COLLECTOR.py:369`) evaluates every retrained network on ALL stored snapshots on the CPU: measured here
    1.7–2.0 s per call for the report's network (137 → 256³ → 100) and 69 490 snapshots on one thread, 0.18–0.20 s at
    10 000 (linear in the snapshot count; forward pass 0.8 s of it). This is the report's unexplained 1.7 s per pass.
    It runs for every trained version (334 in the report) although only 42 were sent, and the model is used only by
    stages with `surrogate_error_model=True` and by two columns of `surrogate_quality.csv`. (b) *Both ends limit the
    transfer.* With a sender loop of 1.8 s (12 MPI calls per pass in the toy) the 12 messages are delivered one after
    the other, 9.6–88.5 s (191–1766 polls at 0.05 s); sleeping and computing in the sender give the same numbers. A fix
    on the chain side alone therefore does not work when the collector is slow.
    *Measured fix variants (12 receivers, 775 785 B; polls after the send, min/median/max):*
    | variant | sender period 0.02 s | sender period 1.8 s |
    |---|---|---|
    | as now | 49 / 144.5 / 218 | 191 / 982.5 / 1766 |
    | chain: `iprobe`, then blocking `recv` | 2 / 2 / 20, blocked ≤ 0.98 s | chain blocked in `recv` 9–81 s |
    | chain: repeat `get_status()` for 2 ms (20 ms) | 1 / 10.5 / 20 (1 / 8 / 15) | 35 / 883 / 1730 (27 / 656 / 1234) |
    | raw buffer instead of pickle | 49 / 159.5 / 190 | 210 / 1013.5 / 1763 |
    | collector: blocking `send` (+ probing chain) | 2 / 2 / 3, collector stalls one chain poll per send | 2 / 2 / 2, same stall |
    | file under `/dev/shm` + one small message | 1 / 1 / 3, read ≤ 1 ms | 1 / 1 / 1, read ≤ 1.1 ms |
    **[decide]** (c) Manager's proposal, in this order: (1) build the error model only for a version that is actually
    sent and only when some stage uses it (or on a subsample / every k-th version for the monitoring columns) — changes
    the number of optimizer steps per wall time, hence the surrogate accuracy, and two CSV columns; (2) hand the
    evaluator over through a file (one file per version under the run's output directory or a configurable directory
    such as `/dev/shm`, atomic rename) and send only the version number by MPI — the MPI message on
    `TAG_EVALUATOR_OBJECT` changes in both roles, the output directory is already assumed shared by all ranks, and the
    file doubles as the surrogate checkpoint missing in item 27(i); keep the present path as an option. Not preferred:
    the blocking receive (unbounded freeze of a chain when the collector is slow, e.g. polynomial/RBF training) and the
    blocking send (stalls training; extrapolated to about 2 s per chain with a 2 s forward model, not measured).
    A smaller message gives little: 192 612 float32 weights are 770 448 of the 775 785 bytes.
    *Not checked:* a network or parallel file system (latency, visibility of a renamed file on another node), a
    multi-node run, OpenMPI, the real collector (its number of MPI calls per pass was estimated from the code, not
    counted), the effect of the delay on the efficiency of a real run. The chain law is unaffected by the delay (a
    version is still installed only between sub-chains).
    *Added 2026-11-18 (manager, same toy directory, `v6_handshake.py`, logs `logs/v6_c*.log`):* (d) **two-phase
    hand-over, MPI only** — the collector announces a new version with a one-number message, the chain sees it at its
    poll, answers "ready" and blocks in `recv`, the collector serves it at its next pass with a blocking `send`.
    12 receivers, 775 785 B, 36 receipts per case: announcement seen 1 poll after it was sent (max 5 in one case); the
    chain blocked 0.012 / 0.042 / 0.080 s (min / median / max) at sender period 0.02 s, 0.175 / 0.213 / 0.418 s at
    0.2 s, 1.767 / 1.801 / 3.602 s at 1.8 s, i.e. one sender pass, occasionally two; the blocking send took
    1.4–5.2 ms median, 27 ms at most, under 0.07 s for all 12 chains. Needs no file system, so it is the candidate for
    a cluster; the chain's wait is bounded only by the collector's pass, so (c)(1) comes first and long trainings
    (polynomial, RBF) must serve waiting chains in between. (e) **Message size:** the pickled evaluator of the report's
    architecture is 775 823 B, zlib 713 341 B, lzma 709 828 B (8 % less); float16 weights halve it, with a largest
    prediction change of 9.7e-4 at a mean |prediction| of 0.50 on a network trained for 500 steps on synthetic data
    (one case); the weight change after 500 steps compresses no better (709 794 B).
    (f) **By network size** (137 parameters, 100 observations; toy with 12 receivers, poll 0.05 s, sender 0.02 s, 24
    receipts each, logs `logs/size_*`; error model by `.../scratchpad/collector_pass/time_arch.py`, one CPU thread):
    | hidden layers | pickled B | polls as now (min / median / max) | two-phase: polls, chain wait at a 0.2 s pass | error model at 69 490 (10 000) snapshots | held-out 256 points only |
    |---|---|---|---|---|---|
    | (64, 64) | 84 283 | 7 / 7 / 8 | 1, 0.15–0.36 s | 0.74–0.93 s (0.03–0.06 s) | 0.6 ms |
    | (128, 128) | 194 628 | 14 / 15 / 23 | 1, 0.15–0.36 s | 0.73–0.91 s (0.06 s) | 0.8 ms |
    | (256, 256) | 513 631 | 34 / 77 / 100 | 1, 0.15–0.36 s | 0.95–1.10 s (0.06–0.09 s) | 1.0–1.4 ms |
    | (256, 256, 256) | 777 660 | 50 / 152.5 / 219 | 1, 0.16–0.37 s | 1.03–1.29 s, earlier run 1.7–2.0 s (0.07–0.08 s) | 1.3–1.4 ms |
    | (512, 512, 512) | 2 596 286 | 161 / 1060.5 / 1253 | 1, 0.16–0.38 s | 1.68–1.93 s (0.14–0.15 s) | 3.5 ms |
    One receiver: 7 polls at 80 000 B, 161 at 2 600 000 B (about size / 16 384 + 2). The file variant was measured at
    775 785 B only. **[decide]** with the two-phase hand-over a chain that takes every version waits one collector pass
    per outer iteration (1.8 s on a 2.2 s iteration today), so either (c)(1) first and a limit on how often a chain
    asks, or the body is requested only when the installation rule decides to install. *Ergodicity:* the error model
    enters only the surrogate likelihood (`algorithms.py:318–324, 847–870`); the exact stage and the target are
    untouched; under adaptation it is one more component of the surrogate index, changed only at installations. With
    `surrogate_error_model=False` the chain never reads it (`_surrogate_likelihood_for` returns the exact likelihood
    object), so not computing it changes only the columns `error_bias_norm`, `error_cov_trace` of
    `surrogate_quality.csv` (NaN), the local runner's `error_model_history`, the pickled size (about 1.7 kB) and the
    collector's timing. Not re-read: whether the paper's containment argument covers a bias and covariance estimate
    without the prior step.
    (g) *Plan written 2026-11-18:* `42_evaluator_handover_and_error_model_plan_2026-11-18.md` (author: both hand-over
    variants behind a switch, file variant first; error on the held-out set when no stage uses the model). Toy check
    for it (`v5b_token.py`, logs `logs/v5b_*`): a pickled token through today's `irecv(buf=...)` is available at the
    first poll after the send (4 runs of 36 receipts; at most 2 polls, in one run), file read 0.3–1.6 ms from
    `/dev/shm` and from disk.
    **[decide]** D1–D7 in Section 9 of the plan.
    (h) *Implemented 2026-11-18 (uncommitted), at the author's request "everything needed for
    `surrogate_error_model=False` and `evaluator_transfer=file`":* plan steps A1 and B; record and evidence in
    Sections 10–11 of the plan. Stage of the reported size (12 chains, network 256³, 69 490 snapshots, 240 s, one
    run each, `.../scratchpad/realsize/`): versions received per chain 8 (7–10) in `"mpi"` mode against 144
    (110–165) in `"file"` mode, i.e. every 200 against every 12 outer iterations; versions published by the collector
    222–223 without against 132–149 with the all-snapshots error model. **[read]** the plan's token-at-`terminate`
    step was wrong (it could release a file a chain had not read); fixed by `CommEvaluator_collector.final_message_owed()`.
    **[decide]** choices made without the author: default `"mpi"`, directory under `output_dir`, nothing kept at the
    end of the run, an unreadable file raises after 60 s; A2, A3, `"mpi_pull"` not implemented. **[bug]** minor: a run
    ended by `MPI_Abort` in file mode leaves an empty `surrogate_versions/run_*` directory.
    (i) *Backup of the newest surrogate, implemented later on 2026-11-18 at the author's request (D3):* file mode
    keeps `sampling_output/surrogate_evaluator.pkl` up to date during the run and at its end
    (`load_evaluator_backup(output_dir)`); plan Section 10.6. A run killed with SIGKILL after 75 s left a loadable
    backup of version 192. **[decide]** manager's choices: name and place, file mode only (an `"mpi"` run still saves
    nothing of the surrogate, item 27(i)), file mode 0600. **[read]** during this work another session was running
    `toy_examples/tmp_paper_section8_2026-11-10/scripts/run_case.py` from the same working tree: runs started after
    step A1 use the changed collector (no all-snapshots error model without an error-model stage, hence more
    retrainings per unit of time than the earlier runs of that campaign).

29. **Paper Section 8 after the independent review (2026-11-16/18; note `40_section8_redesign_2026-11-10.md`, Section 8;
    nothing in the library changed by this work).** 42 runs R1/R2 on the diffusion problem, tables in
    `toy_examples/tmp_paper_section8_2026-11-10/analysis/review_2026-11-16/efficiency/eff_tables.md`.
    (a) **[read]** *Prior proposals in the training set.* With the exact prior step at w = 0.05 the tail second-stage
    acceptance is lower by 0.041–0.050 in all six pairs whose network is trained in the production stage, and unchanged
    (+0.002 ± 0.003) when the network is frozen; the tail efficiency falls by 18–26 % against 9 ± 6 % (lazy-chain
    prediction 7 %). Hypothesis, not tested: the always rejected prior draws (outputs normalised by the noise sd, so
    their residuals are large) take accuracy from the posterior region. **[decide]** an option to leave the
    exact-step evaluations out of the training set, or to down-weight them, and the 12-run test of it (validity of the
    sampler does not depend on the training set).
    (b) **[read]** *Step size.* The carried step used unscaled by non-adaptive stages (item 26) is a third of the step
    tuned to acceptance 0.8 and is not less efficient per exact evaluation (ratios 0.99 and 1.13 with the prior step,
    1.05 and 1.36 without; three times as many leapfrog steps; confounded with 1.4–1.9 times as many network versions).
    **[decide]** whether the target 0.8 is the right default inside a delayed-acceptance sub-chain, where the cost is
    counted in exact evaluations; a designed test would vary the target (0.8, 0.9, 0.95) with the step rescaled to the
    stage's mass matrix.
    (c) **[read]** *Collector throughput.* Same jobs and seeds with the collector of item 28(h) against the committed
    one (15 runs): 14 400 against 4 700 versions per production stage, second-stage acceptance +0.011 ± 0.002 in the
    tail, tail efficiency +0.025 ± 0.019, production-stage error −0.55 ± 0.32 ·10⁻³
    (`.../efficiency/t3_collector_pairs_stdout.txt`).
    (d) **[read]** *Process.* The 24 runs of this batch that were started after the collector change of item 28(h)
    were set aside (`runs/_changed_collector_2026-11-18/`) and re-run from `git archive 7072522 surrDAMH` placed first
    on `PYTHONPATH`. A campaign that imports the working tree is exposed to every edit of another session.

29. **Adaptive random walk: shrinkage towards the supplied covariance, and `adapt_shape` (2026-11-19, implemented at
    the author's request, uncommitted).** Origin: instructions from another session (start from a fit, d = 137): the
    first shape install replaced a supplied covariance by a multiple of the identity. The author chose the two
    smallest of the proposed changes; delegated (Opus), diff read by the manager.
    *Done.* (a) `PosteriorStatistics.shrunk_covariance(target=None, target_cholesky=None)`: with a target `C0` it
    returns `(1 − δ) C + δ s C0 + 1e-6 s C0`, `s = tr(C0⁻¹C)/d`, same δ rule; without one the old code path,
    untouched (Hamiltonian mass and exact-step scale still call it so). `GaussRandomWalk_adaptive` keeps the
    covariance it is constructed with as target unless it is exactly `c·I`; `build_proposal` passes the stage
    spec's `scale` at construction, a carried-over or prior-derived start goes only through `set_covariance` and is
    never a target. (b) `RandomWalk(adapt_shape=True)`; `False` = only the scale adapts, none of the three install
    sites changes the shape; `adaptation_stats` columns `trace_C_over_d`, `shrinkage_delta` are then NaN.
    *Evidence (agent):* 10 deterministic local configurations byte-identical before/after (default and scalar-scale
    adaptive MH, `c·I`, two stages, continuation, DAMH sub-chain, construction-time install, Hamiltonian
    `mass="covariance"`, Mixture + Block); scripts in the session scratchpad `.../scratchpad/impl_rw/`. Gaussian
    target with condition number 9.9e4, walk started with the exact covariance, one seed; shape error = condition
    number of `L⁻¹ base_cov L⁻ᵀ` (1 = exact), acceptance over the preceding window:
    | d | iteration | before: shape / acceptance | after, `adapt_shape=True` | after, `adapt_shape=False` |
    |---|---|---|---|---|
    | 50 | 150 | 9.36e4 / 0.000 | 12.7 / 0.196 | 1.0 / 0.137 |
    | 50 | 1000 | 8.75e4 / 0.070 | 58.3 / 0.211 | 1.0 / 0.230 |
    | 50 | 10000 | 4.53e4 / 0.264 | 55.8 / 0.239 | 1.0 / 0.233 |
    | 137 | 150 | 9.90e4 / 0.000 | 1.0 / 0.216 | 1.0 / 0.216 |
    | 137 | 1000 | 9.80e4 / 0.019 | 75.0 / 0.243 | 1.0 / 0.229 |
    | 137 | 10000 | 8.62e4 / 0.272 | 312 / 0.237 | 1.0 / 0.239 |
    Tests: new `tests/unit/test_shrinkage_target.py` (28); MPI `-k "posterior or continuation or paper"` 22 passed
    (agent); full default suite: 981 passed, 1 skipped, 68 deselected (manager).
    **[read]** behaviour change, deliberate: an ADAPTIVE random walk given a non-isotropic `scale` now behaves
    differently from the first install on. `tests/unit/test_auto.py:276` and `docs/stages.md` pin the spec's repr,
    which gained `adapt_shape=True`; the manifest's proposal entry gains the key.
    **[decide]** (c) with `adapt_shape=True` the learned estimate still degrades a perfect start (312 at d = 137
    after 10 000 iterations): δ counts iterations, not effective samples — the postponed step "count accepted moves
    when a target is given". (d) The target is not carried to later stages (about 15 lines, but a carry-over file
    format change). (e) A non-isotropic prior's default start is not a target (making it one would change default
    runs). (f) Exact-equality isotropy test: an "almost `c·I`" matrix is a target (differs from the old path by
    rounding only). Not done from the original five points: `warmup = max(100, 2d)`, mid-stage sharing of
    statistics, gain restart at a shape change, `warmup`/`period` in the spec.
    *Not tested:* multi-rank pooling with a target beyond the unit test, DAMH with a non-isotropic `scale` end to
    end, more than one seed, the real model.

30. **Production-like test on a synthetic model (2026-11-20, manager, at the author's request; nothing changed in the
    library).** Script and outputs (session-only):
    `/tmp/claude-0/-workspaces-surrDAMH/2c89c1d4-38b3-4a87-bcb2-da41a61d3c15/scratchpad/prodlike/` (`run_prodlike.py`,
    `log_file.txt`, `log_mpi.txt`, `run_file/`, `run_mpi/`); `mpiexec -n 13 python -m mpi4py run_prodlike.py <name>
    <file|mpi> 2.2 300 600`. Shaped like the run of note 41: 137 parameters, 100 observations (`tanh(A u)`, 2.2 s
    sleep), 12 chains + collector, solver inside the sampler, network 256³ with the reported training settings on
    the GPU, 69 490 initial snapshots, chains started from the Gauss–Newton approximation around the fit. Stage 0:
    MH 300 s, adaptive random walk with that covariance and `adapt_shape=False` (burn-in). Stage 1: DAMH 600 s,
    Hamiltonian as reported (step 0.01, `dimension_robust`, mass 1, T = 1.5708, jitter 0.5, sub-chain 1),
    continuous retraining, `RandomisedInstallation(10, 1)`, prior exact step 0.05. One run per mode, same seeds.
    | | `"file"` | `"mpi"` |
    |---|---|---|
    | exact evaluations per chain, stage 0 / stage 1 | 136 / 268 | 136 / 268 |
    | versions received per chain in stage 1 (min / median / max) | 267 / 267 / 268 | 1 / 1 / 2 |
    | outer iterations between receipts (median, max) | 1, 2 | 160, 165 |
    | installations per chain (median) | 45 | 1 |
    | DAMH acceptance per chain (min / median / max) | 0.766 / 0.797 / 0.840 | 0.131 / 0.412 / 0.612 |
    | versions published by the collector in 900 s | 15 827 | 15 770 |
    | test RMSE of the last version | 0.0029 | 0.0032 |
    | backup `surrogate_evaluator.pkl` | written | not written (by design) |
    Both: 0 failures, 0 non-finite or out-of-box proposals, prior step accepted 0 of 161, pre-rejected at most 1 per
    chain, MH acceptance 0.118–0.213 after 136 iterations (scale still adapting), total throughput 5.4 exact
    evaluations per second, transfer directory removed. The `"mpi"` run reproduces note 41 (one version per chain in
    10 minutes). Not a statement about the real model: synthetic forward map, one run per mode, no posterior check.
    *Added the same day: `adapt_shape=True` against `False` in the MH stage* (`run_prodlike_shape.py`, `analyse_shape.py`,
    `run_shape1/`, `run_shape0/`; solver sleep 0.1 s so that 420 s give 4 170 iterations per chain; both runs side by
    side, one each): both finished without errors. Acceptance per third of the stage (median over chains)
    0.234 / 0.227 / 0.238 with shape adaptation, 0.231 / 0.232 / 0.233 without; mean squared jump per iteration in
    Laplace-whitened coordinates, per dimension, 1.06e-2 / 0.97e-2 / 0.98e-2 with, 1.01e-2 / 1.04e-2 / 1.03e-2
    without (about 6 % smaller with shape adaptation in the last two thirds); final shrinkage weight δ = 0.066.
    The whitening uses the Gauss–Newton matrix, not the true posterior covariance, which is unknown here.

31. **Generalized pCN `PCN(reference_cov=Sigma)` (2026-11-24, Rudolf & Sprungk 2018; approved design, implemented by a
    delegated agent, uncommitted; CHANGELOG "Additions" 2026-11-24).** `x' = m + A (x − m) + B ξ`,
    `A = (I − β² Σ)^(1/2)`, `B = β Σ^(1/2)` (symmetric roots via `eigh`), acceptance unchanged. Code:
    `surrDAMH/proposals.py` (spec field, validation, repr, `Block` refusal), `surrDAMH/modules/proposals.py`
    (`generalized_pcn_reference`, `reference_cov_fingerprint`, `is_unit_covariance`, `PCN`/`PCN_adaptive`),
    `surrDAMH/modules/proposal_builder.py` (unit-covariance check, carry-over rule, `Block` refusal),
    `surrDAMH/stages.py` (describe notes). Tests: `tests/unit/test_generalized_pcn.py`, MPI B14.
    **[decide]** (a) The adaptive target 0.234 was measured for PLAIN pCN (`16` §5 item 6, prototype P6); it is
    unverified for the generalized variant. With a good Σ and few reduced directions the target is not attainable at
    all: on the 2-D test problems (approximate Laplace Σ) β ran to 0.9997–1.0000 and the acceptance stayed at
    ~0.5; only on the d = 30 problem built for it (all 30 directions reduced, posterior mean shifted) did β settle
    (0.430, frozen-stage acceptance 0.223). An adaptive generalized pCN may thus routinely end at β ≈ 1 (a
    "Σ-preconditioned" kernel close to `x' = m + (I − Σ)^(1/2) s + Σ^(1/2) ξ`), which is valid but whose efficiency
    was not studied. (b) The proposal is centred at the prior mean, not at the MAP (Rudolf & Sprungk's form); a
    MAP-centred variant would need a different acceptance ratio. (c) Placeholders: eigenvalue clipping tolerance
    1e-8 (`GENERALIZED_PCN_EIGENVALUE_CLIP`), the `c_i < 1` tolerance 1e-12 (`GENERALIZED_PCN_UNIT_TOLERANCE`) and
    the relative symmetry tolerance 1e-8 (`GENERALIZED_PCN_SYMMETRY_RTOL`, chosen so that a Laplace covariance from
    `inv(H)` with condition number up to ~1e8 passes). (d) Agent decisions: carry-over under `"beta_generalized"` +
    `"beta_generalized_reference"` = first 52 bits of SHA-256 over shape + float64 bytes of the spec's Σ, stored as a
    float (the carry-over printers call `np.asarray(value, dtype=float)`, so a string would crash them); "same Σ"
    means bit-identical input arrays — a Laplace matrix recomputed with rounding differences does not carry.
    A mismatch prints a note and starts from 0.5. The `Mixture` V1 rule counts adaptive components by spec type, so
    an adaptive plain pCN next to an adaptive generalized pCN is still refused although their keys no longer
    collide (left as is). The spec stores a float64 copy of `reference_cov`; its repr shows only the shape and is
    unchanged for `reference_cov=None`; no custom `__eq__` (no spec comparison exists; `RandomWalk.scale` has the
    same limitation). The HTML report shows the new keys through its generic scalar branch (not specially
    formatted; the fingerprint appears as a large float). A non-zero INTERNAL prior mean is reachable only with an
    unstandardized `Normal` prior passed to `build_proposal` directly (every `Problem` prior is N(0, I) inside); it
    is tested with a hand-written MH loop only.
    *Evidence (agent, one seed each, printed by `pytest -s`):* `Σ = I` bit-identical to plain pCN (runtime classes
    and a whole adaptive MH stage's sample file); algebra `A Aᵀ + B Bᵀ = I`, `A² = I − β²Σ`, `B² = β²Σ` to 1e-13
    for β ∈ {0.05, 0.3, 0.7, 0.99, 1}. Posterior, max |dev|/SE (tolerance 4): MH 2-D (approximate Σ) mean 0.18,
    cov 0.56; DAMH K = 5 with a 15 %-wrong surrogate mean 1.45, cov 2.66; hand-written MH with internal prior mean
    `m ≠ 0` mean 0.68, cov 1.80; MPI B14 (2 chains) mean 1.61, cov 1.16. Adaptive d = 30: final β 0.430, frozen
    acceptance 0.223 (asserted |acc − 0.234| < 0.04). *Not tested:* efficiency against plain pCN or an adaptive
    random walk, more than one seed, a real Laplace covariance, continuation runs (only the `.npz` round trip of
    the fingerprint and the merged dict are tested).

    *Addendum (2026-11-24, output).* (a) `Sigma` is now kept with the run: `sampling_output/reference_cov_<13 hex>.npy`
    (float64, hex = the fingerprint; equal matrices of several stages share one file), written once by the process
    that writes the manifest (`Problem.run_sampling` on rank 0, or `run_local`) via
    `manifest.write_reference_covs`; the stage's `reference_cov` manifest entry gains `"file"` and `"fingerprint"`.
    Additive output-format change; runs without `reference_cov` are unchanged. A continued run has its own output
    directory and so writes its own copy. (b) The HTML report showed the two carry-over keys as bare numbers
    (`beta_generalized_reference = 1.92589e+15`); it now shows "beta (generalized pCN)" and "reference_cov
    fingerprint" with the hex string. Stored `.npz` keys/values untouched. Not changed: console prints of the
    carry-over still show the raw float. Open: the manifest-derived stage table of the report prints the
    `reference_cov` matrix as a numpy string (pre-existing); a `Mixture` of an adaptive random walk and a generalized pCN would show (unchecked)
    only the random-walk part in the report's carry-over block (the `"scale"` branch comes first).

    *Addendum (2026-11-24, efficiency study, note 45 `45_generalized_pcn_efficiency_2026-11-24.md`).* 757 MH runs
    from an exported library copy (no code change; raw in `out_gpcn_efficiency_2026-11-24/`, scripts and figures in
    `tmp_gpcn_efficiency_2026-11-24/`). (a) **Target rate:** keep 0.234. Across 10 cases it reached 1.04 (median) of
    the best fixed-β ESS (worst 0.84); 0.15 was equivalent (0.99, worst 0.90); 0.35 gave 0.94 (worst 0.42), 0.5 gave
    0.69, and 0.10 gave 0.92 (worst 0.76). The ESS-optimal acceptance of the fixed-β grids was 0.18–0.36. When β runs
    to 1 (r ≤ 5 informed directions, target unreachable), β = 1 was also the best fixed β, and a reference covariance
    scaled up × 2 / × 4 to allow a larger effective step gained nothing (extension E1). (b) **Centring at the prior
    mean:** with posterior means 6–8 (up to 169) posterior sds from the prior mean, gpCN was unbiased (rms z of means
    and variances ≈ 1.0 over 449 runs) and gained about d / r over `RandomWalk(scale=Σ, adapt_shape=False)` (42×,
    11×, 2.9× and 1.1× for r = 5, 20, 60, 137 of d = 137; 6.3× on a tanh map with a Laplace Σ). A MAP-centred
    variant was not tested; it could only help for r ≈ d (note 45 §7). (c) With a wrong Σ, a too-narrow error is
    harmless for gpCN; too wide, rotated or truncated Σ hurt both proposals; gpCN was never measurably worse than the
    Laplace random walk with the same Σ. (d) Found on the way (performance, not fixed): a frozen `RandomWalk` with a
    covariance matrix draws through `RandomState.multivariate_normal`, an SVD per proposal (707 µs at d = 137 against
    4.4 µs for the adaptive class; `tmp_gpcn_efficiency_2026-11-24/perf_frozen_rw.py`). Not verified: short
    production warm-ups, DAMH sub-chains.

    *Addendum (2026-11-24, point (d) fixed).* The per-proposal SVD is gone: the frozen `GaussRandomWalk` with a
    matrix, `PCN` with a matrix prior covariance and the `Hamiltonian` momentum draw with a full mass now use
    `_MultivariateNormalDraw` (`modules/proposals.py`), which caches numpy's SVD factor and repeats numpy's
    arithmetic, so the random stream is bit for bit unchanged (unit test at d = 2, 7, 137; 1870 µs → 9 µs per
    proposal at d = 137). To review: the bit identity relies on numpy's legacy `RandomState.multivariate_normal`
    algorithm (frozen by numpy's compatibility policy; checked with numpy 2.2.6); the non-PSD warning now appears
    once per matrix instead of at every draw.

32. **Cheaper leapfrog step on the neural-network surrogate (2026-11-27, author's specification
    `surrdamh_leapfrog_prompt_2026-11-27.md`, implemented by a delegated agent, uncommitted; note 46
    `46_leapfrog_step_cost_2026-11-27.md`, CHANGELOG "Behaviour changes" 2026-11-27).** (1) `Normal(cov=)`
    factorised once (Cholesky, `cho_solve(check_finite=False)`), (2) `Evaluator.vjp_from_output(datapoint,
    vector_function)` with a base-class default equal to the former `__call__` + `vjp`/`jacobian` code and a
    one-pass override in `PyTorchNNEvaluator`, (3) `PyTorchNNEvaluator.jacobian`/`vjp` in the model's own
    precision (float32) without per-call `model.double()`/`model.float()`. Runs are NOT bit-identical to
    `d2cb8eb`. Single-thread, loaded machine: gradient path 299 -> 117 µs, `logpdf` 31 -> 5.9 µs.
    **[decide]** (a) The choices made without the specification: method name/signature (`vjp_from_output`,
    returns the gradient only); the Cholesky factor kept in a `__slots__` slot with `__getstate__`/
    `__setstate__` (pickle and cross-rank fingerprint unchanged, factor recomputed on unpickling) instead of a
    plain attribute; symmetry tolerance `COVARIANCE_SYMMETRY_RTOL = 1e-10` relative to `max|C|`; a non-positive
    definite covariance raises `numpy.linalg.LinAlgError`, the other malformed cases `ValueError`; precision =
    dtype of the model's first parameter; input and vector still rounded to float32 before the pass.
    (b) New refusals: a non-symmetric or indefinite `Normal(cov=)` now fails at construction (before: any
    invertible matrix was accepted). (c) Network gradients/Jacobians are float32 arrays now (relative
    difference to the former float64 gradient 2e-7 to 7e-7 on the networks measured); whether that is accurate
    enough for long trajectories of the production network is the open "Accuracy study" of note 46. The
    float64-copy alternative was not implemented. (d) Re-based pins: the four `hmc/.../alg0001_DAMH-SMU` md5s
    in `test_polyak.py` and `test_error_model.py` (changes 2 and 3; accept/reject sequence of that run
    unchanged, samples within 6.6e-7), and the exact assertion of
    `test_polyak.py::test_hamiltonian_damh_uses_the_averaged_network_gradients` (vector now from the recorded
    pass; old `__call__`-vector comparison kept with `rtol=1e-5`). (e) The specification's test-list remark
    "`test_proposals.py` (divergence stops calling the gradient)" names the existing test
    `test_leapfrog_stops_integrating_once_the_trajectory_is_not_finite` (reading corrected 2026-11-28; first
    recorded as not attributable); it passed unchanged after every change, as all of `test_proposals.py` did.
    *Tests:* unit 1020 + 1 skipped before and after change 1; 5 failures after change 2 (the four pins + the
    exact assertion), 4 after change 3 (the pins again), resolved as in (d); new
    `tests/unit/test_leapfrog_step_cost.py` (27); MPI 69 passed after every change. *Not done:* the measurement
    inside a 12-chain run; the optional steps of the specification.

    *Addendum (2026-11-27, accuracy study, note 46 §7).* Independent before/after study against an exported copy
    of `d2cb8eb` (scripts and results in `tmp_leapfrog_cost_2026-11-27/accuracy/`, runs in
    `out_leapfrog_accuracy_2026-11-27/`). Surrogate values (`__call__`) bit-identical; Cholesky vs LU `logpdf`
    equally accurate against a 50-digit reference (both unreliable from condition number ~1e10 at |log L| ~ 5e5);
    float32 differentiation adds a relative gradient error of ~5e-7 (max 4e-5 for smooth activations); paired
    runs make identical accept/reject decisions. **Pre-existing finding to review (not caused by these changes,
    not fixed):** the vector `grad_logpdf(y)` is formed from the float32 surrogate output, whose rounding error
    relative to the noise sd grows as the noise shrinks; near the posterior mode the surrogate gradient then
    loses its digits in BOTH the old and the new path (median relative error 3.5e-3 at noise sd = 1e-2 of the
    output scale, 1.7e-2 at 1e-3, 0.86 at 1e-4). The same float32 rounding is in the stored surrogate
    log-likelihood values. A float64 copy of the model for the backward pass would not remove it; forming the
    residual in float64 would (changes the values path, i.e. the chain's law at rounding level: author decision).

33. **Release-readiness check (2026-11-28, HEAD `703fac1`; assessment only, nothing changed in the library).**
    *Checked:* full test run on the committed tree (`./run_tests.sh all`: 1047 passed, 1 skipped; MPI 69 passed);
    wheel built from `git archive HEAD` contains all 58 tracked `surrDAMH/` files; every name and keyword in the
    Python blocks of `docs/` resolves against the package; 16 tracked examples exit 0 in a clean export
    (`sampling_TSX.py` not run: mesh files not tracked).
    **(a) New defect, reproduced:** pool-mode examples fail when the working directory is not on the spawned
    child's `sys.path`: `ModuleNotFoundError: No module named 'solver_examples'` in `process_CHILD.py` (the
    `SolverSpec` subclass is pickled by reference to a module that lives next to the driver script; the child is
    started as `python process_CHILD.py`, so its `sys.path[0]` is the package directory). Reproduced with
    `minimal_example.py`, `mpiexec -n 2`, exit code 9, in a copy of the example with `PYTHONPATH` without an empty
    entry. In the development container `PYTHONPATH` ends with `:` (an empty entry = current directory), which
    hides the failure. A user following README on a clean machine would hit it in the first example.
    **(b) Release mechanics:** `setup.py` version `0.2.0` equals the existing tag `v0.2.0` (2024-05-28); an older
    tag `v1.0` (2022) exists; no `surrDAMH.__version__`; no LICENSE file (setup.py says GPL 3.0); CHANGELOG has
    only "Unreleased"; README describes the pre-refactor workflow (no `Problem`, `Stage`, `run_sampling`);
    `PCN(reference_cov=)` is in no document; `toy_examples/out_tsx/*.py` and `toy_examples/sampling_TSX.py`
    (obsolete) are tracked; `template_experiment.py:15` points users to the non-public `run_local`.
    **(c) Sorting of the open items of this file for the release** (must / recommended / unimportant) was given
    to the author in the session of 2026-11-28; the items themselves are 13, 15, 16, 19, 23, 25, 27–32 and
    note 40 §7.1 (step adaptation in a DAMH stage that counts towards the posterior).
    *Addendum (2026-11-28/29, six two-sided discussions on the disputed points; two agents with opposite
    positions per point, two rounds each; reading and small scratch experiments only, nothing implemented).*
    **(d) Child import path.** Agreed: send the child a plain `SolverSpec` (four base fields) instead of the
    user's subclass; drop the package directory from the child's `sys.path[0]` (second hidden defect found: a
    user module named `solvers`/`core`/`stages` resolves to the library file in the child); apply
    `paths_to_append` (made absolute) in the child after the existing bcast; clear `ModuleNotFoundError`
    message; docs; test. No MPI message changes. Later: solver-module directory on the child's path; parent
    `sys.path` only as an opt-in after a cluster test.
    **(e) Item 27(a)/(b).** Threshold of 27(a) measured by both sides (d = 80: 3 990 observations pass, 3 997
    fail, "Message truncated"); fix = `irecv(buf=...)` as in the evaluator receive (~6 lines) plus one MPI test
    with ~5 000 observations, fallback = pre-flight check. 27(b) does not always fail loudly: polynomial
    raises, RBF/kd-tree silently predict NaN near the failed point, the network skips the rows; fix =
    non-finite filter in the collector before monitoring and `add_data` (~8 lines). **New defect (observed once:
    RBF, NaN under tag 0, 4 processes; mechanism confirmed by the other side from the code):** when the first
    evaluator is withheld as non-finite, `no_snapshots_used` is already set, the deadlock breaker is off, the
    samplers block in `get_evaluator()` and `time_limit` is never checked: silent hang, reachable without NaN.
    Fix proposed: raise in the collector (~5 lines).
    **(f) Adaptation in counted DAMH stages.** From notes 39/40 (no new runs): the bias is established only for
    the Hamiltonian step tuned by dual averaging (BA10 0.1288 +- 0.0021 vs 0.1409; P1 sd -2 %; 4.6 and 8.9 SE;
    not shrinking at 4x length); frozen step unbiased; adaptive pCN unbiased; adaptive random walk never
    measured. Agreed for the tag: `describe()` warning on every counted adaptive stage with a freeze recipe;
    fix `docs/stages.md:206-207` (says `Hamiltonian(step_size=None)` freezes; it adapts); no change to
    random walk / pCN defaults; drawing with the averaged step only after the control experiment. Not agreed:
    whether a counted Hamiltonian stage should freeze by default when a carried step exists (author decision).
    **(g) Auto.** Agreed: keep the two `Problem` methods, raise an `ExperimentalWarning` at every call; both
    modes: chunk 1 `burn_in=True`, chunks 2-4 with the carried step pinned; iteration cap per chunk; correct
    the false "both modes are exact" statements (`docs/running.md:50-51`, `core.py:742-743`,
    `auto_mode_example.py:14`); keep Auto out of README. Unverified: frozen random walk on the bias problems;
    the S2 exact-step walk still adapts.
    **(h) md5 pins.** 7 files / 13 cases hold stored hashes (2 further files compare two runs in one process and
    are environment-independent). No pin was ever observed to differ between machines. Agreed: `pinned` marker
    outside the default gate, `run_tests.sh` targets fixed (they pass `-m` explicitly), reference environment
    and re-pin procedure documented; after the tag a tolerance helper (reporting the maximum deviation) for the
    torch/sklearn files only.
    **(i) Version.** Both sides ended at `v0.3.0` now (0.y.z fits alpha + no-compat + open API decisions;
    `v1.0` of 2022 never had a `setup.py`), breaks as `0.4.0`, ..., first stable release `v2.0.0` skipping 1.x
    (`1.0` == `1.0.0` under PEP 440) — unless the author states that Version2 means major version 2
    (then `2.0.0a1`). Licence: only `setup.py` mentions it ("GPL 3.0" vs classifier "GPLv3 or later"); no
    LICENSE file in any branch; contributors by git history: dom0015, Pavel Exner, Michal Beres.
    **(j) Hang analysis (2026-12-09, Opus agent; private library copies, nothing applied; work directory
    `<session scratchpad>/hang_analysis/`: `fix_a_plus_d_combined.diff`, `scripts/repro_hang.py`, `logs/`).**
    Confirmed: reproducer (3 samplers + collector, RBF, solver NaN under tag 0 on each chain's 3rd call) hung
    5 of 5 (exit 124 at the 120 s limit); also with +inf, with kd-tree, and with NaN in
    `surrogate_initial_training_data`. Mechanism as in (e): first evaluator withheld
    (`process_COLLECTOR.py:380-387`) -> breaker at `:353` off -> samplers wait in `communication.py:334`
    (reached from `Algorithm.__init__`, before any `time_limit` check). Not via NaN for the torch network
    (rows skipped) or the polynomial surrogate (sklearn `ValueError`, loud abort). Without NaN: reproduced once,
    contrived (finite outputs ~1e306 overflowing the polynomial fit). **New, second failure mode (livelock):**
    the finiteness probe covers the newest snapshot batch only, kd-tree NaN predictions are local, samplers
    install the first evaluator unchecked -> a published evaluator that is NaN at the chain state pre-rejects
    every proposal (observed: 1 243 194 pre-rejections, 0 exact evaluations, until the 90 s limit); ended only
    by `time_limit`/`max_samples`. Tried fix: (a) breaker condition `evaluator_instance is None`, retrain if
    snapshots arrived since the refused training, else `RuntimeError` after a 5 s grace (+36/-8 lines) and
    (d) collector drops non-finite snapshot rows before monitoring and `add_data` (+15 lines); collector only,
    no MPI message change; with (a)+(d) all NaN/inf reproducers finish, the no-NaN case ends in ~9 s with the
    error; deterministic regression run (RBF; MH + DAMH-SMU + frozen DAMH, preloaded snapshots) 45 of 45 files
    SHA-identical with and without the fix. Manager review: diff read, comparison summary and logs
    spot-checked, runs not repeated. Unverified: `min_snapshots_to_update > 0` path (code reading); identity
    for kd-tree/polynomial/network; the grace period under large in-flight snapshots; whether (d) changes the
    saved snapshot file (rows with NaN no longer stored — output content, to be flagged). Open: probe on all
    snapshots since the last training (closes the livelock for non-NaN causes).
    **(k) Author's inputs 2026-12-09:** pins on a second machine / cluster test not required; Auto modes to be
    redesigned and renamed before the tag (proposals given: names by proposal, separate adaptation switch);
    `Version2` to receive only necessary files with some comments stripped (generated release commit proposed,
    marker convention for removable comments; awaiting the author's examples). Licence facts: repository public,
    GitHub reports no licence; surviving lines of P. Exner 95 (`setup.py`, `Gaussian_process.py`,
    `requirements.txt`), of M. Beres 0; "GPL 3.0" was written into `setup.py` by P. Exner (`ae639db`).
    **(l) Short test: frozen random walk in Auto robust (2026-12-09, Opus agent; private library copy with a
    19-line test patch of `auto.py`, nothing applied; `<session scratchpad>/frozen_rw_test/`, tables in
    `analysis/all_summary.md`, `analysis/chunk_stats.csv`; 64 MPI runs + 4 pilots, 0 failures, ~65 min).**
    A = `run_sampling_auto(mode="robust")` as it is; B = chunk 1 `burn_in=True`, chunks 2-4
    `RandomWalk(adaptive=False)` at the carried scale/shape. P1: budget 120 000, 20 paired replicates; BA10:
    60 000, 12 replicates; 3 chains. Results (mean ± SE): P1 sd ratio of g_1 − 1: A as counted (chunks 1-4)
    −3.9 ± 0.8 % (−5.2 SE), A chunks 2-4 −1.3 ± 0.7 %, B −0.9 ± 0.7 %; 16-direction average: −2.64 ± 0.22 %,
    −0.57 ± 0.15 %, −0.41 ± 0.18 %; paired A(2-4) − B: g_1 −0.4 ± 1.1 %, average −0.16 ± 0.21 %. BA10 orthogonal
    variance − 1: −0.9 ± 0.2 % (A counted), −0.2 ± 0.2 % (A 2-4), 0.0 ± 0.3 % (B). **Reading:** the bias of Auto
    robust as reported comes from chunk 1 (g_1 sd −14.7 % in A, −15.6 % in B; second-stage acceptance 0.13 on
    P1, i.e. a poor first surrogate), not from continued random-walk tuning; no difference between adaptive and
    frozen walk on equal sample sets at this precision (a −2 % effect in g_1 is NOT excluded; in the average it
    is). B is under-tuned on P1: carried covariance trace 2.3-2.8 vs 0.97 reached by A, first-stage acceptance
    0.065-0.077 instead of 0.234; ESS of g_1 per run equal (1214 ± 66 vs 1146 ± 44). A deficit of 0.4-0.6 % in
    the 16-direction average remains in both variants on chunks 2-4 (cause not established). **Could not check:**
    BA10 far-mode mass — the random walk does not cross between the modes (0.33 crossings per run in chunks 2-4
    of A, none in 10 of 12 runs), so Auto robust does not mix on this problem (far-mode mass 0.05 ± 0.03 against
    0.1409: result poor, a mixing failure, not an adaptation bias). Side effects seen: `burn_in=True` on chunk 1
    discounts the pooled posterior statistics to 100 states; the S2 exact-step walk still adapts in B; the plan
    summary and `auto["proposal"]` would still print `adaptive=True`. P1 reference error not included in the SEs.
    Consequence for the Auto redesign: discard chunk 1 (or lengthen the warm-up); freezing the random walk in
    chunks 2-4 has no measured benefit and tunes worse; the name "robust" is not supported on BA10.

34. **Long standing of chains in a frozen DAMH stage with long moves (2026-12-05; author's observation in the
    production run; answered from the code only, nothing run, nothing changed in the library).**
    The outer test is `log alpha = delta(y) - delta(x)`, `delta = log L - log L~` (`algorithms.py`, `run()` of
    `Algorithm_DAMH`): a chain stands where `delta` at its state exceeds `delta` at the proposals by many nats,
    i.e. where the proposals land in a region the surrogate overestimates relative to the current state. Long
    Hamiltonian trajectories and long sub-chains decorrelate `delta(x)` and `delta(y)` and are attracted to
    spurious maxima of the surrogate (note 22 §1.3). Freezing removes the only self-correction (rejected exact
    evaluations retrain the surrogate, note 22 §1.2).
    **[verify]** the mechanism on the production output: `delta` at the long-standing states and at the proposals
    rejected from them (`raw_data`: `obs_*`, `obs_approx_*`; `subchain_stats`: `correction_log_ratio`). Could not
    check here (the run is not in this repository).
    **[decide]** which mitigation to test: (a) `exact_step_probability` with the random walk in the frozen stage
    (escape independent of the surrogate; the prior variant practically never accepts; the walk adapts unless
    `exact_step_scale` is set); (b) `surrogate_error_model=True` (global only; collector cost of note 43);
    (c) a pinned short-move component in a `Mixture`, shorter `integration_time` / `subchain_length`;
    (d) no frozen stage (`RandomisedInstallation` + exact step keeps the stage valid) or a short updating stage
    between frozen ones; (e) `input_clip` for extrapolation outside the training box.
    **[decide]** missing in the library: a diagnostic of holding times against `delta` in the report, a local
    error model (note 22 P4), the defensive-mixture step (note 35), the stall guard (C4, postponed).
    **[verify]** read from the code, not tested: a frozen stage that follows another DAMH stage keeps the
    evaluator the chain received last (`_initialize_current_approximation`; `_install_newest_evaluator` runs only
    when the stage fetched the chain's first evaluator), so the collector's later corrections do not reach a
    sequence of frozen stages.

35. **Mode crossing in the production problem (d = 137, two modes, poor mixing in one variable, frozen surrogate,
    Hamiltonian with a pinned step; 2026-12-05; advice only, nothing changed in the library).**
    (a) **Flattened component and informed directions (manager's idealised simulation, not a library run).** The
    flattened map conserves the energy with `tau * Phi`, so the full-energy test pays `(1 - tau) * dPhi`, and every
    direction the likelihood informs converts kinetic energy into misfit at the rate `1/tau`. Gaussian posterior,
    `k` informed directions with posterior sd log-spaced in [0.03, 0.3] (prior sd 1), dimension-robust splitting,
    mass 1, T = pi/2, jitter 0.5, step 0.01, 4 000 trajectories per cell; mean acceptance of the component:
    tau 0.5: 0.86 / 0.63 / 0.47 / 0.29 / 0.14 for k = 1 / 5 / 10 / 20 / 40; tau 0.2: 0.68 / 0.28 / 0.12 / 0.019 /
    < 0.001; tau 0.1: 0.59 / 0.13 / 0.027 / 0.0016 / ~0; tau 0.05: 0.48 / 0.058 / 0.0066 / 0.0001 / ~0. With equal
    sd in all directions the decay is much slower (phases coincide): an artefact, not used. This is the regime
    notes 33/34 list as untested. **[verify]** on a library run with a likelihood informing many directions before
    the C6 placeholder `likelihood_weight=0.05` is adopted as a default.
    (b) **Directional prior draw from the generalized pCN (checked at proposal level only).**
    `PCN(beta=1.0, reference_cov=eps*I + (1-eps)*v v^T)`, `eps = 1e-6`, redraws the coordinate along the unit vector
    `v` from the prior and leaves the rest (runtime class, d = 137, 4 000 proposals: mean 0.007, sd 0.990 along `v`,
    largest change elsewhere 4.7e-3). Allowed as a `Mixture` component. **[verify]** in a stage (Mixture with a
    Hamiltonian, DAMH, frozen surrogate) and on `bimodal_asym.py` against the flattened component.
    (c) **[decide]** missing: a single-group (subset) move as a `Mixture` component (`Block` must cover all
    parameters and cannot be nested); a flattened surrogate likelihood for a pCN/random-walk sub-chain (valid
    delayed acceptance with `L~^tau`; the `(1 - tau) * dPhi` price would then fall on the exact test).
    (d) Mass matrix: not advised for this problem (`mass="covariance"` is the plain regularised inverse of the
    pooled covariance; note 26 §10 robust estimator not implemented; a pinned step does not transfer to a new mass).

36. **Pre-release fixes implemented (2026-12-14, on `working_Kuba`, uncommitted; full suite green: 1053 passed,
    1 skipped; MPI 80 passed; pinned 13 passed).** Scope from item 33 plus the author's request for a user-set
    leapfrog cap and an NN + Hamiltonian example. **[read]** behaviour changes to confirm:
    (a) child import path: the pool sends a plain `SolverSpec` and a conf copy with `initial_samples_distribution=None`
    (extension beyond item 33(d): that field broke 3 MPI transport tests without an empty `PYTHONPATH` entry);
    `paths_to_append` now applied in children; package dir dropped from the child's `sys.path[0]`.
    (b) collector: non-finite snapshot rows are not used for training/monitoring (saved snapshot files unchanged;
    thresholds `min_snapshots_initial`/`min_snapshots_to_update` now count finite rows only; `surrogate_quality.csv`
    totals exclude dropped rows); "no snapshot ever collected" error now raised after a 5 s grace period
    (race: the waiting message can overtake large snapshots) with new text; refused-first-surrogate retrain or
    `RuntimeError`; snapshot `irecv(buf=16 (d+m) + 64 KiB)`. Unverified: `run_local` path has no row filter;
    solvers pool in the reproducers; cluster.
    (c) `Hamiltonian(max_num_steps=1000 | None | int)`: default unchanged (900 proposals bit-identical to 703fac1),
    manifest key only when not 1000; `RuntimeWarning` once when the cap shortens a trajectory.
    (d) `describe()` warning on every counted adaptive stage; docs/stages.md freeze recipe corrected; Auto "exact"
    claims corrected (docs/running.md, core.py, auto_mode_example.py). Auto redesign itself still open.
    (e) `pinned` marker (13 cases) outside the default selection; `./run_tests.sh pinned`; tests/README.md.
    (f) `toy_examples/hamiltonian_neural_network_example.py`: MH warm-up -> DAMH Hamiltonian adaptive (burn-in)
    -> DAMH Hamiltonian `adaptive=False` (counted), 11-12 s, + MPI smoke test. 2-D problem shows the API only.

37. **Release v2.0.0 decisions (2026-12-15, author).** Tag `v2.0.0` (remote already has `v1.0` from 2022, so
    `v0.3.0` would look older); licence GPL-3.0-or-later (`LICENSE` added, `setup.py` updated); author Simona
    Bérešová only; README cites arXiv:2606.14743 (submitted to Optimization Methods and Software); name
    "SurrDAMH" in headings/prose, `surrDAMH` in code; repository not renamed; Zenodo DOI later (author).
    (a) Ergodicity, option A: in the release branch keep the code (`installation.py`, `exact_step_proposal="prior"`,
    `polyak_averaging`, `weight_box`, `input_clip`, `prior_bound`) but remove every convergence/ergodicity promise
    and every reference to the unpublished paper and `library_notes/` from docs and docstrings
    (e.g. `stages.py` "uniformly ergodic (paper thm:prior-step)", "diminishing-adaptation condition",
    `core.py`/docs/concepts.md "the ergodicity arguments rest on", docs/stages.md "Installation rules");
    describe these options as experimental, without guarantees. `working_Kuba` keeps the current text.
    (b) DAMH stages with surrogate updates stay counted (default `surrogate_model_updates=True` kept in the
    examples); no change.
    (c) TODO release: simplify `.devcontainer/` — `devcontainer.json`: name, Python/Jupyter/Pylance extensions
    only (drop git-graph, indent-rainbow, IntelliCode, Excel/PDF viewers, R/RStudio and Codespaces comments),
    keep the one-line `// "runArgs": ["--gpus", "all"]` GPU switch (2026-12-17); Dockerfile: pin the dolfinx
    tag instead of `stable`, one `pip install` line, drop h5py; optionally a second `gpu/devcontainer.json`.
    Must be built and tested by the author (no Docker runtime in the agent container).

38. **Run without MPI + GPU docs (2026-12-17, on `working_Kuba`, uncommitted).** (a) `surrDAMH/modules/mpi_import.py`:
    the one guarded `from mpi4py import MPI` (catches ImportError/RuntimeError/OSError; `MPI = None`,
    `require_mpi(what)`); used by configuration, core, evaluator_transfer, communication, process_SAMPLER/SOLVER/
    COLLECTOR (process_CHILD keeps its direct import). Without MPI: `size_world = 1`, `run_sampling`,
    `run_sampling_auto`, `continue_sampling` raise a clear RuntimeError, `write_report` stays single-process,
    `PICKLE_PROTOCOL` = `pickle.HIGHEST_PROTOCOL`. With MPI: same MPI object, PICKLE_PROTOCOL 5, outputs
    byte-identical vs 9f6cd29 (local run, minimal_example, MH stage of typical_example, deterministic collector
    driver in "mpi" and "file" modes). `toy_examples/one_process_only.py` now uses `run_sampling_local`
    (MH 300 burn-in + DAMH with an in-process polynomial surrogate, ~3 s, `python3 one_process_only.py`);
    `solver_examples.py` imports mpi4py only inside `Solver_linela2exp_MPI`. Tests `tests/unit/test_no_mpi.py`
    (mpi4py missing, and a real missing MPI library via `MPI4PY_LIBMPI=/nonexistent/...`). Suite: 1059 passed,
    1 skipped; MPI 80; pinned 13. Docs: README quick-try section, running.md/configuration.md references.
    (b) **Flag (pre-existing, not caused by this change):** DAMH-SMU with a collector is not reproducible
    run to run, even with `max_evaluations` (5 identical runs of 9f6cd29 typical_example variant -> 4 sample
    hashes; asynchronous collector timing). Byte-identity claims for collector runs need a deterministic driver.
    (c) GPU: `NeuralNetworkUpdater(device="cuda")` verified on the RTX 5090 (model on cuda:0; NN+HMC example
    13.9 s with report; also works with `triton` blocked); docstring of `device`, a comment in the NN example,
    a README sentence. Torch CPU wheel (2.11.0+cpu) has no triton/nvidia deps; CUDA torch stack here 4.5 GB.
    (d) Proposed, not done (release `.devcontainer` cleanup, item 37(c)): one Dockerfile with
    `ARG TORCH_INDEX` (CPU default) and pinned `torch==`, plus `.devcontainer/gpu/devcontainer.json`
    (`--gpus all`, PyPI CUDA torch); README installation draft with variants Docker / without Docker /
    quick try. Optional torch (`[nn]` extra) postponed to the next version.

39. **Torch imported only when a network is used (2026-12-17, `working_Kuba`, uncommitted).** `setup.py` unchanged
    (torch still required for the default install); `requirements-minimal.txt` + `pip install --no-deps -e .`
    give a torch-free, mpi4py-free install for `toy_examples/one_process_only.py` (verified end to end in a fresh
    venv). `surrogates/__init__.py`: `NeuralNetworkUpdater` via module `__getattr__`; `reuse.py`: `import_torch`
    helper, lazy NN module on a registry miss; polynomial checkpoint save/load give a clear error without torch
    (format unchanged); `auto.py` default updater via `surrDAMH.surrogates`. `torch_threads.py`: the
    `OMP_NUM_THREADS`/`MKL_NUM_THREADS` setdefault branch removed (it would now fire in every run without a
    network and affect other thread pools/solver subprocesses); the value is recorded and applied by the existing
    hooks when torch is imported. With torch: all byte comparisons identical vs the pre-change tree (local NN,
    mpiexec NN collector frozen, deterministic collector driver mpi/file, minimal_example, polynomial demo);
    `torch.get_num_threads()` in training/evaluation identical for torch_threads default/explicit/None, local and
    mpiexec -n 3 (MPICH only). Tests: 3 new subprocess tests in `tests/unit/test_imports.py` (replace the skipped
    one); suite 1062 passed, MPI 80, pinned 13.
    **Flags:** (a) manifest `environment.torch_num_threads` is `null` (was 1) in a run that never imports torch
    (metadata only, documented in docs/running.md). (b) Untested edge: a user's own torch surrogate whose module is
    first imported while unpickling on a sampler keeps torch's default thread count. (c) `from surrDAMH.surrogates
    import *` without torch raises the clear ImportError (`__all__` unchanged). (d) Agent rule breach: a first
    reference-copy attempt (`tar`) read part of `toy_examples/out_*`/`tmp_*` before being stopped; nothing listed
    or modified, partial copy deleted.

40. **`NeuralNetworkUpdater(device=...)` values (2026-12-17, author decision; uncommitted).** Default stays `"cpu"`
    (not `"auto"`: results would depend on the machine; toy 32x32 network not faster on the GPU, 13.9 s vs 11-12 s,
    single runs). New `resolve_device`: `"auto"` -> GPU if available else CPU; `"gpu"` = `"cuda"`; `"cuda:N"`;
    `"gpu"/"cuda"` without a GPU -> RuntimeError; anything else -> ValueError at construction. The checkpoint
    hparams record the requested value (so `"auto"` re-resolves on the loading machine). The three NN examples
    (`hamiltonian_neural_network_example.py`, `neural_network_surrogate.py`, `sampling_diffusion_grf.py`) use
    `device="auto"` -> on a GPU machine their outputs change (NN trained on the GPU). Tests
    `tests/unit/test_nn_device.py` (17). Default suite 1079 passed after items 38-40.

41. **`.devcontainer` cleanup, README Installation, demo report (2026-12-17, author request; uncommitted).**
    `Dockerfile`: `ARG TORCH=gpu` (default: PyPI torch with CUDA) | `cpu` (download.pytorch.org/whl/cpu), invalid
    value fails the build; one `pip install` (emcee scikit-learn pandas ipykernel nbconvert); h5py dropped;
    nothing pinned (dolfinx `stable`, latest torch; tested versions listed in README). `devcontainer.json`:
    name SurrDAMH, `"hostRequirements": {"gpu": "optional"}`, `postCreateCommand: pip install -e .`, extensions
    Python/Pylance/Jupyter only. New `.devcontainer/cpu/devcontainer.json` (TORCH=cpu, no GPU). **Not built here
    (no Docker runtime): the author must build both configurations, ideally also on a machine without a GPU;
    `hostRequirements.gpu: "optional"` behaviour unverified.** README Installation rewritten (Docker / without
    Docker / quick try without MPI and PyTorch, sizes, tested versions, `device="auto"|"gpu"`).
    `one_process_only.py` writes the HTML report (works without torch and MPI). Tests: `tests/unit/test_install_files.py`
    (setup.py vs requirements-minimal.txt vs Dockerfile vs both devcontainer configs), report asserted in the demo
    smoke tests.

42. **Notebooks + torch_threads tests (2026-12-17, uncommitted).** `toy_examples/notebook_without_mpi.ipynb`
    (run_sampling_local in the kernel, polynomial DAMH, plots, report; works with the minimal install) and
    `toy_examples/notebook_with_mpi.ipynb` (`%%writefile` script, `!mpiexec -n 3 {sys.executable} -m mpi4py ...`,
    load + plots + report); saved without outputs; generated `notebook_mpi_run.{py,log}` git-ignored; test
    `tests/mpi/test_mpi_notebooks.py` (nbconvert, marker mpi). **Finding (not a bug):** the toy posterior of
    `Solver_illustrative_local` with observation 5 is bimodal (grid: mean (0.185, -0.693), sd (1.475, 1.064),
    P(par0 > 0) = 0.63); short chains stay in one mode (MH 60k: 0.90; MPI notebook chains 0.91 / 0.00), so
    example means depend on the starting points; a note was added to both notebooks. The library prints a
    progress line per iteration (algorithms.py `print(..., end="\r")`, no switch). Correction 2026-12-18: on
    screen Jupyter overwrites it (one updating line, 39 lines in total in the local notebook), but the stored
    cell output holds all 1948 progress lines (115 kB; executed notebook 322 kB vs 7 kB), so a notebook saved
    with outputs is large; the MPI notebook shows only a filtered log.
    torch_threads: 3 new subprocess unit tests (late import via `__init__`, unpickle via `__setstate__`, no
    network -> no torch import, thread env untouched, manifest null) and `tests/mpi/test_mpi_torch_threads.py`
    (mpiexec -n 3, default/2 x updater on all ranks / collector only, OMP_NUM_THREADS=4 at launch so the count is
    meaningful; None runs). Mutation check: each mechanism removal fails at least one new test.
(g) 2026-12-18, notebooks: **`import surrDAMH` switches matplotlib to Agg** (`post_processing/__init__.py:31`
    `matplotlib.use("Agg")`, run at `import surrDAMH` because `__init__` imports `post_processing`), also when pyplot
    is already imported with Jupyter's inline backend. Result: in a notebook `plt.show()` shows nothing (only the
    warning "FigureCanvasAgg is non-interactive"); the notebooks' own plot cell never displayed, and the nbconvert
    test did not notice (it checked only for errors). Same for a desktop script that expects `plt.show()` windows.
    Workaround applied in both notebooks: `%matplotlib inline` right after `import surrDAMH`; `write_report()` then
    adds no stray figures to the notebook (checked). Library fix NOT applied (author decision): e.g. select Agg only
    when no backend was chosen and not in a Jupyter kernel, or only inside the report code. Notebooks: the
    progress note in the local notebook replaced (one updating line); new cells with library plots
    (`plot_chains`, `plot_hist_grid`, `plot_autocorr`, `plot_acceptance_rates`, + `plot_surrogate_quality` in the
    MPI notebook). `tests/mpi/test_mpi_notebooks.py` now also asserts the number of displayed images (4 / 5; own plot cells removed, summary + HTML cell moved before the plots) and
    no "non-interactive" warning (fails without the workaround: 0 images). Seen while checking: the prior overlay
    of `plot_hist_grid(prior=...)` is silently skipped for a prior without `list_of_components` (e.g.
    `Normal(...)`, `problem.prior` = `StandardizedNormal`); `plot_acceptance_rates()` labels are clipped without
    `fig.tight_layout()`.
(h) 2026-12-21, author decision "fix": the Agg switch of (g) is fixed in the library
    (`post_processing/__init__.py`: Agg only when `matplotlib.pyplot` is not imported yet and `ipykernel` is
    not loaded); the `%matplotlib inline` workaround is removed from both notebooks again. Also fixed: prior
    curve for a `Normal` prior (`SamplesPlots._prior_marginal`; **visible change:** the HTML report of a run
    with a `Normal` prior now shows the prior curve on the 1-D histograms) and `fig.tight_layout()` in
    `plot_acceptance_rates()`. Tests `tests/unit/test_plots_backend_and_prior.py` (9; each of the three fixes
    reverted fails its tests). Not done by decision: a switch for the progress line.
    Edge left as is: a script that imports pyplot BEFORE surrDAMH on a machine with a display keeps its
    interactive backend during `write_report()` (figures are created and closed, never shown).

43. **Release scope decisions (2026-12-21, author).** (a) **Auto stays in the release as experimental**: code
    and tests kept; on the release branch shorten the Auto sections of `docs/running.md`,
    `docs/configuration.md`, `docs/outputs.md` to a short "experimental, numbers not validated" note, say the
    same in the docstrings of `run_sampling_auto`/`run_sampling_local_auto`, leave out
    `toy_examples/auto_mode_example.py` (replaces "remove Auto" of item 37). (b) Not in the release and not
    versioned: `toy_examples/hmc_illustration_2d.{py,ipynb}`, `hmc_surrogate_error_model_2d.ipynb`,
    `damh_surrogate_from_data_2d.ipynb` (own implementations, no library use), the scratch files
    `template_experiment_intuitive*.py`, `template_experiment_manual_test.py`, `tmp_solver.py`,
    `solver_log_rank*.csv`, and in the root `CLAUDE.md`, `.claude/`, the `.docx` files,
    `surrdamh_leapfrog_prompt_2026-11-27.md`, `Presentation/`, `Prezentace_rok2026/`, `lean_proofs/`,
    `pdf_reports/`. (c) CHANGELOG entries added for 9f6cd29, 682f70f and this batch. (d) Example coverage
    check (main direction = Hamiltonian proposal on the network surrogate), proposed, **nothing done yet**:
    no higher-dimensional Hamiltonian + network example without FEniCSx; `evaluator_transfer="file"`,
    `mass="covariance"`, `integration_time_jitter`, `max_num_steps`, `Block`, `PCN(reference_cov=)`,
    `RandomWalk(adapt_shape=False)`, RBF/kd-tree (only in commented lines) and non-normal priors appear in no
    README example; outdated: `neural_network_surrogate.py` (old style, no `write_report`), `docs/README.md`
    example list (differs from README, names TSX files), internal import paths in
    `sampling_diffusion_grf.py`, `mpirun` in `own_solver.py`, TSX files not runnable (no mesh),
    `sampling_diffusion_grf_simplified.py` unfinished.

44. **Example updates after the coverage check (2026-12-21, author decisions; uncommitted).**
    (a) `toy_examples/neural_network_surrogate.py` rewritten in the current style (same problem as
    `hamiltonian_neural_network_example.py`, no Hamiltonian): adaptive random-walk MH warm-up (burn-in) ->
    DAMH with `RandomWalk(adaptive=False)` (carried covariance) while the network is trained -> DAMH with the
    network fixed (`surrogate_model_updates=False, send_snapshots_to_collector=False`), `write_report`. The
    old version (network (4,), L-BFGS, 50 evaluations per stage, manual post-processing) is gone; no example
    uses the L-BFGS preset any more. Manual check: `mpiexec -n 4 python3 -m mpi4py neural_network_surrogate.py`
    -> rc 0, 16 s, report written; summary: MH 661/3000 accepted, DAMH-SMU 1777 acc / 2723 rej / 21480 pre-rej,
    DAMH 2890 / 1610 / 26756. Test: `tests/mpi/test_mpi_toy_example_hamiltonian_nn.py::test_neural_network_surrogate_example_runs`.
    (b) `docs/README.md` example list = the README list (TSX files, `sampling_diffusion_grf_simplified.py`,
    `with_simple_postprocessing.py`, `toy_example_hamilton.py` no longer listed; the files still exist);
    README gains a line for `template_experiment.py`; `docs/writing_a_surrogate.md` no longer names examples
    for the L-BFGS preset. (c) `sampling_diffusion_grf.py`: public imports (`surrDAMH.SurrogateRestart`,
    `surrDAMH.TestData`, `surrDAMH.surrogates.NeuralNetworkUpdater`); `own_solver.py` header `mpiexec`.
    (d) **Sampling change in the GRF example (author: "use the jitter"):** `integration_time_jitter=0.5` added
    next to `integration_time=2.0`. One run each, time-limited stages, machine load not equal (the jitter run
    shared the machine with a 24 s test run; its pCN stage also made fewer iterations), so only indicative:

    | run | stage | accepted | sub-chain acc. rate | autocorr | CpUS |
    |---|---|---|---|---|---|
    | no jitter (2026-12-17) | DAMH tuned | 205174 | 0.800 | 1.025 | 0.820 |
    | no jitter | DAMH fixed | 235904 | 0.809 | 0.984 | 0.796 |
    | jitter 0.5 | DAMH tuned | 132163 | 0.800 | 0.933 | 0.746 |
    | jitter 0.5 | DAMH fixed | 182113 | 0.808 | 0.902 | 0.728 |

    Outputs in the session scratchpad (`examples_run/ex`, `grf_jitter`), not kept. No warnings (no trajectory
    was capped). (e) `evaluator_transfer="file"` gives nothing in the toy examples: Hamiltonian NN example,
    one run per mode, versions received per chain 244 / 320 (`"mpi"`) vs 200 / 280 (`"file"`), pickled
    evaluator 8.4 kB (counted with a scratch wrapper of `MpiEvaluatorProvider.get_evaluator`); it matters for
    large networks with an in-process solver under MPICH (item 28, note 43). Decision: only a comment in
    `template_experiment.py`. (f) Open: the author's instructions for `template_experiment.py`; no
    higher-dimensional Hamiltonian example without FEniCSx (decided: not now).
    (g) 2026-12-21, `toy_examples/template_experiment.py` rewritten (author: proposals 1-7, linear model and
    solvers pool kept, budget unchanged for now): header points to `run_sampling_local`/`one_process_only.py`;
    prior `Normal(mean=0, sd=1, dim=2)`; warm-up `burn_in=True`; last stage also
    `send_snapshots_to_collector=False`; commented alternatives for the prior, the surrogate (RBF, kd-tree,
    network with `device="auto"`), the proposal (`RandomWalk()`, `adapt_shape=False`, `PCN`, `Mixture`,
    `Block`, `Hamiltonian` with `integration_time` + jitter for the DAMH stages only) and
    `evaluator_transfer="file"`; the stale notes (run_local, "prior not reproducible", library_notes
    reference) removed. Base run: counts identical to the old template (MH 23/137; DAMH-SMU 160/0/356;
    DAMH 160/0/324), 9-10 s with `mpiexec -n 4`. **Every commented alternative was switched on in a scratch
    copy and run** (13 variants, rc 0): prior with `cov`, prior by components, file transfer, RBF, kd-tree,
    network, adaptive walk, `adapt_shape=False`, pCN, Mixture, Block, Hamiltonian + network.
    Findings: (i) `Hamiltonian` as the proposal of the FIRST stage raises "The first stage requires a
    surrogate model" -> the template offers it only for the DAMH stages. (ii) At the budget of 80 the
    network alternative is poor (DAMH-SMU 5 accepted / 155 rejected, DAMH 1 / 159; RuntimeWarning "invalid
    value encountered in divide"); at 500/1000/1000 it works (1708 / 292 and 1974 / 26), run time 20 s; at
    1000/2000/2000 25-30 s. (iii) Hamiltonian alternative: correct but slow (43 s at 80, 81 s at
    500/1000/1000), and early in the step tuning the step drops to about 1e-3, so trajectories of T = 2 hit
    `max_num_steps=1000` (RuntimeWarning "was shortened"); the carried step ends at 0.108. Not investigated
    further. (iv) Every run of the template prints two RuntimeWarnings (pool mode has no live Solver on the
    reporting rank; the polynomial updater has no gradients, `use_surrogate_gradients` disabled); at the
    larger budgets the polynomial fit also prints scipy `LinAlgWarning: Ill-conditioned matrix`.
    Test: `tests/mpi/test_mpi_toy_example_hamiltonian_nn.py::test_template_experiment_runs`.
    (h) Example solvers (`toy_examples/solver_examples/`), all checked by evaluation + a 30-evaluation local MH
    run: all work except `Solver_linela2exp_local_tag` (returns a random failure tag; the run fails when the
    initial sample draws the failure). `Solver_linela2exp_MPI` works through the solvers pool
    (`solver_maxprocs` 1 and 2, `mpiexec -n 2`), not inside a sampler (AssertionError). Used by no example of
    the release list: `Nonlinear`/`SolverSpecExampleNonlinear` (its docstring says 4 parameters, it has 2),
    `Solver_linela2exp_MPI`, `Solver_linela2exp_local_tag`, `SinProdGeneric`/`SolverSpecSinProdGeneric`,
    `Generic`/`SolverSpecGeneric`, `Bimodal3D`, `AsymBimodal` (the last two only by the bimodal examples).
    (i) 2026-12-21, author request: both notebooks moved from `Solver_illustrative_local` (bimodal posterior)
    to `Solver_linela2exp_local` (loaded bar of two segments, parameters = log stiffnesses), prior N(0, I),
    observation -0.07, noise sd 0.01; the bimodality notes are removed. Model: G = -(0.0375 e^{-p0} +
    0.0125 e^{-p1}). Grid posterior (1201 x 1201 on [-6, 6]^2): one mode, mean (-0.122, -0.169), sd
    (0.525, 0.914), correlation about -0.7 (a curved ridge). One run each: MPI notebook (2 chains, 6840
    counted samples) mean (-0.120, -0.182), sd (0.521, 0.915); local notebook (1438 samples) mean
    (-0.143, 0.050), sd (0.563, 1.031) (short chain). `tests/mpi/test_mpi_notebooks.py` passes.
    (j) Naming check, nothing changed: `Hamiltonian(integrator=...)` has `"leapfrog"` (DEFAULT) and
    `"dimension_robust"`; every example and Auto pass `"dimension_robust"` explicitly. The GRF paper draft
    uses the same words ("dimension-robust integrator", splitting integrator of Beskos et al. 2011). A
    rename would touch 12 lines in 4 library files, 41 lines in 12 test files, 7 release examples, 7 doc
    lines, and the value stored in `run_manifest.json`. Open (author): keep the name; make
    `"dimension_robust"` the default (changes the sample stream of runs that rely on the default).
    (k) 2026-12-21, author decisions: template budget 500/1000/1000 (polynomial kept; run 10-11 s with
    `mpiexec -n 4`; counts MH 86/914, DAMH-SMU 2000/0/4712, DAMH 2000/0/4952; the fixed step 0.5 gives only
    8.6 % acceptance in the warm-up, left as is) + a commented `FromScipy` prior (run once: rc 0);
    `typical_example.py` leaves the release (unlisted in README and `docs/README.md`; file kept on this
    branch); unused example solvers are deleted only on the release branch (kept here): `Nonlinear`,
    `SinProdGeneric`, `Generic`, `Solver_linela2exp_MPI`, `Solver_linela2exp_local_tag`, `Bimodal3D`,
    `AsymBimodal` and their specs. Restyle of `minimal_example.py`, `own_solver.py`, `one_process_only.py`,
    `continue_sampling_example.py`, `sampling_diffusion_grf.py`, `grf_diffusion.py` delegated (Sonnet agent;
    result to be reviewed). (l) `post_processing_with_html_report.py` rewritten: `run_sampling_local` (runs
    without MPI as its header says), report with own parameter names and stage choice, posterior mean /
    covariance / effective sample size printed, own figures saved to PDF; banner prints removed. The four
    stages' sample files are byte-identical to the old version (`run_sampling` with one process, prior by
    components). Test `tests/unit/test_no_mpi.py::test_post_processing_example_runs_without_mpi`.
    Pitfall seen: `Samples(no_parameters, output_dir)` built directly has NO selection, so its
    `posterior_view()` contains every stage including burn-in ones (documented); `run.write_report()` and
    `Samples(..., selection=True)` apply `selection.json`. (m) Open: renaming of the examples (proposal
    given, no decision); default integrator (recommendation: keep `"leapfrog"` in 2.0.0: 88 test call
    sites rely on the default, general for non-Gaussian priors; `"dimension_robust"` stays explicit in the
    examples; an `"auto"` choice by prior type could come later).
    (n) 2026-12-21, review of the restyle agent's diff: accepted; two fixes by me (header of
    `minimal_example.py` said "2 samplers", the run has 1 sampler + 1 solvers pool; over-long last line of
    the GRF example). Its verification: `minimal_example` and `one_process_only` sample files byte-identical
    before/after; first MH stage of `own_solver` and `continue_sampling_example` byte-identical (DAMH stages
    differ run to run, collector); GRF new version rc 0, 313 s. The GRF prior change
    (`PriorIndependentComponents` of 20 normals -> `Normal(0, 1)`) was NOT compared against the old version.
    (o) Renames (author approved): `one_process_only.py` -> `without_mpi.py`, `neural_network_surrogate.py` ->
    `neural_network_random_walk.py`, `hamiltonian_neural_network_example.py` -> `neural_network_hamiltonian.py`,
    `continue_sampling_example.py` -> `continue_sampling.py`, `post_processing_with_html_report.py` ->
    `post_processing.py`, `sampling_diffusion_grf.py` -> `diffusion_grf.py`, `grf_diffusion.py` ->
    `solver_examples/diffusion_grf_solver.py`, output directories renamed accordingly (`out_without_mpi`,
    `out_neural_network_random_walk`, `out_neural_network_hamiltonian`, `out_post_processing`,
    `out_diffusion_grf`), `tests/mpi/test_mpi_toy_example_hamiltonian_nn.py` -> `test_mpi_toy_examples.py`.
    References updated in README, docs, tests, the examples, `sampling_diffusion_grf_simplified.py` (import).
    NOT updated: the untracked scratch file `toy_examples/template_experiment_manual_test.py` still imports
    `grf_diffusion` (it will fail), `pdf_reports/` texts and older notes name the old files. All nine
    renamed/restyled examples run once from a scratch copy: rc 0, reports written.
    (p) Docs (author: check everything, prefer shortening, current state only, no development history, AI
    note in `docs/README.md`): `docs/README.md` rewritten by me; the other seven files reviewed by five agents
    (brief in the session scratchpad), results reviewed below.

45. **Documentation review for the release (2026-12-21, author request; uncommitted at the time of writing).**
    All of `docs/` now describes the current state only (no dates, plan codes, references to these notes,
    deleted names), shortened from 2139 to 1263 lines: `README.md` (by me; says "generated by AI"),
    `running.md` 485 -> 225, `stages.md` 409 -> 266, `outputs.md` 580 -> 292, `configuration.md` 159 -> 81,
    `concepts.md` 166 -> 123, `writing_a_solver.md` 132 -> 103, `writing_a_surrogate.md` 154 -> 121 (five
    agents, one brief; every file's diff read by me; cross-links checked by script, one anchor fixed).
    **Decision taken by me, to confirm:** the experimental options (exact step, audit, Polyak averaging,
    error model, installation rules, Auto) are described in one or two sentences, marked "(experimental)",
    with no convergence statements, already on `working_Kuba` (item 37 said: only on the release branch).
    Checked by running: process-layout table for 1-4 ranks, no-MPI behaviour, every code sample of
    `stages.md`, the output files and CSV headers of a local run, an MPI run with a network and a local
    continuation, the multiplicity rule, single-rank `run_sampling` cases. Corrections of fact (examples):
    `run_sampling()` prints `describe()` only with `debug=True`; the internal prior is N(0, I) only for
    `Normal` and `PriorIndependentComponents`; the sub-chain always has exactly `subchain_length` steps;
    `Block`/`Mixture` lists are required; a DAMH first stage without a surrogate raises (does not hang);
    `PolynomialSklearnUpdater` also saves its state; `raw_data` does not depend on `save_to_file`;
    `last_sample` is in internal coordinates; `carry_over/<stage>.npz` is written by every stage.
    My fixes after the agents: the `field_builder`/`coords`/`measurement_points` note restored in
    `writing_a_solver.md` (the agent had not found them in `core.py`); start-up log statement in `running.md`.
    Statements kept without a run (from docstrings): listed in the agents' reports; main ones: tempered /
    flattened Hamiltonian "posterior unchanged", `dimension_robust` acceptance vs dimension, columns that
    appear only with experimental options, `surrogate_quality_test.csv`, file-transfer details.
    **Code findings from the review (NOT fixed):**
    (a) `core.py:560`: `check_tag_upper_bound(stages)` is indented inside the `elif ... _auto is not None`
    branch, so the MPI-tag start-up diagnostic runs only in the automatic mode.
    (b) `run_sampling` with `use_collector=False` ignores `surrogate_updater` silently; a DAMH/Hamiltonian
    stage then fails at a bare `assert commEvaluator is not None` (`process_SAMPLER.py:166, 175`).
    (c) User-visible messages contain internal references: `ValueError` texts "see note 30 §4", "note 32
    §1.2" (`proposals.py:247, 253`), `RunFormatError` "author decision 6, 2026-09-17" (`run_data.py:162-178`),
    the old-layout `selection.json` message (date).
    (d) Stale comments/docstrings: `configuration.py:145-153` (`Stage.adaptive=True` on a Block), `RunData`
    and `Samples.load_carry_over` ("carry_over is None for non-adaptive stages": every stage writes it),
    docstrings of `stages.py`, `proposals.py`, `installation.py`, `proposal_builder.py`, `surrogates/parent.py`
    full of plan codes and dates; `stages.py:87-96, 155-167` make exactness claims for experimental options.
    (e) `subchain_stats` column `subchain_max_length` holds `Stage.subchain_length`; manifest key
    `stage_counters` is written only by the local runner.
    (f) Environment: the manifest records `surrdamh_version: "0.2.0"` (stale package metadata in
    `/dolfinx-env`; `pip install -e .` fixes it; `setup.py` says 2.0.0).

46. **Comments, docstrings and message texts cleaned for the release (2026-12-21, author request: "already on
    this branch").** All 59 library files + the example solvers: development history removed (dates, plan and
    finding codes, references to these notes, to the unpublished paper, to studies and tests; "used to" /
    "formerly" wording), docstrings shortened to the current behaviour, the experimental options and the
    automatic mode marked "(experimental)" with every exactness / ergodicity / theory claim removed, the old
    "Created on ... @author" editor headers removed. Library: 21332 -> 20826 lines (1255 insertions, 1768
    deletions). Six agents (three Opus: `modules/proposals.py`, `modules/algorithms.py`, the public API
    files; three Sonnet), one brief, every report read; **proof that no code changed:** a checker
    (`scratchpad/sweep/check_code_unchanged.py`: the AST without docstrings is compared with commit a9e1146,
    string literals listed separately; self-tested on a deliberate code change) prints STRUCTURE IDENTICAL for
    all 64 files. **Changed string literals = message texts only (25):** `proposals.py` 2 ("see note 30 §4",
    "note 32 §1.2" removed), `stages.py` 4 ("(WS7)", "the paper's rule" x2, and "a bias has been measured" ->
    "can bias the samples", with `tests/unit/test_describe.py` adapted), `auto.py` 7 (plan notes: "(S1)",
    "(S2)", "(S3)", "continue_sampling_auto does not exist yet"), `modules/communication.py` 2 ("(finding
    2.9)"), `modules/run_data.py` 6 ("author decision 6, 2026-09-17", "decision 6", "old manual
    continuation"), `modules/proposals.py` 1 ("(G5)"), `post_processing/selection.py` 1 (date),
    `post_processing/statistics.py` 1 ("decision 6"), `post_processing/html_report.py` 1 (report text of
    section 5: the sentence with a date; the HTML report text changes there). No manifest key, CSV column
    or file name changed.
    Docstrings that contradicted the code, corrected: Auto fast mode T = 3.0 (docstring said pi/2), Auto
    warm-up is burn-in (docstring: "excluded"), `write_report` catches only `visualize_solution()` errors,
    `RunData.carry_over` / `Samples.load_carry_over` (every stage writes it), the number of columns of
    `installations`, `SolverSpecExampleNonlinear` (2 parameters), `Hamiltonian.__init__` (gradients are set by
    `set_gradient_functions`), the stale `Stage.adaptive=True` comment in `configuration.py`.
    Kept on purpose: the maintainer mathematics of the proposals and the MPI protocol-order comments (present
    tense), published references, "bit for bit" where it describes present behaviour, the variable names
    with plan codes (`_S2_FIELDS`, `S2_NOTES_COLUMNS`), `LEGACY_SURROGATE_TYPE_NAMES` and the `legacy_keys`
    map (code).
    **Code oddities seen, NOT changed (candidates for the release clean-up):** three unused functions in
    `modules/tools.py` (`generate_surrogate_test_data`, `compute_test_log_posterior`,
    `normalized_weights_from_log_posterior`); `modules/Gaussian_process.py` used only by a test; an
    unreachable line after `raise NotImplementedError` in
    `algorithms._compute_surrogate_log_likelihood_gradient`; `"mpi_pull"` "reserved and not implemented yet";
    tests still carry history in their own comments (tests are not part of the release).
    Not cleaned: `toy_examples/solver_examples/bimodal*.py` and the other files that do not go to the release.

47. **Two start-up fixes in `Problem.run_sampling` (2026-12-21, author: "yes"; item 45 (a), (b)).**
    (a) `check_tag_upper_bound(stages)` moved out of the automatic-mode branch: called on rank 0 of every MPI
    run (diagnostic only; here MPICH reports `MPI_TAG_UB` = 1073741823, so nothing is printed in practice).
    (b) New `ValueError` before any MPI communication when `use_collector=False`, `surrogate_evaluator` is
    None and a stage is DAMH or has a gradient-needing proposal; the message says that a given
    `surrogate_updater` would not be used and names `use_collector=True`, `surrogate_evaluator=`,
    `run_sampling_local`. Before: the updater was dropped silently and the sampler died at
    `assert commEvaluator is not None`. Not changed: an updater given with `use_collector=False` and
    MH-only stages is still ignored without a message. Tests:
    `tests/unit/test_problem.py::test_run_sampling_without_collector_names_the_missing_surrogate` (2 cases)
    and `::test_run_sampling_checks_the_mpi_tag_bound_in_every_run`; with the previous `core.py` the first
    aborts the test process (MPI abort, exit code 1) and the second fails. `docs/configuration.md` updated.

48. **Release mechanics and audit of the release preview (2026-12-21).** Author decision: the "Co-Authored-By:
    Claude" lines may stay on `working_Kuba`; the release must not carry them. Therefore the release is ONE
    new commit on `Version2` whose tree is the release preview (`tmp_release_preview/`, built by the scratch
    script from HEAD), with a commit message WITHOUT the co-author line, tagged `v2.0.0`; `working_Kuba` is
    not merged into `Version2`. Audit of the preview (92 files): AI is mentioned only in `docs/README.md`;
    no personal paths, names or references to tests / notes. Proposed removals, waiting for the author:
    `evaluator_transfer="mpi_pull"` (reserved, raises), one TODO comment (`modules/proposals.py`),
    `modules/Gaussian_process.py` (unused, debug prints), five unused functions in `modules/tools.py`, about
    15 further unreferenced functions / methods (to be decided one by one), `.vscode/settings.json`,
    `requirements.txt` (duplicates `setup.py`), commented-out lines in `setup.py`; "Development Status :: 3 -
    Alpha" in `setup.py`; internal names with plan codes (`_S2_FIELDS`, `S2_NOTES_COLUMNS`). Flagged as
    sensitive: README / `setup.py` name one author while the history has commits of P. Exner (32 in
    `surrDAMH/` since v1.0) and M. Béreš (3): acknowledgement line to consider; the run manifest records the
    host name and git state.

49. **Removals after the preview audit (2026-12-21, author: "per your recommendations"; uncommitted at the time
    of writing).** Removed on `working_Kuba`: `Configuration.evaluator_transfer="mpi_pull"` (reserved value that
    only raised; an unknown value still raises `ValueError`), `surrDAMH/modules/Gaussian_process.py` (helper
    that assembled a block noise covariance; used by nothing in the library, only by two tests, removed with
    it), five unused functions of `modules/tools.py` (`generate_surrogate_test_data`,
    `compute_test_log_posterior`, `normalized_weights_from_log_posterior`,
    `surrogate_restart_state_has_snapshots`, `load_surrogate_restart_state_if_available`) and its now unused
    imports, one TODO comment and one stray formula comment in `modules/proposals.py`, `requirements.txt`
    (duplicate of `setup.py`), in `setup.py` the classifier "Development Status :: 3 - Alpha" and the
    commented-out lines. `.vscode/settings.json` stays on `working_Kuba` and is left out only of the release
    (preview script). `git blame -w -M -C` on the files of the release (before these removals): 20879
    non-blank lines last changed by dom0015, 73 by P. Exner (37 `setup.py`, 36 `Gaussian_process.py`), 1 by
    M. Béreš (`process_SOLVER.py`). Waiting for the author: twelve further unreferenced functions (list given
    in the conversation; also `tools.evaluate_on_a_grid`, found later), acknowledgement line in README.
    **Later the same day (author decisions):** `requirements.txt` is KEPT (restored; new test
    `tests/unit/test_install_files.py::test_requirements_txt_names_the_setup_requirements`). `setup.py` was
    written anew at the author's request (she wants to be the author of the file; the old skeleton was by
    P. Exner): same name, version 2.0.0, licence, author, dependencies and `python_requires`; new summary
    text, keywords and classifiers; **one behaviour change:** `find_packages(include=["surrDAMH",
    "surrDAMH.*"])`, so a non-editable install no longer installs the `tests` package next to `surrDAMH`.
    Checked by `pip install --no-deps` of a copy into a scratch venv: version 2.0.0, top level `surrDAMH`
    only, 58 Python files (all of the package), metadata as written. Further unreferenced code removed
    (author: "per your recommendations"): `InMemorySnapshotSink.get_snapshot_arrays`,
    `Sample.log_posterior_approx`, `TestData.reduce_size`,
    `SamplesStatistics._load_snapshot_parameters_and_observations`,
    `Autocorrelation.calculate_autocorr_time`, `SamplingResult.final_sample` / `by_stage_name`,
    `closest_point_distance` / `closest_point_distance_kdtree`, `NeuralNetworkUpdater.get_loss_on_data` /
    `save_snapshots`, `tools.evaluate_on_a_grid`. Kept: `lognormal_to_normal`, `beta_to_normal`,
    `PosteriorStatistics.merge`, `NeuralNetworkUpdater.initial_training`. Consequence: the unlisted,
    not-runnable `toy_examples/sampling_TSX.py` calls the removed `updater.save_snapshots()`.
    **Author decision 2026-12-21:** no acknowledgement of other contributors in README (two wordings were
    offered and declined). README has affiliations (two departments) and the funding acknowledgement
    (EURAD-2, INODIN) only.

50. **First Docker test by the author on a PC without a GPU (2026-12-21), CPU configuration.** The container
    was built and `postCreateCommand` (`pip install -e .`) ended with "Successfully installed surrDAMH-2.0.0".
    Versions in the freshly built image differ from the tested ones (unpinned by decision): torch 2.16.0+cpu
    (tested 2.11.0), scikit-learn 1.10.0 (1.8.0), pandas 3.1.2 (3.0.3 here); numpy 2.2.6, scipy 1.16.3,
    mpi4py 4.1.1 as tested. The examples were NOT yet reported as run there. pip 25.2 printed "DEPRECATION:
    Legacy editable install ... (setup.py develop) ... pip 25.3 will enforce this behaviour change".
    Reproduced in a scratch venv (pip 25.2, setuptools 80.9.0 and wheel installed, no pyproject.toml: legacy
    path + the warning); with a three-line `pyproject.toml` (`[build-system] requires = ["setuptools>=64"]`,
    `build-backend = "setuptools.build_meta"`) the same command builds an editable wheel, no warning, version
    2.0.0, package imported from the source directory; a plain `pip install .` works too. Added
    `pyproject.toml` (metadata stay in `setup.py`) and a test in `tests/unit/test_install_files.py`.
    Consequence: the build is isolated, so `pip install -e .` downloads setuptools (needs network; pip >= 25.3
    does this anyway).
    **Author's run of the examples in that container:** `without_mpi.py` ran (remark: the start-up print of
    the configuration is long; `run_sampling_local` prints `describe()` always, `run_sampling` only with
    `debug=True`: inconsistency, decision open). `template_experiment.py` printed many scipy `LinAlgWarning:
    Ill-conditioned matrix` lines: the polynomial of degree 5 on snapshots concentrated in the narrow
    posterior (already seen in item 44 (g)(iv) when the budget was raised, and not fixed then: my omission).
    Reproduced here: 364 warning lines with `max_degree=5`, 0 with 3 or 2, and the sample files of all three
    stages are byte-identical between `max_degree=5` and `max_degree=3` (the model is linear). Template
    changed to `max_degree=3`.
    **Start-up print of the local run (author: yes):** `runner_local` prints `conf.describe()`,
    `problem.describe()` and the stage blocks only with `Configuration(debug=True)` (as `run_sampling` on
    rank 0); the resolved stage list of an automatic run is still printed. `without_mpi.py` now prints 13
    lines besides the progress line (before: about 45). Docs (`running.md`, `configuration.md`, `stages.md`)
    and the docstring of `debug` updated. Tests: default 1099 passed before the new test, +2 new
    (`test_run_sampling_local_prints_the_settings_only_in_debug_mode`), MPI 89, pinned 13.

51. **`neural_network_hamiltonian.py` now moves between the two regions of its posterior (2026-12-21, author
    request: "the most universal option of the earlier tests, if possible not breaking ergodicity").**
    Geometry (grid 1001 x 1001 on [-5, 5]^2): the 99.9 % highest-density set has two connected components,
    a left one around (-1.79, 0.18) with mass 0.301 and a right banana around (1.40, -0.78) with mass 0.698;
    the sign of parameter 0 does NOT separate them (earlier "P(par0 > 0)" statements were a poor indicator).
    Runs of this session, `mpiexec -n 3`, counted stage of 3000 evaluations per chain, region of every state by
    the nearest component, "switches" = changes of region along a chain, two chains per run, one run per row
    unless stated:

    | proposal of the DAMH stages | switches per chain | share of the left region (exact 0.30) |
    |---|---|---|
    | Hamiltonian only (the old example) | 2, 0 | 0.07, 0.00 |
    | + prior draw `PCN(beta=1)`, p 0.2 | 15, 26 | 0.31, 0.35 |
    | + flattened tau 0 (T = pi/2), p 0.2 | 21, 27 | 0.29, 0.36 |
    | + flattened tau 0.05 (T = pi/2), p 0.2 | 22, 32 | 0.38, 0.33 |
    | + flattened tau 0.2, p 0.2 | 4, 5 | 0.23, 0.45 |
    | + tempered (f 0.3, beta 0.1, 30 steps), p 0.2 | 13, 15 | 0.45, 0.43 |
    | + flattened tau 0.05, same settings and carried step, p 0.3, 10 steps | 18, 31 | 0.16, 0.32 |
    | the same, counted stage with the network fixed | 35, 33 | 0.24, 0.27 |
    | the same with `integration_time=2`, network fixed (3 runs) | 66-84 | 0.22-0.40 |
    | **chosen: `num_steps=20`, network fixed (4 runs)** | **194-236** | **0.25-0.33** |

    Chosen = the component recommended by studies 33/34 (flattened likelihood tau = 0.05, same trajectory
    settings as the main component, carried step, probability 0.3) in a `Mixture`; in the counted stage the step
    is fixed (`adaptive=False`) and the network is fixed (`surrogate_model_updates=False`,
    `send_snapshots_to_collector=False`), so that stage is a time-homogeneous delayed-acceptance chain with a
    fixed mixture of reversible kernels. Posterior of the last three runs: mean (0.22, -0.68), (0.20, -0.68),
    (0.23, -0.72), sd (1.47-1.48, 1.06-1.09); exact (grid): mean (0.19, -0.69), sd (1.48, 1.06). Run time 45 s
    (before: 20 s), no warnings. `integration_time=2` was rejected because one of three runs printed the
    "trajectory ... was shortened" RuntimeWarning (the dual-averaged step briefly drops to about 0.002 early in
    the tuning; same transient as item 44 (g)(iii), not investigated). Stage name of the counted stage is now
    `alg0002_DAMH` (test adapted). README line and the header of `neural_network_random_walk.py` updated.
    The notebook with MPI keeps the plain Hamiltonian proposal (unimodal problem).

52. **Leftovers of an earlier run in `output_dir` (2026-12-21; found in the author's test on the second PC).**
    Symptom there: `neural_network_hamiltonian.py` (new version, last stage `alg0002_DAMH`) run into a
    directory that held the old version's `alg0002_DAMH-SMU`: sampling finished, the report stopped with
    `RunFormatError: stage index 2 is used by two directories`. Cause: nothing cleans the output directory
    and `read_run` takes every stage directory and rank file it finds. **Silent variant, reproduced here:**
    a run with 3 stages, then a run with 2 stages into the same directory -> the report (and the posterior)
    still contains `alg0002_MH` of the first run. Author's choice among three options (refuse / read by
    manifest / delete): **refuse**. Implemented: `modules/run_data.py::leftover_outputs` and
    `check_no_leftover_outputs`, called by `Problem.run_sampling` (on every rank, after the stage names are
    assigned, before anything is written) and by `runner_local.run_local`: `FileExistsError` listing the
    per-stage outputs the run would not overwrite (a stage directory with a name this run does not have, a
    rank file of a chain it does not have, a kind of output it does not write for that stage: `raw_data`
    without `save_snapshots_to_file`, anything of a `save_to_file=False` stage, `adaptive_stats` of a
    non-adaptive stage, `installations`/`versions` without a rule, a `carry_over/<stage>.npz` of another
    stage). Nothing is deleted; a repeated run with the same stages and chains overwrites as before;
    surrogate state and test-data files do not block. No MPI message added. Not caught: an
    `adaptive_stats` file of an earlier long run when the new, equally named adaptive stage is too short to
    write one; a stale `selection.json` with the same stage names is still reused (documented behaviour).
    Tests: `tests/unit/test_leftover_outputs.py` (6). `docs/outputs.md` and the `Raises` section of
    `run_sampling` updated. Eight repeated runs of the example into fresh directories: all rc 0.
    **Author confirmations (2026-12-21):** the release has no tests and no `img.png`; she takes care of
    the two questions at the institute (ASEP/RIV licence field, consent with the GPL).

53. **Author's test on a second PC without a GPU (2026-12-21, VS Code Dev Containers).** Reported by the
    author, not run by me. (a) CPU configuration (`.devcontainer/cpu/devcontainer.json`): image builds,
    `pip install -e .` succeeds, `torch 2.16.0+cpu`, `cuda.is_available()` False; all 9 example scripts
    finish (the Hamiltonian one after the old output directory was removed, item 52); both notebooks work
    in VS Code (plots shown). (b) Default configuration (`.devcontainer/devcontainer.json`,
    `hostRequirements.gpu = "optional"`): container starts on the machine without a GPU,
    `torch 2.16.0+cu132`, `cuda.is_available()` False, `neural_network_hamiltonian.py` finishes
    (`device="auto"` -> CPU; counted stage 5870 accepted / 130 rejected over the two chains). Versions
    there: numpy 2.2.6, scipy 1.16.3, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.10.7, mpi4py 4.1.1,
    emcee 3.1.6. README "Tested with" sentence extended accordingly. **Not reported from that PC:** the
    Python, MPICH and dolfinx versions (same base image, so presumably the same as here), the other
    examples and the notebooks in the default configuration, training on a GPU with PyTorch 2.16.0.

54. **Correctness check of all markdown pages (2026-12-21, requested by the author).** Six checkers
    (concepts and stages by Opus, the rest by Sonnet), read-only, each statement against the code, snippets
    and small runs in a scratch directory; every finding verified by me before the edit.
    (a) **Code bug found:** `write_report()` of a run with a `save_to_file=False` stage stopped with
    `ZeroDivisionError: Weights sum to zero` (`html_report.py`, per-stage mean of a stage without samples);
    reproduced on a single run and on a lineage. Fix: `html_report_extended` drops stages without chains from
    `stages_to_disp`. New test `test_report_of_a_run_with_a_stage_that_saved_no_samples` (fails without the
    fix). The line "CpUS unavailable for stages [k]: min() iterable argument is empty" is still printed for
    such a stage (cosmetic, not changed).
    (b) **Wrong in the docs:** `writing_a_surrogate.md` snippet used `conf.no_parameters` (None before
    `run_sampling`) -> `problem.no_parameters`; `writing_a_solver.md` referred to a section "Sizes" that does
    not exist and did not say that a `SolverSpec` carries no sizes.
    (c) **Statement that needed a condition:** `concepts.md`, "`surrogate_model_updates=False` ... leaves pi
    invariant" holds only with a proposal that does not adapt (the default adapts; `Stage.describe()` warns).
    Reworded; the internal-coordinates paragraph now uses `z`, `T = prior.transform`, `p_int`. **For the
    author to read**, the page is mathematical.
    (d) Incomplete statements completed in `configuration.md` (2), `running.md` (1), `outputs.md` (7),
    `stages.md` (8), `writing_a_*.md` (3), `concepts.md` (2). README and the release changelog: no false
    statement; release build script now also removes "tests" from the README docs list and the licence
    bullet reads "(version 1.0 had no licence file)".
    (e) Code comment `algorithms.py` (sub-chain ratio) had `Q(y->x)/Q(x->y) = pi~(y)/pi~(x)`; correct is
    `pi~(x)/pi~(y)`; comment only, the code was right.
    (f) **Trap documented, not changed:** after an MPI run `write_report()` is collective (rank 0 writes, the
    others wait in a barrier); a script that calls it on rank 0 only never ends (a checker's script did
    exactly that and ran into its time limit). Now stated in `outputs.md` and `running.md`.
    (g) **Not changed:** `Block(groups=...)` is not validated (groups that do not cover
    all parameters or overlap are accepted silently) -- author's decision 2026-12-21: leave as it is; the warning text of `_configure_surrogate_gradients`
    still says "deprecated"; `README.md` wording changes requested by the author the same day: no
    "expensive" forward model, documentation "written with the use of AI".
    (h) **Not checked by anyone:** arXiv number of the method paper, image sizes in README, Docker commands
    (not run), `diffusion_grf.py` and the automatic mode against `stages.md`/`outputs.md`, the installation
    formulas (read only), killing a run to confirm the streamed CSV files.
