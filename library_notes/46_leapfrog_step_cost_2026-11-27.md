# Cheaper leapfrog step on the neural-network surrogate

Written 2026-11-27. Implements the author's specification `surrdamh_leapfrog_prompt_2026-11-27.md` (repository
root, Czech): three library changes that make one leapfrog step of the Hamiltonian proposal on the
neural-network surrogate cheaper, in the given order, each tested separately. Starting point: commit `d2cb8eb`
(`surrDAMH/` and `tests/` equal to HEAD). Uncommitted. The background note the specification refers to
(`Bayes_Malta_arxiv_paper/notes/surrdamh_leapfrog_cost_2026-11-27.md`) and its benchmark scripts were not
available in this container; the work follows the specification alone. Review items: item 32 of
`10_manual_review_notes.md`.

Scripts and raw timings: `tmp_leapfrog_cost_2026-11-27/` (`bench_leapfrog_cost.py`, `run_bench.sh`,
`summarise_bench.py`, `rebase_network_md5.py`, `results_*.jsonl`; `lib_before/` is an exported copy of the
library at `d2cb8eb`).

## 1. Result

| per call, single thread, µs (median of 98 timings; 1-min load 8.9–12.5 on 32 cores) | `d2cb8eb` | now | specification's expectation (idle machine) |
|---|---|---|---|
| surrogate value `PyTorchNNEvaluator.__call__` (1 point) | 30.3 | 30.0 | (26 before) |
| gradient path `_compute_surrogate_log_likelihood_gradient` (≈ surrogate cost of one leapfrog step) | 299.0 | 116.5 | 265 -> ~95 |
| `Normal(mean=, cov=).logpdf`, 100 x 100 covariance | 30.6 | 5.9 | 29 -> 5 |
| `Normal(mean=, cov=).grad_logpdf` | 30.2 | 5.6 | (29 before) |

Network 137 -> 3 x 256 -> 100 (silu). The gradient path is 2.6 times cheaper; `logpdf` (hence every MH/pCN/DAMH
acceptance ratio with a full noise covariance) 5 times. The ratio for the gradient path (0.39) is close to the
expected 95/265 (0.36); the absolute times are higher, as expected on a loaded machine (§3).

**Runs are not bit-identical to `d2cb8eb`.** Change 1 changes every log-likelihood with a full covariance in
the last bits (Cholesky instead of LU); changes 2 and 3 change the network gradients (relative difference to the
former float64 gradient 5.7e-7 median, 6.8e-7 max over 20 points on the benchmark network), so Hamiltonian
trajectories on the network differ in the last digits. In the pinned network Hamiltonian run of
`test_polyak.py` / `test_error_model.py` (2-D, 200 evaluations) the accept/reject sequence was unchanged and the
samples differed by at most 6.6e-7 (median 1.2e-7). Evaluators that implement only `jacobian` (all test
evaluators) give bit-identical gradients, and with an uncorrelated (`sd`) likelihood nothing changed: all other
pinned run fingerprints are unchanged.

## 2. What was changed

The invariant of the specification holds: the gradient enters no acceptance ratio, and every surrogate value
stored on a chain state still comes from `PyTorchNNEvaluator.__call__` via `_get_surrogate_observations`
(neither `__call__` nor the output de-normalisation was touched; `_evaluate_surrogate_transition` still calls
the surrogate for the proposed state). None of the "do not" items was done (no reuse of the last gradient's
value, no gradient cache between iterations, `q0`/`p0` copies and finiteness checks untouched, no public
interface change). No optional step was done. MPI messages, seeds, default proposal parameters and output
formats are unchanged.

**Change 1 — `Normal` with a full covariance factorised once** (`surrDAMH/distributions/normal.py`).
- `_factorise_covariance(cov)` (new module function): `scipy.linalg.cho_factor(cov, lower=True)` after checks:
  not a square matrix or non-finite entries -> `ValueError`; `max|C - C^T| > COVARIANCE_SYMMETRY_RTOL * max|C|`
  (`1e-10`, new module constant) -> `ValueError` ("not symmetric"); not positive definite ->
  `numpy.linalg.LinAlgError` (a `ValueError` subclass) with "not positive definite". No inverse is stored.
- `Normal.__init__` (cov branch) stores the factor; `calculate_logpdf_multivariate` /
  `calculate_grad_logpdf_multivariate` use `cho_solve(self._cov_factor, v, check_finite=False)`, so a
  non-finite sample (divergent trajectory) gives a non-finite result as before, not an exception.
- The factor lives in a slot (`__slots__ = ("_cov_factor",)`), i.e. OUTSIDE `__dict__`. `__getstate__` returns
  `__dict__` (the pickle is that of `d2cb8eb`, byte for byte in the test case), `__setstate__` restores it and
  recomputes the factor (pickles written before load). `_init_args` and `__dict__` are unchanged, so the
  cross-rank configuration fingerprint (`normalize_for_comparison`, which reads `__dict__`, e.g. of an
  `initial_samples_distribution`) is unchanged too.
- Scalar and diagonal (`sd`) branch untouched. `rvs` (`multivariate_normal`) untouched.
- `CorrectedNormal.__init__` (`surrDAMH/modules/error_model.py`) no longer calls `cho_factor` itself: its `_cho`
  is the factor `Normal.__init__` computed (the same call with the same arguments, so its results are
  bit-identical); its own `logpdf`/`grad_logpdf` (instance-bound ones popped) are unchanged.

**Change 2 — one recorded pass for the gradient.**
- New `Evaluator.vjp_from_output(self, datapoint: NDArray, vector_function: Callable[[NDArray], NDArray]) ->
  NDArray` (`surrDAMH/surrogates/parent.py`): `J(x)^T vector_function(y(x))`, `y` only forms the vector and is
  not returned. Base-class default = the former body of `_compute_surrogate_log_likelihood_gradient`:
  `y = self(np.array([x]))[0]`, `vector = vector_function(y)`, `vjp(np.array(x), vector)`, and on
  `NotImplementedError` `jacobian(np.array(x))` with the vector formed from the jacobian's own evaluation. The
  fallback computes `J^T (-g)` where the old code computed `-(J^T g)`; these are equal bit for bit in IEEE
  arithmetic (negation is exact and rounding symmetric), checked by a test and by the unchanged fingerprints.
- `AlgorithmBase._compute_surrogate_log_likelihood_gradient` (`surrDAMH/modules/algorithms.py`) calls
  `surrogate_evaluator.vjp_from_output(argument, lambda y: -likelihood_surrogate.grad_logpdf(y))` (the
  surrogate likelihood, i.e. the error-model-corrected one when on, as before).
- `PyTorchNNEvaluator.vjp_from_output` (`surrDAMH/surrogates/torch_perceptron_minibatches.py`): one recorded
  forward pass, the vector from its outputs, one backward pass. `vjp` and `vjp_from_output` share the body
  `_recorded_vjp(datapoint_array, vector_function)`; `_checked_vector` holds the former vector check (`vjp`
  checks use_gradients, datapoint and vector in the former order).
- `docs/writing_a_surrogate.md`: one row for `vjp_from_output` in the evaluator contract table.

**Change 3 — `jacobian` / `vjp` without per-call weight conversion** (default variant only; the float64 model
copy was NOT implemented). `PyTorchNNEvaluator.jacobian` and `_recorded_vjp` work in `_gradient_dtype()` (new:
the dtype of the model's parameters; float32 for a network built here, float64 for a `.double()` model) and no
longer call `model.double()` / `model.float()`. Input, vector, output scale and mean tensors are built in that
dtype; the input and the vector are still rounded to float32 first, as before. A float64 model now stays
float64 (before, `finally: self.model.float()` converted it permanently). `jacobian` and `vjp` share one
precision (their evaluations are equal; `test_surrogates.py` compares them with rtol 1e-7).

Consequence to note: `jacobian`, `vjp` and `vjp_from_output` of a standard network now return float32 arrays
(before float64). The leapfrog adds them to float64 momenta, so the integrator still runs in float64.

## 3. Timings

Own single-thread benchmark (the specification's scripts were not available): `bench_leapfrog_cost.py`
(`OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`, `torch.set_num_threads(1)`, checked in the
output: torch threads 1). One process = per quantity 7 repetitions of 1000 calls (5000 for `logpdf` /
`grad_logpdf`) after a warm-up; the gradient path calls the library function
`AlgorithmBase._compute_surrogate_log_likelihood_gradient` itself on a minimal stand-in for `self`.
`run_bench.sh` alternates "before" (`PYTHONPATH=lib_before`, `surrDAMH.__file__` checked) and "after" (working
tree) processes, so both see the same load. Covariance `0.01 (A A^T / 100 + I)`, A standard normal 100 x 100.

**Load caveat:** the machine was NOT idle: 1-min load average 8.9–12.5 on 32 cores during the measurements
(from outside the container; `docker ps` not available here). Treat the absolute numbers as indicative; the
before/after pairs were interleaved.

Two batches of 7 alternating rounds (`results_final.jsonl` at 13:58–14:00 UTC, `results_repeat.jsonl` at
14:00–14:02 UTC), each 49 timings per quantity and side; median [q25, q75] (min–max), µs per call:

| quantity | batch | `d2cb8eb` | now |
|---|---|---|---|
| value | 1 | 30.4 [29.1, 30.9] (28.3–46.9) | 29.2 [28.4, 30.5] (27.4–32.3) |
| value | 2 | 29.9 [29.4, 30.6] (28.6–32.0) | 30.0 [29.2, 30.7] (28.3–31.7) |
| gradient path | 1 | 300.3 [296.0, 305.1] (287.1–322.7) | 116.5 [113.2, 118.9] (111.4–127.2) |
| gradient path | 2 | 298.3 [293.9, 303.1] (285.0–329.4) | 116.4 [113.0, 118.2] (111.6–122.9) |
| `logpdf` | 1 | 30.7 [30.4, 31.0] (29.9–32.0) | 5.9 [5.7, 6.0] (5.7–6.2) |
| `logpdf` | 2 | 30.2 [29.9, 30.9] (29.7–31.3) | 5.9 [5.8, 6.0] (5.7–6.2) |
| `grad_logpdf` | 1 | 30.2 [30.1, 30.4] (29.5–31.6) | 5.6 [5.4, 5.6] (5.3–5.9) |
| `grad_logpdf` | 2 | 29.8 [29.7, 30.5] (29.3–30.9) | 5.5 [5.4, 5.7] (5.4–5.7) |

Per change (`results_per_change.jsonl`, 3 processes x 7 repetitions each, 14:02 UTC, load 7.2–7.8; library
copies with change 1 only and with changes 1–2 in the session scratchpad), medians of the gradient path: 299
(`d2cb8eb`) -> 266 (change 1: `grad_logpdf` 30 -> 5.4) -> 223 (change 2: one forward pass fewer) -> 116 (change 3:
no weight conversion, float32 passes). `logpdf` 5.7 and value 28.5–28.9 in both intermediate states.

The measurement inside a 12-chain run (specification: done by the paper repository's session from a new image)
was not part of this work.

## 4. Tests

Commands: `/dolfinx-env/bin/python -m pytest tests -q -p no:cacheprovider` (unit + validation) and
`/dolfinx-env/bin/python -m pytest -m mpi tests/mpi -q -p no:cacheprovider` (MPI), run concurrently.

| state | unit + validation | MPI |
|---|---|---|
| `d2cb8eb` (before any change) | 1020 passed, 1 skipped | 69 passed |
| after change 1 | 1020 passed, 1 skipped | 69 passed |
| after change 2 (before adjusting tests) | 1015 passed, 5 failed, 1 skipped | 69 passed |
| after change 2, tests adjusted | the two affected files: 55 passed | — |
| after change 3 + new test file (before re-basing again) | 1043 passed, 4 failed, 1 skipped | 69 passed |
| final (change 3, tests re-based) | 1047 passed, 1 skipped | 69 passed (library unchanged since the change-3 run) |

### 4.1 Failures and what was changed in the tests

All five failures appeared with change 2; change 3 changed the same four pinned values again. Change 1 failed
nothing.

1. `tests/unit/test_polyak.py::test_flag_off_is_byte_identical_to_the_code_before_s3_with_the_network[default,
   explicit_false]` and `tests/unit/test_error_model.py::test_flag_off_is_byte_identical_to_the_code_before_s1[
   default, explicit_false]`: the network Hamiltonian reference run (`hmc`). Cause: change 2 (vector from the
   recorded float64 pass instead of the float32 `__call__` value), then change 3 (float32 passes). Only the four
   `hmc/.../alg0001_DAMH-SMU` entries changed in each file (the MH stage and all random-walk runs unchanged);
   re-based in the existing "rebase" idiom with the comment `# 2026-11-27 rebase (note 46: NN gradient from one
   recorded float32 pass)`. Values (computed by `rebase_network_md5.py` with the tests' own run and hash
   functions):

   | file | entry | `d2cb8eb` | after change 2 | final (after change 3) |
   |---|---|---|---|---|
   | `test_polyak.py` | `hmc/last_sample/...npz` | `4188ed92...` | `588602c0...` | `5beff4c91b8423d40350727e26561475` |
   | `test_polyak.py` | `hmc/raw_data/...csv` | `f40ebdff...` | `cbf5a3a0...` | `396bcdae8417a7c04b4988069518a301` |
   | `test_polyak.py` | `hmc/samples/...csv` | `a289de2b...` | `72e5a2ec...` | `acf584ce97524277b747b0e9e1e978fd` |
   | `test_polyak.py` | `hmc/subchain_stats/...csv` | `02ab3863...` | `40b5711f...` | `a9c5893504a3015cb276f9673faabde0` |
   | `test_error_model.py` | `hmc/last_sample/...npz` | `4188ed92...` | `588602c0...` | `5beff4c91b8423d40350727e26561475` |
   | `test_error_model.py` | `hmc/raw_data/...csv` | `e8e82b26...` | `3bebb0c5...` | `3c2b4385e18c2e25461ba730d70f44e1` |
   | `test_error_model.py` | `hmc/samples/...csv` | `4cab45b0...` | `e6ed6283...` | `8c88c25741900c66e7b08aabf1ce6517` |
   | `test_error_model.py` | `hmc/subchain_stats/...csv` | `eab51a00...` | `49b85a8c...` | `aecc74b64dafda1664e2095101bbd8f3` |

   These pins guard "the flag off changes nothing"; that is still what they check, now against the new
   gradient. The run's accept/reject sequence is unchanged and samples differ by at most 6.6e-7 (§1).
2. `tests/unit/test_polyak.py::test_hamiltonian_damh_uses_the_averaged_network_gradients` (line 538, the
   `assert_array_equal` against the vector from `__call__` that the specification names). Cause: change 2 (max
   abs difference 2.4e-7, relative 5.8e-7 with the float64 recorded pass). Changed to: exact equality with the
   gradient whose vector comes from the recorded pass (`vjp`'s own evaluation), plus `assert_allclose(...,
   rtol=1e-5, atol=1e-6)` against the old `__call__`-vector expression. (With change 3 the old exact assertion
   happens to hold again on this 2-D network, because the float32 recorded pass reproduced `__call__` bit for
   bit there; that is not guaranteed in general, so the test was not reverted.)

No other tolerance or fingerprint was changed. Specifically, as the specification asked:
- `test_surrogates.py::TestNNGradients` (vjp vs `jacobian`, `atol=1e-6`, evaluations with rtol 1e-7): passes
  after every change, unchanged.
- `test_polyak.py` vjp/jacobian on averaged evaluators (`atol=1e-10` against a hand-averaged network): passes
  unchanged (both sides now float32, identical weights).
- `test_input_clip.py` (exact zeros of the gradient in a clipped coordinate, `assert_array_equal`): passes
  unchanged after every change.
- `test_distributions.py`, `test_error_model.py` (apart from the pin above): pass unchanged.
- `test_proposals.py`: all tests passed after every change, including
  `test_leapfrog_stops_integrating_once_the_trajectory_is_not_finite` and
  `test_leapfrog_is_bit_identical_to_the_pre_divergence_check_version`. They mock the gradient functions, so
  none of the three changes reaches them. The specification's remark "(divergence stops calling the gradient)"
  was first recorded here as not attributable; corrected 2026-11-28: like the other parentheses in that list it
  names what the listed test checks, i.e. the first of the two tests above (leapfrog stops calling the gradient
  once the trajectory is not finite). It is not a requested behaviour change; nothing had to be changed for it.
- Pinned fingerprints in `test_tempered_hamiltonian.py`, `test_mixture.py`, `test_prior_bound.py`: unchanged,
  pass after every change (their evaluators implement only `jacobian`, i.e. the base-class default of change 2).

### 4.2 New tests (`tests/unit/test_leapfrog_step_cost.py`, 27 tests)

- (a) `Normal`: `logpdf` / `grad_logpdf` against `np.linalg.solve` on random 40 x 40 SPD matrices with condition
  number 10 (tolerance 1e-12 relative; measured ≤ 6e-16) and 1e8 (tolerance 1e-6; measured ≤ 1e-9), 3 seeds;
  ±inf / NaN in the sample does not raise (also in the `(1, n)` layout); non-symmetric -> `ValueError`;
  indefinite, zero and singular -> "not positive definite"; non-square and NaN covariance -> `ValueError`;
  `sd` branches unchanged; `CorrectedNormal` factorises once (`cho_factor` counted), keeps its own
  `logpdf`/`grad_logpdf` (with `log_normalization`) and survives a pickle round trip.
- (b) the network gradient against the pre-change path (float64 copy of the network, vector from `__call__`):
  relative error < 1e-5 (measured 1.9–2.3e-7), 3 seeds; once against central finite differences of
  `-log L(G(x))` on the float64 copy (< 1e-4); `_compute_surrogate_log_likelihood_gradient` equals
  `vjp_from_output`; the base-class default equals the former code bit for bit for a `jacobian`-only and a
  `vjp` evaluator.
- (c) the Polyak-averaged network's gradient matches the float64 gradient of its own (averaged) network
  (< 1e-5), its values match that network, and it is far (> 1e-2) from both components' gradients.
- (d) pickles: a `Normal(cov=)` pickle and a `PyTorchNNEvaluator` pickle written by the library at `d2cb8eb`
  (embedded, zlib + base64) load and work; new pickles are not larger; `copy.copy`/`deepcopy` work; the
  `__dict__` keys and `normalize_for_comparison` equal those of the old object.
- (e) a float64 model stays float64 after `vjp`, `jacobian`, `vjp_from_output` and returns float64; a float32
  model is not modified (weights equal, dtype float32), and `vjp`/`vjp_from_output`/`jacobian` agree exactly.

### 4.3 Final run

Unit + validation on the final tree: 1047 passed, 1 skipped (1020 + 27 new). MPI: 69 passed (run on the change-3 library; after it
only `tests/unit` files were edited).

## 5. Deviations from the specification and choices made

- Not available, so not used: the background note and the two benchmark scripts; `docker ps` (no docker in the
  container); the machine was not idle (load caveat above). The timings are from my own benchmark.
- Choices (not dictated by the specification): the method name `vjp_from_output` and its signature (returns the
  gradient only, so the recorded outputs cannot be stored by mistake); the factor kept in a `__slots__` slot plus
  `__getstate__`/`__setstate__` (so `__dict__`, the pickle and the configuration fingerprint stay those of
  `d2cb8eb`); the symmetry tolerance `COVARIANCE_SYMMETRY_RTOL = 1e-10` relative to `max|C|`; a non-positive
  definite covariance raises `numpy.linalg.LinAlgError` (a `ValueError`), the other malformed cases `ValueError`;
  `_factorise_covariance` lives in `normal.py`; `CorrectedNormal` reuses the parent's factor object as `_cho`;
  the precision of `jacobian`/`vjp` is the dtype of the model's first parameter (`_gradient_dtype`); `vjp` and
  `vjp_from_output` share `_recorded_vjp`; the input and the vector are still rounded to float32 before the
  pass (as before), also for a float64 model; the change-2 intermediate state used the float64 recorded pass
  (the conversion was removed only by change 3, as ordered).
- Behaviour change beyond speed (intended by the specification, flagged): a non-symmetric (beyond 1e-10
  relative) or indefinite covariance given to `Normal(cov=)` now fails at construction; before, any invertible
  matrix was accepted (an indefinite one gave a meaningless density). The returned gradient/Jacobian arrays of a
  standard network are float32 now.
- `CorrectedNormal` objects that are unpickled recompute the parent's factor once (their own `_cho` is pickled
  as before); not on any hot path.

## 6. Open points

- The 12-chain measurement inside a run (paper repository, new image).
- Whether float32 gradients are accurate enough for the production network's trajectories (acceptance of long
  trajectories): the "Accuracy study" below.
- The float64-copy alternative of change 3 (bit-identical gradients to `d2cb8eb`) was not implemented (only on
  the author's instruction).

## 7. Accuracy study

Independent review, 2026-11-27 (a separate session that did not write the changes). Library code and tests were not
touched. Scripts, tables and figures: `tmp_leapfrog_cost_2026-11-27/accuracy/` (scripts at the top level, numbers in
`results/`, figures in `figures/`); full sampling runs: `out_leapfrog_accuracy_2026-11-27/` (22 MB). BEFORE =
`tmp_leapfrog_cost_2026-11-27/lib_before/` (md5 of every file equal to `git show d2cb8eb:...`), AFTER =
`tmp_leapfrog_cost_2026-11-27/lib_after/` (copy of the working tree, md5 equal to it at the start of the study);
md5 lists in `accuracy/md5_lib_{before,after}.txt`. Every script asserts `surrDAMH.__file__` of its side.

### 7.1 Result first

**A. Surrogate values: unchanged.** `PyTorchNNEvaluator.__call__` is bit-identical before/after on every input tried
(1440 points of the production-size study; 8 evaluators x (220 batch inputs + 30 single-point calls)), and also bit-identical before vs after 40
interleaved gradient-path, 40 `vjp` and 4 `jacobian` calls, in both libraries; the weights hash does not change in
either library (the old float32 -> float64 -> float32 round trip is exact). In an instrumented run of the pinned
network-Hamiltonian configuration of `test_polyak.py`, all 215 surrogate rows stored in `raw_data` of the DAMH stage
equal (bitwise, float32) an output of `__call__`, before and after; with the new code `__call__` is called only for
chain states (221 calls instead of 1081). MH-stage files are byte-identical; DAMH-stage files differ, with the same
accept/reject (multiplicity) sequence and samples differing by at most 6.6e-7 (confirms §1). With a full noise
covariance the stored log-likelihood values change because of change 1 (B), not because of the network.

**B. Likelihood (change 1): neither solver is more accurate.** Against a 50-digit mpmath reference on 51 matrices of
size 100 (condition number 1 to 8e16; random spectra, squared-exponential noise kernel + nugget, noise +
Ledoit-Wolf error covariance as `CorrectedNormal` builds), the relative errors of `logpdf` and `grad_logpdf` grow
like eps64 x condition number for both, and the Cholesky (`cho_solve`) and LU (`np.linalg.solve`) errors are within
a factor 2-3 of each other in every condition-number band (median ratio new/old 10^-0.1 ... 10^0.3; new more accurate
in 30-62 % of cases for `logpdf`, 50-93 % for `grad_logpdf`). What matters for acceptance is the absolute error of
log L: it exceeds 0.01 at condition number ~1e10 for |log L| ~ 5e5 (residual 100 noise sd per component), ~1e12 for
|log L| ~ 5e3 and ~1e14 for |log L| ~ 50, in both versions. Below ~1e8 the change is in the last bits (absolute
difference old - new <= 3e-6 at |log L| ~ 5e5). The Ledoit-Wolf structure never exceeded condition number ~900
(shrinkage), where both are exact to ~1e-14. New behaviour: at condition number 8e16 the Cholesky factorisation
refuses the matrix at construction (`LinAlgError`), where LU returned a log L with 3 % error.

**C. Network derivatives (changes 2 + 3): float32 differentiation costs ~5e-7, the old path's own error is larger.**
Production-size network (137 -> 3 x 256 -> 100; silu, tanh, relu; initialised and trained; noise sd 1e-1 ... 1e-6
of the output scale; diagonal and full likelihood; clip none / 4; 10 points per case: MAP, truth, 3 posterior draws,
3 prior draws, 2 tail points with |x_k| = 6). Float32 differentiation alone (same vector) has relative error median
5e-7, max 4e-5 for silu/tanh; it scales like ~0.2-2 x eps32 x the cancellation factor
`|| |J|^T |v| || / ||J^T v||`, which reached 3.5e3 at the MAP of the trained networks. The dominant error in BOTH
paths is the float32 surrogate value that forms the vector (`__call__` before, the recorded float32 pass after; on
this machine the two are bitwise equal on all 150 points tried): the old and the new gradient have the same error
against the float64 reference (median ratio 1.01, correlation of log errors 0.96). At posterior-typical points the
error is <= 8e-4 (angle <= 0.05 deg) down to noise 1e-6; at prior/tail points <= 2.5e-5. **Yes, there is a regime
that loses most digits: at the posterior mode with a strongly informative likelihood** (median relative error 3.5e-3
at noise 1e-2, 1.7e-2 at 1e-3, 0.86 at 1e-4, up to 1.7e3 at 1e-6, angles up to 90 deg) — **but it is identical
before and after** (the float32 output rounding eps32 |d| enters the vector divided by sigma^2, while the true
gradient at the mode is small); the float32 differentiation adds <= 4e-5 there. ReLU: at Gauss-Newton end points that
sit on a kink, float32 and float64 forward passes pick different active sets (gradient difference up to 55 %, jacobian
up to 34 %); this never happened at any of the 432 non-MAP ReLU points (max 5e-7) and is a choice of subgradient, not
a loss of precision (after the change `vjp` and `jacobian` agree on the kink, <= 1.8e-6).

**D. Hamiltonian proposal: different, not worse.** Same (q0, p0) (equilibrated states of a float64 HMC chain),
standard and dimension-robust leapfrog, L = 10 ... 1000, step 0.2 ... 1.0 x 2/sqrt(lambda_max): endpoints of the old
and new trajectories differ by 3e-7 ... 3e-5 at step fraction 0.2 and up to 3e-3 at 0.95 (L = 1000), growing with L,
and are as far from each other as the old trajectory is from the float64 one (fig. 3). Median |dH_new - dH_ref| equals
|dH_old - dH_ref| within a factor 0.68-1.15 (5 of 9 case/step groups favour the new path); mean acceptance probabilities agree
to <= 2e-3 (e.g. 0.6826 / 0.6825 / float64 0.6824); in 900 paired trajectories |dH_new| > |dH_old| in 432 (48 %,
sign test z = -1.2); no trajectory diverged in one version and not the other. Full runs (6 + 6 local runs: 6
parameters, full noise covariance, network 32 x 32, Hamiltonian DAMH at 0.5 and 0.9 x the stability limit, 3 seeds
each, before vs after): the accept/reject sequence is identical in all 6 pairs, samples differ by <= 6e-6 (first 50
rows; no row anywhere by more than 1e-3), acceptance
rates and posterior means/variances are identical to the printed digits (z = 0.00). No sign of a systematic
degradation.

**Recommendation.** The float32 default is acceptable; the float64-copy alternative of the specification is not
needed for accuracy in any regime tested. It would also not help where the gradient is actually poor (mode of a
strongly informative likelihood), because that error comes from the float32 surrogate value, which the float64 copy
would not change (see 7.6). Change 1 is fine: Cholesky is as accurate as LU; ill-conditioned covariances (> ~1e10)
are unreliable with either.

### 7.2 Limitations, cuts, unverified

- One machine, torch 2.11.0 CPU, numpy 2.2.6, scipy 1.16.3, single thread. The bitwise equality of the recorded float32
  pass and `__call__` (which makes the old and new vectors equal here) depends on torch/BLAS kernels and is not
  guaranteed elsewhere; if they differ, the vector difference is of the size of the float32 value error in C (same
  order as the old path's own error), so the conclusions should hold, but this was not checked on another platform.
- "Trained" networks: 4000 AdamW steps with the library's updater (held-out RMSE 0.33-0.41 of the output scale, i.e. a
  rough surrogate with realistic weight scales, `results/net_build.log`). The noise levels were imposed by re-expressing
  the last layer in the library's "likelihood" normalisation (W' = W s0/s, b' = (b s0 + m0 - d)/s, rounded to
  float32), which is how a network trained at that noise level is parametrised; networks were not retrained per level.
  Data were generated from the network itself (d = G(x*) + noise), output mean ~1 output scale; offsets |d| >> output
  scale (which would amplify the float32 value error) were not studied.
- MAP points: Gauss-Newton (float64, QR) converged (|grad log posterior| / |x| < 1e-3) for all initialised silu/tanh
  cases except tanh at 1e-6 full; for trained silu down to noise 1e-4 diag / 1e-3 full; for trained tanh down to 1e-4
  diag / 1e-2 full; never for relu (end points on kinks). Non-converged MAP rows are excluded
  from the "map" rows of the tables (they are in `grad_table.csv` with `map_converged=False`).
- D trajectories: silu trained network only, 3 cases (noise 1e-2 diag, 1e-3 diag, 1e-2 full), prior N(0, I), mass I;
  lambda_max is that of the Gauss-Newton Hessian at the MAP, so the true stability limit along the trajectories is
  lower (fraction 1.0 is already unstable). A first trajectory batch started from Laplace draws was discarded (states far
  from equilibrium; |dH| dominated by the transient; overwritten by the equilibrated batch).
- Full runs: a small problem (6 parameters, network 32 x 32), not the production network; because every before/after pair
  made identical decisions, the across-seed statistical comparison is degenerate (it cannot show more than the paired
  identity). The first design (10 parameters, step above the stability limit) **failed**: the surrogate HMC never
  accepted; the run was killed and its directory deleted, then redesigned with the step set from lambda_max.
- B: the error of the computation given the float64 matrix and residual; mean = 0, so the residual is exact.
- Not done (time): GPU, float64 models (`.double()`), the error-model-corrected likelihood inside a run, the
  `transform_before_surrogate` path (raises `NotImplementedError` for gradients anyway), more than one network
  architecture for D.

### 7.3 Plan and range extension

Plan: A bitwise checks (direct + instrumented run); B 51 covariances x 2 residual types x 3 magnitudes against mpmath;
C 144 cases x 10 points, old/new/float64 + error-source split; D same-start trajectories (3 cases x 2 integrators x
6 starts x 5 step fractions x 5 lengths, old/new/float64) + 12 full runs.

| parameter | initial grid | extension | what was done / result |
|---|---|---|---|
| condition number (B) | 1e0 ... 1e12 | 1e13 ... 1e16 (kernel nugget down to 1e-16: 4.5e18) | pre-planned; errors keep growing ~ eps x cond to the end; Cholesky refuses from 8e16 on; nothing beyond singular to extend to |
| noise sd / output scale (C) | 1e-1 ... 1e-4 | 1e-5, 1e-6 | pre-planned; MAP error (both paths) still grows towards 1e-6 (largest at the boundary) — not extended further, the gradient there is already meaningless (relative error 1e2 ... 1e3) in both; float32-differentiation-only error flat (4e-7 ... 4e-5) |
| tail distance (C) | prior draws, |x_k| = 6 | — | effect not largest at the boundary (tail errors <= prior errors); not extended |
| number of leapfrog steps (D) | 10, 30, 100, 300 | 1000 | pre-planned; differences grow with L (largest at 1000) but stay equal to old-vs-float64 differences; not extended further (at L = 1000, step 1.0 trajectories are already chaotic in all three versions) |
| step fraction (D) | 0.2, 0.5, 0.8, 0.95 | 1.0 | pre-planned; at 1.0 all versions are unstable (acceptance ~0) |
| cancellation factor (C) | as produced by the cases (up to 3.5e3) | — | not controlled directly; float32-only error tracks it (results/grad_summary.txt) |

### 7.4 Setup (reproduction)

All with `/dolfinx-env/bin/python`, `OMP/MKL/OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)` (training and the
float64 case construction used 4 threads / 16 processes; only the saved weights matter), working directory
`tmp_leapfrog_cost_2026-11-27/accuracy/`; `PYTHONPATH=../lib_before` or `../lib_after`.

| step | command | seeds | output |
|---|---|---|---|
| B cases / sides / reference / analysis | `lik_cases.py`; `lik_side.py before`, `lik_side.py after`; `lik_ref.py 12` (mpmath, `mp.dps = 50`, hand-written Cholesky + substitutions on the exact binary entries); `lik_analyse.py` | 20261127 | `results/lik_table.csv`, `lik_thresholds.txt`, fig. 1 |
| C networks | `net_build.py after` (NeuralNetworkUpdater, (256,256,256), AdamW lr 1e-3, 8 x 500 steps, 5000 snapshots of G(x) = c + B tanh(Ax/sqrt(137)) + 0.3 Dx/sqrt(137), output normalisation "likelihood" at sd 0.05 S) | 46 | `results/nets_base.npz`, `net_build.log` |
| C cases + float64 reference | `net_cases.py` (plain torch float64 forward of the same float32 weights, at the float32-rounded input; validated against central differences, h = 1e-5: relative error 4e-10 ... 5e-9) | 4646 | `results/net_cases.log` |
| C library sides | `grad_side.py before`, `grad_side.py after` (the library's `AlgorithmBase._compute_surrogate_log_likelihood_gradient` on a stand-in `self`, `vjp` with the reference vector, `jacobian`) | — | — |
| C analysis | `grad_analyse.py` | — | `results/grad_table.csv`, `jac_table.csv`, `grad_summary.txt`, `jac_summary.txt`, fig. 2 |
| A | `a_side.py before|after` (+ inline comparison), `run_side.py before|after A_hmc 0`, `a2_analyse.py <run dirs>`, `a3_recorded_vs_call.py` | 31, 5 | `results/a1_summary.txt`, `a2_summary.txt`, `a3_summary.txt` |
| D trajectories | `traj_q0.py`; `traj_side.py before|after|ref`; `traj_analyse.py`; `traj_extra.py` | 99, 777 | `results/traj_table.csv`, `traj_summary.txt`, `traj_extra.txt`, fig. 3 |
| D full runs | `run_side.py before|after D_stat|D_edge 1|2|3`; `run_analyse.py` | updater seed = s, `seed_offset` = 100000 s | `out_leapfrog_accuracy_2026-11-27/`, `results/run_summary.txt` |

The large intermediate arrays (`net_cases.npz`, `grad_{before,after}.npz`, `a_{before,after}.npz`, ~140 MB) were
deleted after the analysis; the commands above regenerate them (deterministic seeds).

### 7.5 Result tables

**B — maximum absolute error of log L, noise-like residuals** (`results/lik_thresholds.txt`; old = `np.linalg.solve`,
new = `cho_solve`; k = residual in noise sd per component):

| condition number | k = 1 (\|log L\| ~ 50) old / new | k = 10 (~5e3) | k = 100 (~5e5) |
|---|---|---|---|
| 1 ... 1e2 | 7e-15 / 7e-15 | 9e-13 / 9e-13 | 2e-10 / 2e-10 |
| 1e4 ... 1e6 | 2e-11 / 1e-11 | 2e-9 / 1e-9 | 2e-7 / 1e-7 |
| 1e8 ... 1e10 | 3e-7 / 3e-7 | 3e-5 / 3e-5 | 3e-3 / 3e-3 |
| 1e10 ... 1e11 | 3e-6 / 3e-6 | 3e-4 / 3e-4 | 3e-2 / 3e-2 |
| 1e11 ... 1e12 | 1e-5 / 2e-5 | 1e-3 / 2e-3 | 8e-2 / 2e-1 |
| 1e12 ... 1e13 | 4e-4 / 2e-4 | 4e-2 / 2e-2 | 3.6 / 1.6 |
| 1e14 ... 1e15 | 4e-3 / 3e-2 | 0.5 / 2.6 | 29 / 260 |
| 1e15 ... 1e16 | 0.18 / 0.13 | 18 / 13 | 1.7e3 / 1.3e3 |
| 8e16 (kernel, nugget 1e-15) | 0.15 / refused | 24 / refused | 1.2e3 / refused |

Relative errors (fig. 1): log L median 3.6e-16 / 2.4e-16 (cond < 1e3), 1.4e-13 / 2.3e-13 (1e3 ... 1e8), 1.0e-8 / 6.9e-9
(1e8 ... 1e12), 1.2e-5 / 1.3e-5 (1e12 ... 1e14); grad log L median 6.7e-15 / 6.3e-15, 4.6e-12 / 3.3e-12, 9.6e-8 /
5.6e-8, 6.7e-5 / 4.7e-5. Old - new difference of log L (noise-like, max): <= 1e-8 below cond 1e4, <= 3e-6 below 1e8,
<= 0.31 below 1e12 (k = 100).

**C — relative error of the gradient vs float64, median [max] over activations, weights, likelihoods and clip**
(`results/grad_summary.txt`; "vector" = old path vs float64-differentiation with the float64-evaluated vector, i.e.
the float32-value error; "fp32 diff" = new vs old `vjp` with the same vector):

| points | noise / scale | old path | new path | vector (fp32 value) | fp32 diff only | max angle new (deg) | cancellation (median) |
|---|---|---|---|---|---|---|---|
| MAP (converged) | 1e-1 | 4.1e-5 [8.8e-3] | 4.1e-5 [8.8e-3] | 4.1e-5 [8.8e-3] | 8.6e-7 [8.3e-6] | 0.50 | 38 |
| MAP | 1e-2 | 3.5e-3 [0.82] | 3.5e-3 [0.82] | 3.5e-3 [0.82] | 4.1e-6 [2.3e-5] | 43 | 250 |
| MAP | 1e-3 | 1.7e-2 [9.9] | 1.7e-2 [9.9] | 1.7e-2 [9.9] | 1.4e-6 [3.9e-5] | 74 | 33 |
| MAP | 1e-4 | 0.86 [11] | 0.86 [11] | 0.86 [11] | 1.6e-6 [8.0e-6] | 95 | 36 |
| MAP | 1e-6 | 150 [1.7e3] | 150 [1.7e3] | 150 [1.7e3] | 1.1e-6 [1.6e-6] | 93 | 30 |
| truth x* (residual ~ noise) | 1e-2 / 1e-4 / 1e-6 | 3.8e-5 / 3.7e-3 / 0.35 | same | same | 4.8e-7 [6.6e-7] | 0.04 / 3.2 / 86 | 7 |
| posterior draws | 1e-1 ... 1e-6 | 2.4e-6 ... 3.5e-5 [8.6e-4] | same | same | 4.5e-7 [6.5e-7] | <= 0.05 | 4-5 |
| prior draws | 1e-1 ... 1e-6 | 3e-7 ... 2e-6 [2.5e-5] | 6e-7 ... 2e-6 [2.5e-5] | same as old | 4.5e-7 [1.1e-6] | <= 0.002 | 4-6 |
| tail (\|x_k\| = 6) | 1e-1 ... 1e-6 | 3e-7 ... 1.4e-6 [1.6e-5] | 6e-7 ... 1.6e-6 [1.6e-5] | same as old | 4.6e-7 [8.2e-7] | <= 0.001 | 4-6 |

Float32 differentiation alone by network (all points, median [max]): silu init 5.0e-7 [1.7e-6], silu trained 5.0e-7
[3.9e-5], tanh init 5.0e-7 [1.9e-6], tanh trained 5.0e-7 [3.5e-5], relu 3-4e-7 [0.27-0.55, only at kink MAP points;
max 5.1e-7 elsewhere]. Diagonal vs full likelihood: same (4.7e-7 / 4.6e-7 median). Clip 4 on tail points: no
difference beyond the exact zeros (max 1.6e-5 both). New vs old path worse in 75 % of points but by a median factor
1.01. Jacobian new vs old (`results/jac_summary.txt`): relative (Frobenius) 3.6e-7 ... 4.9e-7 for silu/tanh, old
jacobian = float64 reference exactly; relu kink points up to 0.34. `vjp` vs `jacobian^T v` in the new code <= 7.6e-7
away from the mode, <= 9.2e-5 at the MAP (cancellation; the old code: <= 2.4e-13). Values `__call__` vs float64:
<= 2.4e-5 noise sd at noise 1e-1, growing like 1/sigma to 1-3 noise sd at 1e-6 (both versions; `__call__` is
unchanged).

**D — trajectories from the same (q0, p0)** (`results/traj_table.csv`, `traj_extra.txt`; 6 starts per cell; step
fraction of 2/sqrt(lambda_max); H from the float64 potential):

| case (noise / likelihood) | steps (f <= 0.95, all L) | median \|dH - dH_ref\| old / new | median \|q - q_ref\| old / new | mean acceptance old / new / float64 | mean \|dH\| old / new / float64 |
|---|---|---|---|---|---|
| 1e-2 diag | 240 trajectories | 1.4e-3 / 1.6e-3 | 1.15e-5 / 1.12e-5 | 0.6826 / 0.6825 / 0.6824 | 2.111 / 2.114 / 2.108 |
| 1e-2 diag, L >= 300 | 96 | 5.7e-3 / 4.9e-3 | 1.6e-4 / 1.7e-4 | 0.6129 / 0.6126 / 0.6125 | 2.527 / 2.536 / 2.520 |
| 1e-3 diag | 240 | 1.4e-2 / 1.6e-2 | 1.10e-5 / 1.11e-5 | 0.6310 / 0.6303 / 0.6306 | 1.516 / 1.514 / 1.510 |
| 1e-3 diag, L >= 300 | 96 | 3.9e-2 / 4.5e-2 | 4.5e-5 / 4.5e-5 | 0.5862 / 0.5842 / 0.5856 | 2.262 / 2.264 / 2.251 |
| 1e-2 full | 240 | 1.25e-2 / 1.30e-2 | 1.19e-5 / 1.18e-5 | 0.5520 / 0.5529 / 0.5530 | 1.561 / 1.557 / 1.550 |
| 1e-2 full, L >= 300 | 96 | 3.6e-2 / 2.5e-2 | 5.2e-5 / 5.1e-5 | 0.5606 / 0.5624 / 0.5634 | 1.621 / 1.615 / 1.592 |

Per cell (std leapfrog, 1e-2 diag): new - old endpoint distance 7e-7 (f 0.2, L 10) -> 3e-5 (f 0.2, L 1000); 5e-6 ->
6e-4 (f 0.8); 7e-6 -> 3e-3 (f 0.95). Largest single-trajectory acceptance difference (library potential) over all
cells with f <= 0.95: 0.12 (1e-3 diag, f 0.8, L 1000); median of the cell maxima 6e-3. Sign test over all 900
trajectories (incl. f = 1.0): |dH_new| > |dH_old| in 432, z = -1.2. Divergences: 0 / 0 / 0.

**D — full runs** (`results/run_summary.txt`; DAMH stage, 1500 evaluations, subchain length 1):

| config | seeds | before vs after | surrogate HMC acceptance (s1, s2, s3) | exact-stage acceptance (s1, s2, s3) |
|---|---|---|---|---|
| D_stat (step 0.5 x limit = 0.0234, L = 10) | 1, 2, 3 | identical multiplicity sequence in all 3 pairs; max sample difference <= 9e-7 (first 50 rows), no row > 1e-3 | 0.926, 0.909, 0.900 (both) | 0.458, 0.482, 0.651 (both) |
| D_edge (0.9 x limit = 0.0420, L = 10) | 1, 2, 3 | identical in all 3 pairs; <= 5.7e-6, no row > 1e-3 | 0.723, 0.621, 0.498 (both) | 0.424, 0.380, 0.355 (both) |

Posterior means and variances of all 6 parameters: seed-averaged after - before = 0.00 combined between-seed SE.

### 7.6 Interpretation

- The gradient has two float32 error sources. (i) The surrogate VALUE y that forms the vector C^{-1}(y - d): float32
  output rounding (~eps32 |d| after the de-normalisation `net * s + m` in float32) enters divided by sigma^2. This was
  there before (vector from `__call__`) and is there after (vector from the recorded float32 pass, bitwise equal to
  `__call__` here). (ii) The DIFFERENTIATION J^T v: float64 before, float32 after; relative error ~eps32 x
  cancellation factor, 5e-7 typical, 4e-5 at the worst MAP. (i) dominates (ii) everywhere except at prior/tail points
  with a weak likelihood, where both are ~1e-6.
- (i) becomes fatal near the mode of a strongly informative likelihood: there the true gradient of log L only balances
  the prior (|grad| ~ |x| ~ 10) while eps32 |d| / sigma^2 x |J| grows like 1/sigma. At posterior-typical points the
  gradient itself is ~|J| / sigma and the relative error stays ~eps32 |d| / sigma x small factor (<= 8e-4 at 1e-6).
  The leapfrog integrates where the posterior mass is, so the trajectories (D) are not affected; but the gradient
  direction near the mode is unreliable for noise below ~1e-3 of the output scale, before and after.
- A float64 model copy (the specification's alternative) removes (ii) only. It would not fix (i), because the vector
  would still be formed from a float32 value (`__call__` or a float32 pass); fixing (i) would need the residual
  y - d formed in float64 from the normalised output (`s * net(x) + (m - d)`), which also concerns the stored
  log-likelihood values — out of scope here, pre-existing.
- Trajectory differences grow with L at the rate of any O(1e-7) perturbation of a (mildly chaotic) leapfrog; the
  float64 trajectory is as far from the old one as from the new one, so the new gradient is a different, equally good
  approximation, not a worse one. The energy error dH, the acceptance probability and the divergence behaviour show no
  systematic shift.
- Change 1: Cholesky and LU are both backward stable; the condition-number dependence is that of the problem, not of
  the solver. Where the error matters for acceptance (> 0.01 in log L) the covariance is too ill-conditioned for any
  float64 method; the new construction-time refusal at ~1e16+ is a feature.
- I agree with §1-§5. Two refinements: "last bits" for change 1 holds for well-conditioned covariances only (at
  condition number 1e10-1e12 old and new log L differ by up to 0.3 at |log L| ~ 5e5, both equally wrong); and the
  remark in §4.1 that the recorded float32 pass reproducing `__call__` bit for bit "is not guaranteed in general"
  holds, but on this machine it held on the production-size network too (150 of 150 points, `results/a3_summary.txt`).

### 7.7 Recommendation

Keep the float32 default (change 3) and changes 1-2. No defect was found in the three changes; the float64-copy
alternative is not needed for accuracy. If accuracy of the gradient near the mode matters for very small noise
(below ~1e-3 of the output scale: MAP search, mass-matrix estimation from gradients, gradient-based diagnostics), the
fix is a float64 residual, not a float64 network (7.6), for both the gradient and the stored values. Users with a
noise covariance of condition number above ~1e10 should regularise it (nugget) regardless of the solver.

### 7.8 Open points

- Check on a second platform (other torch/BLAS, GPU) whether the recorded float32 pass still equals `__call__`; if not,
  repeat C's old/new comparison (expected: same error size).
- Pre-existing, for the author: float32 residual y - d (output mean = data in float32) limits the surrogate gradient
  and log L near the mode for noise < ~1e-3 output scale (7.6); decide whether a float64 residual is wanted.
- Full-run statistics on the production network (137 parameters) were not run here.
- `tests/unit/test_surrogates.py` compares `vjp` and `jacobian` with `atol=1e-6` on small networks; on the production
  network at the mode they differ by up to 9e-5 relative in the new code (cancellation in float32). Not a failure of
  any existing test, but a tolerance to keep in mind if such a test is ever written for large networks.

Figures: ![fig. 1](../tmp_leapfrog_cost_2026-11-27/accuracy/figures/fig1_likelihood_vs_condition.png)
![fig. 2](../tmp_leapfrog_cost_2026-11-27/accuracy/figures/fig2_gradient_error_vs_noise.png)
![fig. 3](../tmp_leapfrog_cost_2026-11-27/accuracy/figures/fig3_trajectories.png)
(fig. 1: points at 1e-18 are exact zeros; fig. 2: old and new curves coincide; fig. 3: standard leapfrog, noise 1e-2
diag, acceptance differences below 1e-6 drawn at 1e-6.)
