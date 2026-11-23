# Recommendations for a production run like the one in note 41

Written 2026-11-20 for the run that produced the reports of 2026-11-17: 137 parameters (internal coordinates, prior
N(0, I)), 100 observations, forward solve of about 2.2 s inside each sampler, 12 chains and one collector with a
GPU, network (256, 256, 256), surrogate restored from about 70 000 snapshots, chains started from a fit.

It relies on library changes made on 2026-11-18/19 (file hand-over of the evaluator, error model only where it is
used, backup of the surrogate, shrinkage towards a supplied covariance, `RandomWalk(adapt_shape=...)`). They are in
commit **`9636673`** (`963667398e684bd01c536955a26dab41b8dd6ac5`, 2026-11-23, branch `working_Kuba`, pushed to
`origin/working_Kuba`). Evidence: `42_*` Sections 10–11 and `10_manual_review_notes.md` items 28–30.

## 0. Instructions for the session in `Bayes_Malta_arxiv_paper` (updated 2026-11-23)

The sampling image there has surrDAMH at `70725229`, which has none of these changes. Do this before the next
production run:

1. **Move the image to surrDAMH `9636673`.** How depends on how the image gets the library (this repository cannot
   see that one):
   - pinned git commit in the Dockerfile or a requirements file: change the pin to
     `963667398e684bd01c536955a26dab41b8dd6ac5` and rebuild the image;
   - sources copied at build time: update the copy to that commit and rebuild;
   - a mounted clone installed with `pip install -e`: check out that commit in the clone; no rebuild.
2. **Check that the new version is the one that runs**, inside the container:
   ```bash
   python -c "import surrDAMH; surrDAMH.Configuration(output_dir='x', evaluator_transfer='file'); \
   from surrDAMH.proposals import RandomWalk; RandomWalk(adapt_shape=False); print('surrDAMH ok')"
   ```
   The old version fails on the unknown keyword `evaluator_transfer`.
3. **Change the run script** as in Section 2. Relative to the script of 2026-11-17 that means:
   - add `evaluator_transfer="file"` to `Configuration`;
   - keep `surrogate_error_model` off in every stage (nothing to change if it was never set);
   - pass a held-out set as `surrogate_test_data` if none is passed yet;
   - in an MH warm-up stage use `RandomWalk(scale=C0, adaptive=True, adapt_shape=False)` with the Gauss–Newton
     covariance `C0` at the fit, and start the chains from `Normal(mean=u_fit, cov=C0)`;
   - the counters that were patched in from outside are no longer needed: with `Stage.installation` set, the
     library writes one row per received version to `sampling_output/versions/<stage>/rank*.csv`.
4. **Pilot of about 10 minutes**, then the checks of Section 5. The decisive one: the number of versions a chain
   receives must be close to its number of outer iterations (it was 1–2 in 10 minutes before).
5. **Report back** what the pilot gave (versions received per chain, rows of `surrogate_quality_test.csv`,
   acceptance per stage, any `RuntimeError` about a version file), and anything that differs from Section 4.

Not in the commit: `tests/mpi/test_mpi_evaluator_transfer.py` (the six MPI tests of the file mode) was left
untracked. The library code does not depend on it; the image's test suite just lacks those tests until it is
committed.

## 1. Before the run

1. Use surrDAMH `9636673` in the sampling image (Section 0).
2. In the new image run `python -m pytest tests -q` and `python -m pytest tests/mpi -m mpi -q`. Here: 981 passed and
   1 skipped on this code; the full MPI suite was last run before the 2026-11-19 proposal change (67 passed),
   after it only the part on adaptation and continuation (22 passed).
3. Do a pilot of about 10 minutes with the real model and check the three numbers of Section 5.

## 2. Settings

```python
import numpy as np
import surrDAMH
from surrDAMH import Stage
from surrDAMH.installation import RandomisedInstallation
from surrDAMH.proposals import Hamiltonian, RandomWalk

d = 137
# C0: Gauss-Newton (Laplace) covariance around the fit, in the internal coordinates the chain works in:
#     C0 = inv(I + J^T Sigma_noise^-1 J),  J = Jacobian of the forward map at the fit
# u_fit: the fit, in the same coordinates

conf = surrDAMH.Configuration(
    output_dir=...,
    use_solvers_pool=False, use_collector=True,
    save_snapshots_to_file=True,
    initial_sample_type="user_specified",
    initial_samples_distribution=surrDAMH.distributions.Normal(mean=u_fit, cov=C0),
    min_snapshots_initial=300,
    evaluator_transfer="file",          # new: the surrogate reaches a chain at its next poll
    # evaluator_transfer_dir="/dev/shm/surrdamh",   # optional on one node; see Section 6
)

stages = [
    # warm-up: tunes the step of the random walk, collects snapshots near the posterior
    Stage(algorithm="MH",
          proposal=RandomWalk(scale=C0, adaptive=True, adapt_shape=False),
          time_limit=..., burn_in=True),
    # sampling with a surrogate that keeps improving
    Stage(algorithm="DAMH",
          proposal=Hamiltonian(step_size=0.01, integrator="dimension_robust", mass=1.0,
                               integration_time=1.5708, integration_time_jitter=0.5),
          subchain_length=1, surrogate_model_updates=True, send_snapshots_to_collector=True,
          installation=RandomisedInstallation(n_lambda=10, a_lambda=1.0),
          exact_step_probability=0.05, exact_step_proposal="prior",
          time_limit=...),
]

run = problem.run_sampling(conf, stages, surrogate_updater=updater,
                           surrogate_restart=...,            # as in the run so far
                           surrogate_test_data=test)         # a held-out set, see below
```

| Setting | Recommendation | Why |
|---|---|---|
| `evaluator_transfer` | `"file"` | With `"mpi"` a chain received one version in 10 minutes (every 160 iterations); with `"file"` one at every iteration. In the synthetic test the DAMH acceptance was 0.80 against 0.41. |
| `surrogate_error_model` | leave `False` in every stage | The collector then does not evaluate all snapshots after every training. One stage with `True` switches that back on for the whole run. |
| `surrogate_test_data` | give a held-out set of a few hundred points near the posterior (for example draws from N(u_fit, C0)) | It is what `surrogate_quality_test.csv` and the two error columns of `surrogate_quality.csv` are computed from; it costs milliseconds per version. |
| MH proposal | `RandomWalk(scale=C0, adaptive=True, adapt_shape=False)` | The Laplace shape is kept and only the step is tuned. With `adapt_shape=True` the run is stable too, but in the test the learned shape made the steps about 6 % shorter. Use `True` only if the matrix from the fit is not trusted. |
| Start of the chains | draws from N(u_fit, C0), not all chains at the fit | Chains that start at one point make R-hat uninformative at the beginning. |
| `time_limit` | on every stage | No stage ends on its own if the model stalls or nearly every proposal is pre-rejected (the stall guard is not implemented). |
| Stage length | several stages of an hour or two rather than one long one | Each finished stage is a restart point (`SamplingRun.load(...).continue_sampling`). |
| Hamiltonian, installation, prior step | as in the run so far | Tested in this combination. The prior step was never accepted in the test (0 of 161); it costs about 5 % of the evaluations and is what the guarantee for the adaptive stage rests on. A final stage with `surrogate_model_updates=False` needs neither it nor the installation rule. |

Length of the MH stage: after 136 iterations per chain the acceptance was still 0.12–0.21; over 4 170 iterations it
stayed at the target 0.234. A few hundred iterations per chain are a reasonable minimum if the stage is to tune the
step; with a restored surrogate it can also be shortened, since its samples are burn-in anyway.

## 3. The model wrapper

The library has no time limit per evaluation and passes a non-finite result with a valid tag on to the collector
(`10_manual_review_notes.md` item 27). The wrapper should therefore:

- catch every exception of the solve and return a negative tag (the proposal is then rejected and not used for
  training);
- return a negative tag when any observation is not finite;
- enforce its own time limit on the solve and treat a timeout as a failure;
- return exactly `no_observations` values (the shape is checked only at the first evaluation of a stage).

## 4. What the synthetic test of this layout gave

Same sizes and settings, `tanh(A u)` with a 2.2 s sleep in place of the model, 5 minutes MH + 10 minutes DAMH, one
run per mode (item 30):

| | `"file"` | `"mpi"` |
|---|---|---|
| versions received per chain in the DAMH stage | 267 | 1 |
| outer iterations between receipts (median) | 1 | 160 |
| installations per chain (median) | 45 | 1 |
| DAMH acceptance (min / median / max over chains) | 0.77 / 0.80 / 0.84 | 0.13 / 0.41 / 0.61 |
| exact evaluations per second, all chains | 5.4 | 5.4 |
| versions published by the collector in 15 minutes | 15 827 | 15 770 |

These numbers say that the mechanics work at this size. They say nothing about the posterior of the real model.

## 5. What to check in the pilot and during the run

| Check | Where | Expected |
|---|---|---|
| A chain receives a version at (nearly) every outer iteration | `sampling_output/versions/<stage>/rank*.csv`, or "installations: a/b versions received" in the stage's closing line | `b` close to the number of outer iterations; a handful would mean the hand-over is not working |
| The collector keeps up | number of rows of `surrogate_quality_test.csv` | several per second with the reported training settings |
| The surrogate improves | `rmse` in `surrogate_quality_test.csv` | falling, then flat |
| Acceptance | closing line of each stage | MH near 0.234 once tuned; DAMH as before or higher |
| Failed solves, non-finite or out-of-box proposals | closing line of each stage | none, or explained |
| Convergence | own computation from the samples | the report gives the mean ESS over parameters and an unsplit R-hat; with 137 parameters use the minimum ESS and a split R-hat |

In file mode `sampling_output/surrogate_evaluator.pkl` holds the newest surrogate during and after the run, also
after a kill; load it with `surrDAMH.modules.evaluator_transfer.load_evaluator_backup(output_dir)`. It is the
evaluator only: it cannot be trained further, and it does not replace the files `SurrogateRestart` needs.

## 6. File mode in a container

- The default directory (`<output_dir>/sampling_output/surrogate_versions`) is the tested one.
- `/dev/shm` keeps the files in memory. It was tested with the toy script only, not in a library run. At most
  (chains + 1) version files exist at a time, about 10 MB for this network; the container was started with
  `--shm-size=4g`, which is ample.
- If a chain reports that a version file "did not become visible", the directory is not shared by all ranks:
  set `evaluator_transfer_dir` to one that is, or go back to `evaluator_transfer="mpi"`.
- A run ended by `MPI_Abort` leaves an empty `surrogate_versions/run_*` directory; it can be deleted.

## 7. Not verified

- The real model: everything above was measured on synthetic forward maps.
- A cluster, more than one node, a network file system, OpenMPI.
- Correctness of the posterior in the production-like test (no reference was computed).
- Resuming after a killed job: `continue_sampling` resumes silently and keeps the partial stage in the lineage;
  check by hand which stages are complete.
- `SurrogateRestart` together with file mode in a run of this size (it passed in the MPI test suite with file mode
  forced; the production-like test used initial training data instead).

## 8. Left open in the library

Publish on demand, a cheaper error model for runs that use it, the MPI variant of the hand-over, counting accepted
moves in the shrinkage weight, carrying the shrinkage target to later stages, the stall guard and the per-evaluation
time limit: `42_*` Section 11 and `10_manual_review_notes.md` items 27 and 29.
