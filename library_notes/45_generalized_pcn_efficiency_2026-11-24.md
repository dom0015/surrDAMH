# Generalized pCN: efficiency study against the Laplace random walk and plain pCN

Written 2026-11-24. This study ran `surrDAMH.proposals.PCN(reference_cov=Σ)` (generalized pCN, gpCN, Rudolf & Sprungk
2018; item 31 of `10_manual_review_notes.md`) against `RandomWalk(scale=Σ, adapt_shape=False)` (the RW-Laplace that
note 43 recommends for the 137-parameter production run), plain adaptive pCN and a fully adaptive random walk. It
used plain MH on cheap analytic likelihoods with d = 137 (and d = 30). There were 757 finished runs, 80 minutes of
wall-clock time on 30 processes, and no library change.

Raw outputs are in `out_gpcn_efficiency_2026-11-24/`:
- `results/<tag>.json`: the metrics of one run;
- `results/<tag>_thin.npz`: the thinned chain;
- `metrics.csv`: all runs in one table;
- `tables.md`: every table of this note, generated;
- `campaign_log.txt`: the run log.

The scripts are in `tmp_gpcn_efficiency_2026-11-24/` and the figures in `tmp_gpcn_efficiency_2026-11-24/figures/`.

## 1. Result

**Yes, for the production-like case: use the generalized pCN with the same Gauss–Newton/Laplace covariance in place
of the Laplace random walk.** Plain pCN is not a contender. With the same Σ, gpCN produced as many or more effective
samples per likelihood evaluation in every case where both samplers were measurable. The gain grows like d / r,
where r is the number of data-informed directions. When the reference covariance is wrong in the "too wide"
direction, both proposals lose about equally.

**Headline: ESS per iteration of the frozen production stage, minimum over the d eigen-directions of the exact
posterior covariance.** The table gives the ratio of the medians over seeds and, in brackets, the most pessimistic
and most optimistic cross-seed ratio (min/max … max/min). The values are from `tables.md`, section "Headline
ratios", and from section D.

| problem | d | r | gpCN(0.234) / RW-Laplace | gpCN(0.234) / plain pCN | gpCN(0.234) / best fixed β | d / r |
|---|---|---|---|---|---|---|
| linear, exact Σ | 137 | 5 | **42** [39, 46] | > 1000 (pCN ESS < 50, not reliably estimable) | 1.0 [0.99, 1.1] | 27 |
| linear, exact Σ | 137 | 20 | **11** [9.3, 12] | ~400 (pCN not reliably estimable) | 1.0 [0.95, 1.2] | 6.9 |
| linear, exact Σ | 137 | 60 | **2.9** [2.3, 3.5] | ~130 (pCN not reliably estimable) | 1.1 [0.82, 1.2] | 2.3 |
| linear, exact Σ | 137 | 137 | **1.1** [0.86, 1.2] (no difference) | ~40 (pCN not reliably estimable) | 1.0 [0.81, 1.3] | 1 |
| linear, exact Σ | 30 | 5 | 6.6 [6.1, 7.2] | > 1000 (pCN not reliably estimable) | 1.0 [0.96, 1.1] | 6 |
| linear, exact Σ | 30 | 30 | 1.0 [0.98, 1.1] (no difference) | ~200 (pCN not reliably estimable) | 1.0 [0.92, 1.1] | 1 |
| tanh map, Laplace Σ at the MAP (non-Gaussian) | 137 | 46 Laplace eigenvalues < 0.9 | **6.3** [4.8, 7.9] | not reliably estimable | 1.06 | 3.0 |

What the table and the later sections show:

- **When gpCN wins and why.** gpCN keeps the prior (it is reversible with respect to N(0, I)), so only the likelihood
  enters the acceptance. In the strongly informed directions it behaves like a random walk with covariance β²Σ.
  Its step is therefore limited by the r informed directions only: the adapted β ≈ 2.38/√r (0.55 at r = 20, 0.32 at
  r = 60, 0.21 at r = 137). The Laplace random walk is limited by all d directions (s ≈ 2.38/√d = 0.20). In the
  prior-dominated directions gpCN additionally makes near-independent prior draws.
- **How the gain scales.** The expected gain is about d / r. The measured gain matches that or is a little larger
  (at r = 5 it is 42 against 27). At r = d there is no difference. The fully adaptive random walk and plain pCN at
  d = 137 gave a production-stage ESS below 50 in 200 000 iterations in every case (§5.1, §5.6).
- **Effect of an inexact Σ (§5.4).**
  - Too narrow (eigenvalues × 0.25): gpCN loses nothing, because β moves up to compensate. RW-Laplace loses 3.5×,
    since a single scale cannot fix the wrong shape.
  - Too wide (× 4), randomly mis-scaled (× 3^N(0,1)), or rotated by about 0.05 rad: both lose 2–12×, and gpCN keeps
    a 1.6–5× lead.
  - Rotated by 0.2 rad, or truncated to the leading half or quarter of the informed directions: both collapse to
    ESS < 50.
  - In no measured case was gpCN significantly worse than RW-Laplace with the same Σ.
- **Adaptation target (§5.3).** Keep the default 0.234. It reached 1.04 (median over 10 cases) of the best fixed-β
  ESS, worst case 0.84. Target 0.15 was equivalent: 0.99, worst case 0.90, a difference within the seed spread.
  Target 0.35 gave 0.94 (worst 0.42), 0.5 gave 0.69 (worst 0.46), and the extension 0.10 gave 0.92 (worst 0.76). When
  the target cannot be reached (r ≤ 5), β runs to 1. This is harmless here: β = 1 is the optimum of the fixed grid
  there, and a reference covariance scaled up to allow an effectively larger step does not help (§5.2, extension E1).

**Recommendation for the 137-parameter run.** Replace the warm-up and production proposal
`RandomWalk(scale=C0, adaptive=True, adapt_shape=False)` by `PCN(reference_cov=C0)` with the default target 0.234.
`C0` is the full Gauss–Newton covariance in internal coordinates, `inv(I + JᵀΓ⁻¹J)`; its eigenvalues are
automatically in (0, 1]. Do not use a low-rank truncation that drops informed directions. The expected gain is
several-fold (6× on the tanh analogue with 46 informed directions), but it is **not verified** for the short warm-up
of the production run or for DAMH sub-chains (§2).

## 2. Unverified items and limitations

1. **MH on the exact likelihood only.** In DAMH the proposal drives the sub-chain on the surrogate posterior, which
   is the same efficiency question for the sub-chain. The outer acceptance, the cost of the surrogate and the
   surrogate error were not studied. No surrogate experiment was run.
2. **Long warm-up.** Every warm-up was 50 000 iterations. The production run of note 43 has a few hundred exact
   iterations per chain before the DAMH stage. How fast β adapts in that budget was not measured. As an observation
   only (not tested as a start value): the adapted β agreed with `min(1, 2.38/√r)` to within 5 %, where r is the
   number of eigenvalues of Σ below 0.5. This held for r = 20, 60 and 137 at d = 137, and for the tanh problem with
   r = 38 (0.39 against 0.40). At d = 30, r = 30 the agreement was 7 % (0.43 against 0.47).
3. **One chain per run, 3–4 seeds.** Differences inside the seed range are not called significant.
4. **ESS estimator.** I used `emcee.autocorr.integrated_time(c=5, tol=50, quiet=True)` per series. This is the
   estimator of `surrDAMH.post_processing.statistics.Autocorrelation.calculate_autocorr_time`, called on the
   decompressed production chain directly rather than through `Samples`, because the run's sample files were
   deleted after evaluation. ESS = N / τ. "Not reliably estimable" (n.e.) means a median absolute ESS below 50. A run
   with fewer than 20 accepted moves in the production stage is counted as ESS = 0: emcee returns a meaningless τ
   for a constant series.
5. **Problem 3 has no exact posterior.** Correctness there is only a cross-check between samplers (§5.5). The
   Laplace approximation is off by up to about 40 % in variance in some eigen-direction, which is the point of the
   problem.
6. **Synthetic Σ errors.** Only one real Laplace error (problem 3) was tested. The low-rank truncation was tested
   only in a severe form: it dropped informed directions with posterior variance 0.009–0.5 (trunc r/2) or
   0.0009–0.5 (trunc r/4). A truncation that drops only weakly informed directions (c > 0.5) was not tested.
7. **r < 5 was not run.** There the cap β ≤ 1 binds. On the 2-D unit-test problems acceptance stayed at about 0.54
   (item 31), and the efficiency loss from the cap is unmeasured.
8. **Cost model.** ESS per iteration counts one likelihood evaluation per iteration for every proposal. That is
   right for an expensive model, but the proposals' own costs differ (§6, frozen random walk).
9. **Cuts.** Made at 13:05 because the first 132 runs took about 6× longer than measured on an idle machine (30
   processes on 16 physical cores). The 30 runs in flight were killed, their partial outputs deleted, and they were
   re-run. The cuts:
   - fixed-β grids of groups A, B and D: seeds 1–3 instead of 1–4;
   - group C gpCN runs: 3 seeds instead of 4 and 100 000 instead of 200 000 production iterations (the RW-Laplace
     runs of group C had already finished with 4 seeds × 200 000);
   - fixed-β grid of group C: only 4 of the 8 Σ variants (scale0.25, scale4, rot0.05, trunc5) and only at r = 20;
   - group D (problem 3): 3 seeds and 100 000 production iterations.

   Nothing else was cut. d = 30 ran in full.

## 3. Plan

### 3.1 Groups

| group | problem | configurations | seeds | production iterations |
|---|---|---|---|---|
| A | linear-Gaussian, d = 137, r ∈ {5, 20, 60, 137}, exact Σ | RW-Laplace, adaptive RW, plain pCN, gpCN with targets {0.15, 0.234, 0.35, 0.5}, gpCN with fixed β ∈ {0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1} | 4 (β grid 3) | 200 000 |
| B | same, d = 30, r ∈ {5, 30} | as A | 4 (β grid 3) | 200 000 |
| C | d = 137, r ∈ {20, 60}, 8 wrong Σ (§4.2) | RW-Laplace (4 seeds, 200 000); gpCN with 4 targets; fixed β grid for 4 variants at r = 20 | 3 | 100 000 |
| D | tanh map, d = 137 (§4.1) | as A | 3 | 100 000 |
| E1 | extension: r = 5, Σ × 2 and × 4 (clipped to 1), d = 137 and 30 | gpCN(0.234), gpCN β = 1 | 3 | 200 000 |
| E2 | extension: target 0.10 for linear r = 20 and r = 60 (exact Σ), r = 20 scale0.25 / rot0.05 / jitter3, and tanh | gpCN(0.10) | 3 | 200 000 (exact) / 100 000 |
| E3 | extension: trunc5 (r = 20), β ∈ {0.01, 0.02} | gpCN fixed β | 3 | 100 000 |

### 3.2 Range-extension table

The author's standing rule: an optimum on a grid boundary is followed by an extension.

| parameter | initial grid | optimum at a boundary? | extension | what was done and found |
|---|---|---|---|---|
| fixed β (exact Σ) | 0.05 … 1 (8 values) | r = 5 (d = 137 and 30): yes, at β = 1, which is a HARD bound of the spec. All other cases interior (0.2–0.6). | allow a larger effective step | E1: Σ scaled × 2 and × 4 (eigenvalues clipped to 1). No gain: d = 137 β = 1 gives 6.0e-2 (× 2) and 4.0e-2 (× 4) against 6.6e-2 (exact); adaptive 6.5e-2 and 2.8e-2 against 6.6e-2. The cap is not binding at r = 5. |
| fixed β (inexact Σ) | 0.05 … 1 | trunc5: yes, at 0.05 | β ∈ {0.01, 0.02} | E3: lower ESS (7.0 and 7.8 against 9.1 at 0.05; all below 50, n.e.). The optimum stays at 0.05; the sampler fails at every β. |
| target rate | 0.15, 0.234, 0.35, 0.5 | best at 0.15 for r = 20 scale0.25 (1.10, within spread of 0.234's 1.07) and rot0.05 (1.18 against 0.84 for 0.234); 0.5 never best | target 0.10 | E2: 0.10 lower than or equal to 0.15 everywhere (rot0.05 1.00, scale0.25 1.10, exact r = 20 0.76, r = 60 0.92, tanh 0.82). The optimum is not below 0.15. |
| r / d | 5, 20, 60, 137 of 137 | gain largest at the smallest r | r < 5 | not done (§2 item 7). Expected larger gain until β = 1 binds. |
| Σ errors | × 0.25, × 4, × 3^N(0,1), rotations 0.01/0.05/0.2 rad, truncation r/2, r/4 | the mildest truncation and the largest rotation already make both samplers fail | milder truncation | not done (§2 item 6) |

## 4. Setup

### 4.1 Problems

All problems have a standard normal internal prior (`PriorIndependentComponents` of `NormalComponent(0, 1)`, so
internal = physical coordinates). The default box `prior_bound=8` is never reached.

**Problem 1 (linear-Gaussian, `common.linear_problem`).** Posterior covariance `Σ = Q diag(c) Qᵀ` with a random
orthogonal Q, so every parameter mixes informed and uninformed directions. The r informed eigenvalues are log-spaced
in [1e-4, 0.5]; the others are 1. The forward map is `A = diag(√(1/c − 1)) Q_rᵀ` with r observations and noise
N(0, 1). The data come from `x_true ~ prior`, so the posterior mean is shifted by a realistic amount (from
`tables.md`, "Problems"):

| d | r | shift of the posterior mean in informed directions, in posterior sds: median / max |
|---|---|---|
| 137 | 5 / 20 / 60 / 137 | 7.9 / 33; 5.7 / 68; 7.5 / 169; 6.6 / 134 |
| 30 | 5 / 30 | 3.6 / 58; 8.1 / 78 |

**Problem 3 (`common.tanh_problem`).** The model is `y = tanh(A x + b) + ε` with d = 137, 60 observations and noise
sd 0.05. A has singular values log-spaced in [0.02, 4] on 60 random directions; the offsets b ~ 0.3 N(0, 1). The MAP
was found with L-BFGS-B (gradient norm 4e-6), and the Laplace covariance at the MAP is the Gauss–Newton
`inv(I + JᵀJ/σ²)`. Its eigenvalues are 3.3e-4 … 1: 38 below 0.5, 46 below 0.9, 79 equal to 1. The nonlinearity is
saturation: |A x_MAP + b| reaches 3.3, and `1 − tanh²` ranges from 0.006 to 0.96. This problem is shaped like the
synthetic production-like test of item 30 (tanh of a linear map, d = 137). No existing toy problem in
`toy_examples/` has d ≈ 137 with a known Laplace structure, so I wrote a new one.

### 4.2 Σ variants (problem 2, `common.sigma_variant`)

Σ is given to both gpCN and RW-Laplace. Only the r informed eigenvalues c are changed unless stated otherwise.

| variant | definition | whitened spread at r = 20 (eigenvalues of Σ_true^-½ Σ Σ_true^-½) |
|---|---|---|
| scale0.25 / scale4 | c × 0.25 / × 4, clipped to 1 | 0.25 … 1 / 1 … 4 |
| jitter3 | c × exp(ln 3 · N(0, 1)) per direction, clipped to 1 | 0.16 … 5.5 |
| rot0.01 / 0.05 / 0.2 | eigenvectors rotated by `expm(θ S)`, S random skew-symmetric with ‖S v‖ ≈ 1 | 0.41 … 2.5 / 0.042 … 24 / 0.0029 … 340 |
| trunc r/2, trunc r/4 | low-rank Laplace: only the r/2 (r/4) most informed directions kept, the rest set to 1 | 1 … 113 / 1 … 1060 |

### 4.3 Runner and stages

The study ran from an exported copy of the working tree, taken at 12:23 (HEAD `8de4237` plus the uncommitted
changes, including the generalized pCN). The copy is `tmp_gpcn_efficiency_2026-11-24/lib/surrDAMH/`, and
`lib_md5_at_export.txt` holds the MD5 of every `.py` file. `common.py` asserts that `surrDAMH.__file__` is the copy.

Each configuration is one chain of `Problem.run_sampling_local` with two MH stages:

1. a warm-up of 50 000 iterations, `burn_in=True`;
2. a FROZEN production stage on which everything is measured.

| name | warm-up spec | production spec |
|---|---|---|
| plain pCN | `PCN(target_rate=0.234)` | `PCN(adaptive=False)` |
| gpCN t=… | `PCN(reference_cov=Σ, target_rate=t)` | `PCN(reference_cov=Σ, adaptive=False)`: takes the carried `beta_generalized` (same array, same fingerprint) |
| gpCN β=… | `PCN(beta=β, reference_cov=Σ)` | the same |
| RW-Laplace | `RandomWalk(scale=Σ, adaptive=True, adapt_shape=False, target_rate=0.234)` | `RandomWalk(adaptive=False)`: the carried covariance |
| adaptive RW | `RandomWalk(target_rate=0.234)` (shape learnt, starting from 2.38²/d · I) | `RandomWalk(adaptive=False)` |

The start is a draw from the exact posterior (problems 1/2) or from N(MAP, Σ_Laplace) (problem 3).
`Configuration(seed_offset=100 000 · seed)`. In the 475 adaptive runs the frozen stage's acceptance differs from
the warm-up's by at most 0.016 (median 0.003), so the carried step was used.

**Commands** (from `/workspaces/surrDAMH/tmp_gpcn_efficiency_2026-11-24`):

```bash
export PYTHONPATH=$PWD/lib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/dolfinx-env/bin/python campaign.py A B C D       # 30 worker processes (nproc - 2)
/dolfinx-env/bin/python campaign.py E1            # extensions; STUDY_WORKERS=n overrides the pool size
/dolfinx-env/bin/python campaign.py E2            # E2 + E3
/dolfinx-env/bin/python analyse.py                # tables.md, metrics.csv, figures/*.png
/dolfinx-env/bin/python crosscheck_tanh.py        # §5.5
/dolfinx-env/bin/python perf_frozen_rw.py         # §6
```

**Metrics.** These are computed on the frozen stage by `run_one.py`:
- ESS per iteration as the minimum and median over the parameters;
- the minimum over all, informed and uninformed eigen-directions of the exact posterior covariance (problem 3: of the
  Laplace covariance, informed = eigenvalue < 0.9);
- the ESS of the log-likelihood;
- the acceptance rate and the tuned β or scale;
- for problem 1, z-scores of the mean and variance per eigen-direction against the exact posterior, in units of the
  Monte Carlo standard error (MCSE): sd/√ESS for the mean, and sd of the squared deviation/√ESS of that series for
  the variance.

**Disk.** The library's sample CSVs were deleted after each run's metrics had been computed. Each run keeps its
manifest, carry-over, adaptation statistics and notes (`runs/`, 453 MB) plus a thinned (≤ 1000 rows) float32 copy of
the chain in eigen-coordinates (`results/`, 315 MB). The total is 768 MB. While the campaign ran, the transient CSVs
peaked at about 7 GB.

## 5. Results

### 5.1 Exact Σ, ESS per iteration (`tables.md` §A/B)

Figure `../tmp_gpcn_efficiency_2026-11-24/figures/fig1_ess_vs_r.png`. Values are medians over seeds; ranges are in
`tables.md`; n.e. = not reliably estimable.

| d = 137, min over all eigen-directions | r = 5 | r = 20 | r = 60 | r = 137 |
|---|---|---|---|---|
| RW-Laplace | 1.55e-3 | 1.37e-3 | 1.53e-3 | 1.55e-3 |
| adaptive RW | n.e. (ESS 11) | n.e. (8) | n.e. (8) | n.e. (8) |
| plain pCN | n.e. (9) | n.e. (7) | n.e. (7) | n.e. (7) |
| gpCN t=0.234 | 6.70e-2 | 1.46e-2 | 4.41e-3 | 1.64e-3 |
| gpCN best fixed β | 6.56e-2 (β = 1) | 1.39e-2 (0.6) | 4.11e-3 (0.3) | 1.57e-3 (0.2) |

| d = 137, gpCN(0.234) vs RW-Laplace by subset (medians) | r = 5 | r = 20 | r = 60 | r = 137 |
|---|---|---|---|---|
| informed, min | 6.6e-2 vs 2.0e-3 | 1.5e-2 vs 1.8e-3 | 4.4e-3 vs 1.6e-3 | 1.6e-3 vs 1.6e-3 |
| uninformed, min | 2.0e-1 vs 1.6e-3 | 1.6e-2 vs 1.4e-3 | 4.7e-3 vs 1.7e-3 | – |
| parameters, median | 2.1e-1 vs 2.5e-3 | 1.9e-2 vs 2.5e-3 | 6.3e-3 vs 2.5e-3 | 2.7e-3 vs 2.4e-3 |
| log-likelihood | 6.8e-2 vs 5.0e-3 | 1.2e-2 vs 3.1e-3 | 4.9e-3 vs 3.0e-3 | 1.8e-3 vs 2.1e-3 |

At d = 30 (min over all eigen-directions):

| proposal | r = 5 | r = 30 |
|---|---|---|
| RW-Laplace | 8.9e-3 | 9.7e-3 |
| adaptive RW | 5.8e-3 | 6.7e-3 |
| gpCN(0.234) | 5.9e-2 | 1.0e-2 |

Plain pCN at d = 30 was n.e. in both cases.

### 5.2 Fixed β and where adaptation lands (`tables.md` "Fixed-β grid", "Tuned step")

Figure `../tmp_gpcn_efficiency_2026-11-24/figures/fig2_ess_vs_beta.png`. Each cell is ESS per iteration (min over
eigen-directions, median over 3 seeds) / acceptance. The adapted β is the median over 4 seeds.

| d = 137 | β = 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.8 | 1 | adapted β (0.234) |
|---|---|---|---|---|---|---|---|---|
| r = 5 | 1.3e-3 / 0.92 | 6.7e-3 / 0.85 | 1.5e-2 / 0.77 | 2.9e-2 / 0.67 | 4.2e-2 / 0.57 | 5.8e-2 / 0.46 | **6.6e-2** / 0.36 | 1.00 (acc. 0.36, target not reachable) |
| r = 20 | 1.2e-3 / 0.83 | 5.0e-3 / 0.66 | 9.3e-3 / 0.51 | 1.3e-2 / 0.33 | **1.4e-2** / 0.19 | 9.7e-3 / 0.09 | 5.2e-3 / 0.04 | 0.552 |
| r = 60 | 9.8e-4 / 0.71 | 3.1e-3 / 0.46 | **4.1e-3** / 0.27 | 3.4e-3 / 0.10 | 1.5e-3 / 0.03 | n.e. | n.e. | 0.322 |
| r = 137 | 8.2e-4 / 0.57 | **1.6e-3** / 0.26 | 1.2e-3 / 0.09 | n.e. | n.e. | n.e. | stuck (acc. 0.00) | 0.211 |
| tanh | 8.6e-4 / 0.76 | 2.7e-3 / 0.54 | 5.0e-3 / 0.36 | **6.0e-3** / 0.18 | 4.1e-3 / 0.07 | 1.3e-3 / 0.02 | 2.2e-4 / 0.00 | 0.396 |

The ESS-optimal acceptance of the fixed grid lies between 0.18 and 0.36. Plain pCN tuned itself to β = 0.036, 0.016,
0.009 and 0.006 for r = 5, 20, 60 and 137, which is the step the narrowest direction (posterior sd 0.01) allows.

### 5.3 Adaptation target (`tables.md` "Target rate")

The table gives the ESS per iteration of the adaptive run divided by that of the best fixed β (medians). trunc5 is
excluded because even its best fixed β has ESS < 50.

| case | best fixed β | t = 0.10 (E2) | 0.15 | 0.234 | 0.35 | 0.5 |
|---|---|---|---|---|---|---|
| d = 137, r = 5 | 1 | – | 1.00 | 1.00 | 0.98 | 0.77 |
| d = 137, r = 20 | 0.6 | 0.76 | 0.90 | 1.05 | 0.95 | 0.70 |
| d = 137, r = 60 | 0.3 | 0.92 | 0.95 | 1.07 | 0.97 | 0.70 |
| d = 137, r = 137 | 0.2 | – | 1.00 | 1.05 | 0.88 | 0.63 |
| d = 30, r = 5 | 1 | – | 0.99 | 1.03 | 1.02 | 0.80 |
| d = 30, r = 30 | 0.45 | – | 0.96 | 1.00 | 0.93 | 0.68 |
| r = 20, scale0.25 | 0.8 | 1.10 | 1.10 | 1.07 | 1.00 | 0.73 |
| r = 20, scale4 | 0.3 | – | 0.90 | 0.93 | 0.79 | 0.55 |
| r = 20, rot0.05 | 0.45 | 1.00 | 1.18 | 0.84 | 0.42 | 0.46 |
| tanh | 0.45 | 0.82 | 1.03 | 1.06 | 0.94 | 0.67 |
| **median** | | 0.92 | **0.99** | **1.04** | 0.94 | 0.69 |
| **worst** | | 0.76 | 0.90 | 0.84 | 0.42 | 0.46 |

Values above 1 mean the adapted β fell between grid points and beat the coarse grid. Targets 0.15 and 0.234 are
indistinguishable within the seed spread. 0.35 and above lose, clearly so with a rotated Σ.

### 5.4 Inexact Σ (`tables.md` §C)

Figure `../tmp_gpcn_efficiency_2026-11-24/figures/fig3_sigma_errors.png`. The table gives ESS per iteration (min over
eigen-directions, median). gpCN used 3 seeds × 100 000 iterations, RW-Laplace 4 seeds × 200 000.

| Σ variant | r = 20: RW-Laplace | r = 20: gpCN(0.234) | r = 20: ratio | r = 20: β | r = 60: RW-Laplace | r = 60: gpCN(0.234) | r = 60: ratio |
|---|---|---|---|---|---|---|---|
| exact | 1.4e-3 | 1.5e-2 | 11 [9.3, 12] | 0.55 | 1.5e-3 | 4.4e-3 | 2.9 [2.3, 3.5] |
| scale0.25 | 3.9e-4 | 1.3e-2 | **35** [26, 44] | 1.00 | 4.9e-4 | 3.9e-3 | **8.0** [7.2, 10] |
| scale4 | 8.7e-4 | 2.7e-3 | 3.1 [2.5, 3.7] | 0.28 | 4.4e-4 | 7.3e-4 (one seed < 50) | 1.6 [0.53, 1.8] |
| jitter3 | 3.8e-4 | 2.0e-3 | 5.2 [4.5, 7.4] | 0.46 | n.e. (46) | n.e. (24) | could not check |
| rot0.01 | 1.3e-3 | 1.1e-2 | 8.5 [7.7, 10] | 0.52 | 1.3e-3 | 3.4e-3 | 2.6 [2.1, 3.5] |
| rot0.05 | 4.7e-4 | 1.2e-3 | 2.6 [1.4, 3.5] | 0.29 | n.e. (46) | n.e. (42) | could not check |
| rot0.2 | n.e. (16) | n.e. (12) | could not check | 0.09 | n.e. (10) | n.e. (9) | could not check |
| trunc r/2 | 4.0e-4 | 5.2e-4 (one seed < 50) | 1.3 [1.0, 1.8] | 0.15 | n.e. (19) | n.e. (15) | could not check |
| trunc r/4 | n.e. (13) | n.e. (9) | could not check | 0.05 | n.e. (8) | n.e. (7) | could not check |

Reading the rows:
- **A too narrow Σ** costs gpCN nothing, because β rises to 1 and a step of β√(0.25 c) is still a full posterior sd
  at β = 1. It costs RW-Laplace 3.5×, because a single scale must serve both the shrunk informed directions and the
  unshrunk prior directions.
- **A too wide Σ** is the harmful direction for both. With clipping at 1, × 4 turns all directions with c ≥ 0.25 into
  plain prior directions.
- **Rotation** mixes the narrowest directions (variance 1e-4) with prior directions (variance 1). At 0.05 rad the
  reference variance along the narrowest direction is already 25× too large.
- **Truncation** of informed directions with variance ≥ 0.009 (trunc r/2) is equivalent to that.

The split into informed and uninformed directions (`tables.md`) shows that gpCN's advantage under a too narrow Σ
comes from the uninformed directions: at r = 20 their ESS per iteration is 1.3e-1 against 1.6e-3 for RW-Laplace.

### 5.5 Correctness

**Problem 1, exact Σ** (`tables.md` "Correctness"). The table gives the maximum over the 137 (30) eigen-directions
of |deviation|/MCSE, as the median over seeds (in brackets, the maximum over seeds). For 137 independent N(0, 1)
values the expected maximum is about 2.9.

| d = 137 | max z(mean), RW-Laplace | max z(mean), gpCN(0.234) | max z(var), RW-Laplace | max z(var), gpCN(0.234) |
|---|---|---|---|---|
| r = 5 | 2.73 (3.10) | 2.38 (2.89) | 3.12 (3.75) | 2.67 (3.15) |
| r = 20 | 2.82 (3.19) | 2.59 (3.06) | 2.85 (3.25) | 2.92 (3.25) |
| r = 60 | 2.91 (3.47) | 3.15 (3.62) | 3.08 (3.66) | 2.82 (3.62) |
| r = 137 | 3.00 (3.62) | 3.12 (4.16) | 3.32 (4.42) | 3.09 (3.48) |

Over all 449 problem-1/2 runs with ESS ≥ 50 (any proposal and Σ variant), the root-mean-square z is: for the mean,
1.01 (median), 1.09 (90 % quantile), 1.21 (99 %); for the variance, 1.01, 1.13, 1.30. No sampler shows a bias. For
the 119 fixed-β gpCN runs with exact Σ, the largest single z was 3.75 for the mean and 5.69 for the variance. This is
one direction in one run, compatible with the heavy tail of variance estimates at ESS ≈ 100.

**Problem 3** (`crosscheck_tanh.py`). The pooled gpCN runs (t = 0.234 and t = 0.15, 6 runs) were compared with the
pooled RW-Laplace runs (3 runs), per Laplace eigen-direction, using the difference over the combined MCSE. For the
mean: max |z| 3.44, rms 1.14. For the second moment (thinned chains with the full-chain τ): max |z| 3.21, rms 1.15.
The samplers agree. Against the Laplace approximation itself, both deviate by up to about 40 % in variance and by
z ≈ 8–16 in the mean.

### 5.6 Problem 3 and the adaptive random walk (`tables.md` §D and "Quality of the covariance")

| tanh, d = 137 | min all | min informed | min uninformed | median parameters | log-likelihood | acceptance | β / s |
|---|---|---|---|---|---|---|---|
| RW-Laplace | 1.01e-3 | 1.08e-3 | 1.11e-3 | 2.53e-3 | 2.77e-3 | 0.229 | 0.206 |
| adaptive RW | n.e. (9) | n.e. (13) | n.e. (9) | n.e. (25) | 1.82e-3 | 0.241 | – |
| plain pCN | n.e. (7) | n.e. (8) | n.e. (7) | n.e. (13) | 5.3e-4 | 0.230 | 0.022 |
| gpCN(0.234) | **6.34e-3** | 6.34e-3 | 6.88e-3 | 9.50e-3 | 6.49e-3 | 0.233 | 0.396 |
| gpCN(0.15) | 6.15e-3 | 6.15e-3 | 6.77e-3 | 9.03e-3 | 5.48e-3 | 0.150 | 0.479 |
| gpCN best fixed (β = 0.45) | 5.95e-3 | 5.95e-3 | 6.66e-3 | 9.38e-3 | 6.18e-3 | 0.175 | 0.45 |

**The fully adaptive random walk** learnt a poor shape in the 50 000-iteration warm-up at d = 137. The eigenvalues
of Σ_true^-½ C Σ_true^-½ spread over a factor of 4 800–14 000 (2 600 on the tanh problem); an ideal random walk has them all equal, at
2.38²/d = 0.041. This leaves a production-stage ESS of 8–11 in 200 000 iterations. At d = 30 the spread was 3–24 and
the walk worked (0.6–0.7× of RW-Laplace). This repeats note 15's "shape poor" finding at d = 137. It is a property of
learning a 137×137 covariance from a chain that has not mixed, not a defect of the shrinkage.

## 6. Library findings

No correctness bug was found. One performance problem:

**A frozen `RandomWalk` with a covariance matrix costs O(d³) per proposal.** `GaussRandomWalk._propose_sample_multivariate`
(`surrDAMH/modules/proposals.py:283`) calls `RandomState.multivariate_normal`, which runs an SVD of the covariance on
every draw. The adaptive class factorises once. On the idle machine (`perf_frozen_rw.py`, single thread):

| d | frozen `GaussRandomWalk` (matrix) | `GaussRandomWalk_adaptive` | generalized `PCN` |
|---|---|---|---|
| 30 | 55 µs | 2.1 µs | 10.8 µs |
| 137 | 707 µs | 4.4 µs | 13.0 µs |

Reproduce with:

```bash
cd /workspaces/surrDAMH/tmp_gpcn_efficiency_2026-11-24 && \
PYTHONPATH=$PWD/lib OMP_NUM_THREADS=1 /dolfinx-env/bin/python perf_frozen_rw.py
```

In this study it made every frozen random-walk run about 8× slower than a gpCN run (for example 42 s against 5 s for
60 000 iterations at d = 137). It does not affect the posterior. It matters wherever proposals are cheap compared
with the model, above all in a DAMH sub-chain on a fast surrogate with a frozen (pinned or carried) random-walk
covariance. A fix would draw `x + L z` with a Cholesky factor cached in `set_covariance`. That changes the random
stream of frozen random-walk stages, so it is a flagged behaviour change. Not fixed here.

Study-script issue (not library): for a stuck chain, emcee's τ of a constant series gives ESS = N. This was handled
in `analyse.py` (§2 item 4).

## 7. Interpretation

- **Scaling.** gpCN's acceptance is governed by the likelihood, that is by the r informed directions. It behaves like
  a random walk of dimension r with the right shape there, plus prior moves in the d − r others. RW-Laplace is a
  random walk of dimension d. The expected ESS ratio in informed directions is d/r, and in the uninformed directions
  much more (autocorrelation √(1 − β²) per accepted move instead of a step of 2.38/√d prior sds). Measured: 42, 11,
  2.9 and 1.1 for d/r = 27, 6.9, 2.3 and 1. At small r the measured ratio is somewhat above d/r: a random walk in 5
  dimensions is more efficient than the asymptotic 0.33/r, and gpCN's uninformed directions are almost independent
  draws (ESS per iteration 0.2).
- **When gpCN does not win.** When r ≈ d, both are equivalent. When Σ is badly wrong in the "too wide" sense, both
  fail. gpCN was never measurably worse than RW-Laplace with the same Σ.
- **Prior-mean centring (item 31(b)).** The posterior means were shifted by a median 6–8 (up to 169) posterior sds
  from the prior mean, and gpCN was unbiased and as efficient as the d/r argument predicts. The centring did not
  show a cost relative to RW-Laplace. It is, however, what makes gpCN a random walk in the narrow directions. A
  MAP-centred variant (a pCN reversible with respect to N(MAP, Σ), with the prior/reference correction in the
  acceptance, as in note 21 §8) could in principle do better when r ≈ d and the posterior is nearly Gaussian. Note 21
  found such near-independence proposals stick on a non-Gaussian posterior. Not tested here.
- **Target rate.** For random-walk-like behaviour in r dimensions, the classical optimum is 0.234. The measured
  ESS-optimal acceptance of the fixed grids was 0.18–0.36, and targets 0.15–0.234 reach the optimum. The default
  0.234, measured for plain pCN in note 16, therefore also suits the generalized variant. 0.15 is a little more
  robust to a rotated Σ (1.18 against 0.84 on rot0.05) but loses 10 % with an exact Σ at r = 20; the difference is
  not significant across the 10 cases.

## 8. Recommendation

1. **137-parameter production run (note 43).** Use `PCN(reference_cov=C0)` in the MH warm-up and as the DAMH stage
   proposal in place of `RandomWalk(scale=C0, adaptive=True, adapt_shape=False)`. C0 is the full Gauss–Newton
   covariance at the fit in internal coordinates. Keep the target at 0.234.
   - Check before the run: C0 symmetric, with eigenvalues in (0, 1]. `PCN` refuses anything else; the
     `inv(I + JᵀΓ⁻¹J)` form satisfies it.
   - Do not truncate C0 to a low rank that drops informed directions.
   - If C0 is uncertain, a too-narrow error is harmless for gpCN and a too-wide one is not. Do not inflate C0.
   - The gain is expected to be several-fold (6× on the tanh analogue). It is not verified for a warm-up of a few
     hundred iterations or in DAMH sub-chains. A pilot should compare the per-chain acceptance and the adapted β
     with `min(1, 2.38/√r)`, where r is the number of eigenvalues of C0 below 0.5.
2. **Default target rate.** Keep 0.234 for `PCN(reference_cov=...)`. No evidence for a change; 0.15 is equivalent,
   ≥ 0.35 is worse.
3. **Plain pCN.** Not for informative posteriors in high dimension (note 21 confirmed at d = 137: ESS < 50 in
   200 000 iterations whenever the narrowest posterior sd is 0.01).

## 9. Open questions

1. β adaptation within a production-size warm-up (a few hundred iterations), and whether to start from
   `min(1, 2.38/√r)` instead of 0.5.
2. gpCN as a DAMH sub-chain proposal on a trained surrogate, including the outer acceptance.
3. Milder low-rank truncations, dropping only c > 0.5, as a cheaper Laplace.
4. A MAP-centred generalized pCN for r ≈ d (needs a different acceptance ratio).
5. The frozen random walk's per-proposal SVD (§6): decide whether to switch to a cached Cholesky factor, which is a
   change of random stream.
