# 40 — Redesign of the paper's Section 8 (numerical experiments), 2026-11-10

Paper: `pdf_reports/adaptive_nn_ergodicity_paper/main.tex`. Earlier campaign: note 39,
`toy_examples/tmp_paper_experiments_2026-10-23/` (684 runs). New campaign:
`toy_examples/tmp_paper_section8_2026-11-10/`.

Author's request (2026-11-10): rework Section 8 for quality, not for reuse of the runs that
exist: each experiment must have a reason tied to the theory and an interpretable result;
redoing experiments is acceptable.

## 1. What was wrong with the first draft of Section 8

1. Organised by the campaign's phases (validity, prior step, training, averaged rule,
   implementation checks, evidence audit), not by questions a reader of the theory has.
2. "Diminishing adaptation matters" rested on U and U0, which differ from the guaranteed code
   in two ways at once (every network version installed; step size tuned at every step). On
   BA10 the second-stage acceptance is 0.998 in every code, so the surrogate is almost exact
   and the network updates are unlikely to cause the 9 % deficit; the text could not say what does.
3. "Continued training pays" was not attributed to a measured quantity: the reported test
   RMSE is on 256 prior samples and is 0.02 for the frozen network after S1 = 300 and after
   S1 = 3000, cases that differ fivefold in efficiency.
4. Two checks that Section 6 defers to Section 8 were never run: the installation schedule
   against efficiency (§6.4, "the surrogate changes most early"), and the guaranteed code
   against unrestricted adaptation after a short preliminary stage (the price of the guarantee
   where adaptation matters).
5. The two installation rules were never compared like for like (randomised: Hamiltonian
   sub-chain; averaged: pCN).
6. The default schedule (500, 0.75) of the guaranteed code has a finite-run deficit on BA10
   (−6 %, −3.0 SE at 20 000 evaluations) that faster-decaying schedules do not have: the paper
   tested a schedule it should not recommend.
7. Too many problem variants and caveats (P1-d, noise variants, BA30, LG toy, K = 1/10 cost
   runs with 3 replicates, d = 50/100 with tails too short), software checks (coin law,
   deferred-adaptation defect) and an audit subsection; internal code names (U clashes with
   the coin U_n).

## 2. Questions Section 8 should answer, and the experiment for each

| # | Question (statement of the paper) | Experiment | Problem | Data |
|---|---|---|---|---|
| E1 | Do the guaranteed samplers reproduce the posterior, and what do the two mechanisms cost when the preliminary network is already good? (Thm 5.1, Thm 6.11; §6.5(i)) | frozen, frozen + prior step, randomised + prior step, unrestricted + prior step, unrestricted; 10 replicates | P1 | old B1/A6 (+ B1 new for the recommended schedule) |
| E2 | Is diminishing adaptation needed in practice, and which adapted component causes the bias? (Def. 4.1, Prop. 6.2) | 2 × 2 factorial network {frozen, every version} × sub-chain parameters {frozen, continuous}, all with the prior step; then the randomised rule over schedules from "every version" to "frozen"; two budgets | BA10 (exact far-mode mass), P1 | old A6x/A6y/B8z + new A1, A2, B1 |
| E3 | Is the prior step needed in practice (convergence from any start and any network)? What is its acceptance, cost and benefit as a function of w? (Thm 5.1, Rem. 5.3(ii), §6.5(i)) | one-mode start with a network that knows one mode; acceptance against the noise level; cost against w at K = 5; mode mixing against w | BA10, P1 | old A8, B7z, B8/B8x/B8y (frozen + prior step only) + new C |
| E4 | Does adapting in the production stage pay against freezing, and what does the guarantee cost against unrestricted adaptation? How fast may the schedule decay? (§6.4, §6.5(ii)–(iii)) | frozen, unrestricted, randomised (three schedules) × preliminary budget S1 ∈ {300, 1000, 3000} | P1 | old B4/B4x/B1 + new B1, B2, B3 |
| E5 | Averaged installation: valid, and how does it compare with the randomised rule when both apply? (Thm 6.11(b)) | fixed pCN sub-chain after a short preliminary stage: frozen, randomised (two schedules), averaged, every version; 10 replicates | BA10 | new D (+ old B6c at S1 = 3000) |

Dropped from the paper: LG toy (the prior step's exactness is a theorem), BA30, P1-d
variants, K = 1/10 cost runs, coin-law and deferred-adaptation checks, the evidence-audit
subsection, wall-time comparisons for the 0.2 ms model (one remark at most).

Measures: (i) error of the production-stage posterior mean against the reference, over
replicates (valid under adaptation; primary for E1, E2, E4); far-mode mass against the exact
value on BA10; (ii) ESS per exact evaluation on the frozen tail (property of the final
kernel); (iii) second-stage acceptance as the interpretable link between network quality and
efficiency.

## 3. New runs (166), priority order

Common: 8 chains, w = 0.05, Hamiltonian K = 5, S0 = 1000, S1 = 3000, S2 = 20 000, S3 = 5000
unless stated.

| Phase | Problem | Runs | Purpose |
|---|---|---|---|
| A1 | BA10 | randomised (5000, 0.5) +5, (500, 1) +5 | all schedule points at 10 replicates (E2) |
| A2 | BA10 | "network only" × 10, "step size only" × 10 | factorial (E2) |
| D | BA10, pCN K = 5, S0 = 200, S1 = 300 | frozen + prior, randomised fixed-β (500, 0.75) and (10, 1), averaged (5, 0.8, 10), every version fixed-β; × 10 | E5 |
| B1 | P1 | randomised (50, 1) × 10, (10, 1) × 10; network only × 6; step size only × 6 | E1 with candidate schedules; factorial on P1 (E2) |
| B2 | P1, S1 = 300 | unrestricted × 6; randomised (50, 1) × 6, (10, 1) × 6 | E4 |
| C | P1, frozen + prior | w = 0.1 × 6, 0.2 × 6 | E3 (cost against w at K = 5) |
| B3 | P1, S1 = 1000 | frozen × 6, unrestricted × 6, randomised (500, 0.75) × 6, (10, 1) × 6 | E4 (third preliminary budget) |

Estimated 5–6 h at three concurrent runs (27 ranks).

## 4. Range-extension table (rule of 2026-10-23)

| Factor | Grid | Bounded? | Extension if the optimum / effect sits at an end |
|---|---|---|---|
| installation schedule | every version … (5000, 0.5), (500, 0.75), (500, 1), (50, 1), (10, 1) … frozen | yes, both ends included (λ ≡ 1 and λ ≡ 0) | if (10, 1) is still biased on BA10: add (3, 1); if (10, 1) loses efficiency on P1 at S1 = 300 while (50, 1) does not: add (25, 1) |
| w (cost, P1) | 0, 0.05, 0.1, 0.2 | monotone cost, no optimum sought | none |
| w (benefit, BA10) | 0.02 … 1 | yes (upper end w = 1 included) | none |
| preliminary budget S1 | 300, 1000, 3000 | parity reached at 3000 (old data) | if the gain at 300 is the largest and the paper needs the trend: add S1 = 100 |
| production budget (BA10 bias) | 20 000, 80 000 | no | if the unrestricted deficit changes between the two: add 320 000 |

## 5. Mechanism analysis of the existing data

`toy_examples/tmp_paper_section8_2026-11-10/analysis_existing/mechanisms.md` (Opus agent):
why the unrestricted code underestimates the far-mode mass on BA10; nature of the U/U0 bias
on P1; what makes the frozen code inefficient after S1 = 300; learning curve of the
guaranteed code. The analysis of the new runs is `analysis/mechanisms_new/mechanisms_new.md`;
results in §7.

## 6. Status

- 2026-11-10: design fixed, campaign set-up and mechanism analysis started.
- 2026-11-10/11: 166 runs (phases A1 A2 D B1 B2 C B3) and 48 extension runs (X1–X4, §7.6) done,
  0 failures in the end (five phase-C runs timed out during a machine-wide slowdown
  17:52–19:50 UTC on 2026-11-10 and were re-run unchanged; diagnosis in
  `analysis/C_timeouts/diagnosis.md`, no library defect). Section 8 rewritten around E1–E5;
  whole-paper consistency pass done (11 simple fixes applied, 30 items for the author in
  `pdf_reports/adaptive_nn_ergodicity_paper/AUTHOR_DECISIONS_2026-11-10.md`).

## 7. Results (2026-11-11)

All numbers: `toy_examples/tmp_paper_section8_2026-11-10/analysis/section8_tables.md`
(regenerated by `analysis/section8_commands.sh`), mechanism quantities in
`analysis/mechanisms_new/` (`mechanisms_new.md`, `m1_*.csv`, `m4_*.csv`). Number → source map of
the paper: `pdf_reports/adaptive_nn_ergodicity_paper/section8_number_sources.md`. Mean ± SE over
replicates (n = 10 unless stated). Paper names: F0 "frozen, no prior step" (control), F1 "frozen +
prior step", A-rand "randomised (n_λ, a_λ)", A-avg "averaged", U-net "network only", U-step "step
size only", U "unrestricted", U0 "unrestricted, no prior step".

### 7.1 E2: what causes the bias without diminishing adaptation (2 × 2 factorial, prior step on)

| sampler | BA10 far-mode mass (exact 0.1409) | P1 sd ratio of g_1 − 1 (%) |
|---|---|---|
| F1 (nothing adapts) | 0.1437 ± 0.0034 | −0.30 ± 0.27 |
| U-net (every network version) | 0.1449 ± 0.0040 | −0.44 ± 0.09 (n = 6) |
| U-step (step size every iteration) | 0.1312 ± 0.0024 | −1.98 ± 0.19 (n = 6) |
| U (both) | 0.1288 ± 0.0021 | −2.15 ± 0.14 |

Main effect of the step size −0.0143 ± 0.0031 (BA10), −1.69 ± 0.19 % (P1); of the network
−0.0006 ± 0.0031, −0.15 ± 0.19 %. The bias comes from the continuously tuned sub-chain step size,
not from installing every network version. The U deficit does not wane at 80 000 evaluations
(0.1286 ± 0.0020, n = 5).

### 7.2 E2: installation schedule against accuracy (BA10)

| schedule | installations/chain | far-mode mass, 20 000 | far-mode mass, 80 000 (n = 5) |
|---|---|---|---|
| (5000, 0.5) | 2517 | 0.1349 ± 0.0022 | – |
| (500, 0.75) | 1919 | 0.1329 ± 0.0027 | 0.1368 ± 0.0021 |
| (500, 1) | 1237 | 0.1360 ± 0.0033 | – |
| (50, 1) | 250 | 0.1385 ± 0.0027 | 0.1397 ± 0.0033 |
| (10, 1) | 67 | 0.1427 ± 0.0042 | 0.1411 ± 0.0029 |
| (3, 1) | 25 | 0.1407 ± 0.0020 | – |
| (1, 1) | 10 | 0.1364 ± 0.0036 | – |

The deficit shrinks as installations become rarer and is not resolved for n_λ ≤ 50 with a_λ = 1.
The step-size/mode coupling could not be checked for (3, 1) and (1, 1) (the step log has one row
per 10 dual-averaging updates; too few rows per chain).

### 7.3 E3: the prior step

- One-mode start (BA10): F0 0.022 ± 0.014 (7 of 10 replicates never reach the far mode), F1
  0.1442 ± 0.0028, A-rand 0.1421 ± 0.0030.
- Acceptance of the prior proposal on P1: 0 of about 1.6·10⁵ at noise sd 0.01; 0.058 at 0.1,
  0.640 at 0.3, 0.954 at 1.
- Cost against w (P1, frozen network, six common replicates): tail ESS/eval 0.379 ± 0.033 (w = 0),
  0.343 ± 0.018 (0.05), 0.328 ± 0.018 (0.1), 0.240 ± 0.025 (0.2); lazy-chain prediction 0.354,
  0.329, 0.281; paired differences −0.011 ± 0.033, −0.000 ± 0.035, −0.042 ± 0.026.
- Mode changes on BA10 are proportional to w (43.6 per 1000 iterations at w = 1).

### 7.4 E4: efficiency against the length of the preliminary stage (P1; n = 6, 10 at 3000)

Tail ESS per exact evaluation (efficiency of the final kernel):

| sampler | S1 = 300 | S1 = 1000 | S1 = 3000 |
|---|---|---|---|
| F0 | 0.085 ± 0.014 | 0.178 ± 0.025 | 0.406 ± 0.022 |
| F1 | – | – | 0.368 ± 0.019 |
| A-rand (500, 0.75) | 0.401 ± 0.011 | 0.394 ± 0.010 | 0.370 ± 0.012 |
| A-rand (50, 1) | 0.402 ± 0.015 | – | 0.351 ± 0.026 |
| A-rand (10, 1) | 0.431 ± 0.013 | 0.361 ± 0.019 | 0.381 ± 0.014 |
| A-rand (3, 1) | 0.413 ± 0.011 | – | – |
| A-rand (1, 1) | 0.390 ± 0.034 | – | – |
| U | 0.393 ± 0.024 | – | 0.346 ± 0.031 |
| U0 | 0.533 ± 0.014 | 0.471 ± 0.046 | 0.434 ± 0.033 |

- With the prior step, unrestricted adaptation (U) is no more efficient than the randomised rule:
  the gap to U0 comes with the prior step (lazy-chain factor 0.93 and a lower second-stage
  acceptance in the tail, 0.776 against 0.821), not with the installation rule.
- The tail uses the newest network the chain has received, so the tail ESS cannot show an
  installation lag. Production-stage second-stage acceptance at S1 = 300: 0.737, 0.736, 0.737 for
  (500, 0.75), (50, 1), (10, 1); 0.731 ± 0.008 for (3, 1); 0.701 ± 0.007 for (1, 1): the lag is
  visible only at about 8 installations per chain.
- Production-stage error (RMS mean offset, 10⁻³ reference sd) at S1 = 300: F0 10.8 ± 1.0;
  (500, 0.75) 4.43 ± 0.18; (50, 1) 7.0 ± 2.1; (10, 1) 5.65 ± 0.39; (3, 1) 6.04 ± 0.46; (1, 1)
  6.02 ± 0.30; U 6.22 ± 0.67; U0 6.30 ± 0.89.

### 7.5 E5: averaged against randomised installation (BA10, fixed pCN, S1 = 300)

All samplers unbiased; randomised, averaged and network-only reach tail ESS/eval 0.620–0.629
against 0.064 ± 0.019 for F1 (carried β ≈ 1: independent prior draws screened by the surrogate).

### 7.6 Range extensions carried out (rule of 2026-10-23)

| Factor | Why | Runs | Outcome |
|---|---|---|---|
| schedule, BA10 | (10, 1) best and at the grid end | X2: (3, 1), (1, 1) × 10 | no resolved deficit; (10, 1) now interior |
| schedule, P1 S1 = 300 | same | X1: (3, 1), (1, 1) × 6 | lag visible only at (1, 1) |
| budget, BA10 | deficit of (50, 1), (10, 1) at one budget only | X4: 80 000 × 5 each | −0.35 SE, +0.09 SE |
| U at S1 = 300 | separates prior step from installation rule | X3: × 6 | U = randomised; gap to U0 is the prior step |

Not extended: S1 below 300; production budget 320 000 for U (deficit unchanged between 20 000 and
80 000); (25, 1).

### 7.7 Library behaviour found while verifying Section 8 (see note 10, item 26)

- The Hamiltonian mass matrix is re-estimated at the start of every stage; a non-adaptive stage
  uses the carried step size unscaled, so F0, F1 and U-net run the production stage and the tail
  with the preliminary-stage step (about 0.08 against 0.25; about 20 instead of 6–8 leapfrog
  steps; sub-chain acceptance 0.99). This costs surrogate evaluations, not exact ones.
- The frozen tail starts from the newest network version received, which under the randomised
  rule may never have been installed in the production stage.

### 7.8 Open

- A stress experiment in which network adaptation itself could bias (the experiments show the
  need for diminishing adaptation through the step size only): proposed, not run.
- Section 8 is longer than the 6–8 page target; cut options are listed in the session report.

## 8. Independent review (2026-11-16) and follow-up (2026-11-18)

Referee report: `pdf_reports/adaptive_nn_ergodicity_paper/SECTION8_REVIEW_2026-11-16.md` (all recomputed
numbers match; five major findings M1–M5, ten moderate, fifteen minor). Its scripts and their output are
kept in `toy_examples/tmp_paper_section8_2026-11-10/analysis/review_2026-11-16/reviewer_scripts/`.

### 8.1 What was changed in the paper (two text passes, 2026-11-18)

- M1: the step size is tuned by dual averaging, restarted in each stage, the live iterate used; one
  update changes the log step by O(m^-1/2). "Step size only" and "unrestricted" are therefore not
  samplers with a non-vanishing gain. Table 1 now says "SUE; diminishing adaptation not established";
  Section 8.3 says that tuning at this rate still follows the chain's state in runs of feasible length
  and that the experiment supports "the rate matters", not "diminishing adaptation is needed".
- M2: the detectable effect is stated at 80 % power (0.015 in far-mode mass, 0.010 paired, 0.8 % in the
  sd of g_1); Sections 8.3 and 8.6 say that the network part of the theory is not exercised.
- M4: one-way analysis of variance over the seven schedules F = 1.24, p = 0.30, trend p = 0.08; the
  schedule (10, 1) is no longer a general recommendation but the value that met the segment criterion
  (late segments long against the slowest sojourn) on these two problems.
- M5: the bimodal problem is weakly informative (independence sampler from the prior: far-mass error
  0.0026, 0.092 effective samples per evaluation, against 0.0105 and 0.017 for frozen + prior step at
  w = 0.05); the failure without the prior step is attributed to the barrier, the network's coverage is
  not isolated. The referee's "most accurate sampler tested" is false (randomised (500, 0.75) at
  w = 0.6–0.8 and the pCN samplers are more accurate) and was not written.
- Smaller: Table 3 reports the two bimodal samplers without the prior step; Section 8.2(c) shortened,
  tau = 2.75 used consistently; "attributes" for the flux balance; reference Monte Carlo error
  0.0024–0.0031 stated; medians where one run sets a mean; Figure 2(b) label g_1; Figure 4(b) has (1, 1).
- Section 8 is now about 11.2 pages; cuts are the author's decision.

### 8.2 Runs R1, R2 (42 runs, diffusion problem, 6 replicates each; referee finding M3)

New samplers: randomised (10, 1) with the fixed carried step; network only without the prior step;
network only, step size only and frozen + prior step after a preliminary stage of 300. Tables:
`.../analysis/review_2026-11-16/efficiency/eff_tables.md` (+ `t_prior_frozen`, `t4_refresh_numbers`).
Frozen-tail effective sample size per exact evaluation, paired over replicates:

| comparison | after 300 | after 3000 |
|---|---|---|
| prior step, tuned step: unrestricted / unrestricted, no prior step | 0.74 (−0.139 ± 0.024) | 0.80 (−0.088 ± 0.049) |
| prior step, fixed step: network only / network only, no prior step | 0.79 (−0.117 ± 0.027) | 0.82 (−0.102 ± 0.017) |
| guaranteed / not, fixed step: randomised (10, 1) fixed / network only, no prior step | 0.76 (−0.134 ± 0.039) | 0.79 (−0.114 ± 0.019) |
| prior step, frozen network: frozen + prior step / frozen, no prior step | 0.99 (−0.001 ± 0.018) | 0.91 (−0.038 ± 0.023) |
| installation rule, fixed step: randomised (10, 1) fixed / network only | 0.96 (−0.017 ± 0.032) | 0.97 (−0.012 ± 0.014) |
| step policy, guaranteed: randomised (10, 1) fixed / tuned | 0.99 (−0.005 ± 0.031) | 1.13 (+0.052 ± 0.021) |
| step policy, no prior step: network only, no prior step / unrestricted, no prior step | 1.05 (+0.028 ± 0.023) | 1.36 (+0.146 ± 0.053) |

- The referee's objection (network only 0.453 above unrestricted, no prior step 0.434) compared
  samplers with different step policies. At equal policy the prior step costs 18–26 % of the tail
  efficiency; the installation rule costs at most a few per cent (production-stage second-stage
  acceptance lower by 0.006 ± 0.003).
- With a frozen network the price is 9 ± 6 % (lazy-chain prediction 7 %) and the second-stage acceptance
  is unchanged (+0.002 ± 0.003); where the network is trained in the production stage the tail
  second-stage acceptance is lower by 0.041–0.050 with the prior step, in all six pairs. This supports
  the hypothesis that the always rejected prior proposals in the training set cost accuracy near the
  posterior; training without them was not tried (item 29 of note 10).
- The fixed carried step (a third of the tuned one, sub-chain acceptance 0.99) is not less efficient per
  exact evaluation than the step tuned to 0.8 and needs about three times as many leapfrog steps; the
  fixed-step samplers received 1.4–1.9 times as many network versions, so the comparison is confounded
  with the amount of training.
- The production-stage error does not resolve the price of the prior step (ratios 0.94–1.02, SE 8–18 %).

### 8.3 Incident: library changed during the batch

Another session changed the collector in the same working tree at 10:22 on 2026-11-18 (note 10, item
28(h)); the runs started later published about three times as many versions. The 24 affected runs are
kept in `runs/_changed_collector_2026-11-18/` and were re-run with the library at commit 7072522
(`git archive`, first on `PYTHONPATH`). Same jobs and seeds, changed against committed collector
(`t3_collector_pairs_stdout.txt`, 15 runs with the network trained in the production stage, two of which
used the committed collector in both members): versions per stage 14 400 against 4 700, second-stage
acceptance +0.012 ± 0.003 (production) and +0.011 ± 0.002 (tail), tail efficiency +0.025 ± 0.019,
production-stage error −0.55 ± 0.32 ·10⁻³. Lesson: a campaign must import the library from an exported
copy, not from the working tree.

### 8.4 Not done (author's decisions)

Stress test of the network adaptation (M2); control with a faster decaying step-size gain (M1);
training without the prior proposals; a barrier with informative data (M5); re-running the two
first-series cells of the factorials in one series (Mo1); a designed fixed step (target acceptance
above 0.8, rescaled to the stage's mass matrix); cuts of Section 8.
