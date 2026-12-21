# Concepts

## The Bayesian inverse problem

SurrDAMH samples the posterior

    π(u) ∝ L(u) · p(u),        log L(u) = likelihood.logpdf(G(u)),

where `u` are the unknown parameters, `p` the prior, `G` the forward model (the `Solver`) and
`likelihood` a `Distribution` evaluated at the model output; `Normal(mean=y, sd=σ)` gives the
Gaussian noise model `N(y; G(u), σ²)`. Every `logpdf` is defined up to an additive constant,
which cancels in the acceptance ratios.

Each sampler process runs one Markov chain. The chains share the surrogate (the collector
trains it on the evaluations of all chains), and at the end of every stage their posterior
statistics and adapted proposal parameters are pooled and handed to the next stage (see
[`stages.md`](stages.md#posterior-statistics)). Otherwise they are independent.

## Internal and physical parameters

The chain, the proposals, the acceptance ratios and the prior's `rvs`/`logpdf`/`grad_logpdf`
work with *internal* parameters; `prior.transform` maps them to the *physical* parameters that
the solver receives and `samples/*.csv` contains (if `Configuration.transform_before_saving`,
the default).

- `Normal(mean, sd|cov)` as a prior: the internal prior is `N(0, I)`,
  `transform(z) = mean + L z` with `L Lᵀ = cov`.
- `PriorIndependentComponents`: the internal prior is `N(0, I)`, each component's `transform`
  maps a standard normal variable to its marginal.
- `GaussianMixture`, `FromScipy`: `transform` is the identity.

In internal coordinates `z` the chain targets `∝ L(T(z)) p_int(z)`, where `T = prior.transform`
and `p_int` is the internal prior. `T` maps `p_int` to the prior `p`, so `T(z)` of a sample `z`
of this target is a sample of `π`; no Jacobian term appears.

Proposal scales, `lhs_scale` and `initial_samples_distribution` are given in internal
coordinates, and so is the surrogate's input unless
`Configuration.transform_before_surrogate=True`. A `Normal` likelihood is not standardized.

## Bounded prior (`prior_bound`)

`Problem(..., prior_bound=R)` (default `8.0`) truncates the prior to the box
`B = {z : |z_i − m_i| ≤ R s_i}` in internal coordinates; the target is `∝ 1_B(z) L(T(z)) p_int(z)`.
`m`, `s` are the centre and scale of the internal prior per coordinate: `0`, `1` for `Normal`
and `PriorIndependentComponents`, the mixture mean and standard deviation for `GaussianMixture`,
`mean` and `sqrt(diag(cov))` for `FromScipy(multivariate_normal(...))`; other priors need
`prior_bound=None` (no truncation). A proposal outside `B` is rejected without any solver or
surrogate evaluation (solver tag `-3`), in MH and in every DAMH sub-chain step. For a standard
normal internal prior and `R = 8` the removed prior mass is about `d · 1.2e-15`. Every chain
must start inside `B` (`RuntimeError` otherwise).

## Metropolis-Hastings (MH)

From the state `x`, propose `y ~ q(x, ·)`, evaluate the forward model at `y`, and move to `y`
with probability

    α(x, y) = min(1, π(y) q(y, x) / (π(x) q(x, y))),

otherwise stay at `x`. For the random walk the ratio is `L(y) p(y) / (L(x) p(x))`, for pCN it
is `L(y) / L(x)`, for the Hamiltonian proposal it also contains the change of kinetic energy.

A `Hamiltonian` proposal builds its trajectory from surrogate gradients, but in an MH stage
the acceptance uses the exact model only, so every step is an exact MH step for `π` whatever
surrogate supplies the gradients. By default the stage keeps one surrogate;
`Stage.surrogate_model_updates=True` installs newer ones during the stage.

## Delayed-acceptance MH (DAMH)

Let `L~` be the likelihood computed with the surrogate model and `π~(u) ∝ L~(u) p(u)`. One
outer iteration from the state `x`:

1. **Sub-chain:** `K = Stage.subchain_length` MH steps targeting `π~` (acceptance `α` with `π~`
   in place of `π`), starting at `x`, using only the surrogate, which does not change during
   the sub-chain. Its final state is `y`.
2. If no sub-chain step was accepted (`y = x`), the iteration is **pre-rejected**: the chain
   stays at `x` and the forward model is not evaluated.
3. Otherwise the forward model is evaluated at `y` and `y` is accepted with probability

       min(1, L(y) L~(x) / (L(x) L~(y))).

The sub-chain kernel `Q` is reversible with respect to `π~`, so
`Q(y, x) / Q(x, y) = π~(x) / π~(y)` and the MH ratio for the proposal `y ~ Q(x, ·)` reduces to
step 3 (the prior cancels). `K = 1` is the two-stage delayed acceptance of Christen and Fox
(2005); with `K > 1` the forward model is evaluated at most once per `K` surrogate steps, and
only the outer states are stored. Method paper (with Hamiltonian sub-chains): S. Bérešová,
M. Béreš, T. Luber, S. Sysala, "Delayed acceptance sampling with Hamiltonian proposal
subchains for random field materials inference", arXiv:2606.14743, 2026.

With `Stage.surrogate_error_model=True` (experimental) `L~` also includes a Gaussian model of
the surrogate error estimated by the collector.

## DAMH with surrogate updates (DAMH-SMU)

`Stage.surrogate_model_updates` (default `True` in a DAMH stage) installs newer surrogates as the
collector retrains them, only between outer iterations, and re-evaluates `L~(x)` of the current
state with the new one. Every outer step is therefore an exact Metropolis-Hastings step for `π`,
built with the surrogate installed at that moment.

- `surrogate_model_updates=False` and a proposal that does not adapt (`adaptive=False` or a
  given step): the stage is a standard delayed-acceptance Markov chain with invariant
  distribution `π`.
- `surrogate_model_updates=True`, or a proposal that adapts during the stage (the default): the
  kernel changes during the stage; beyond the property of each single step, no convergence
  statement is made for such a stage.

## Stages

Every chain runs the stages in order; each stage starts from the last state of the previous one.
A `burn_in=True` stage continues the chain as usual, but its samples are left out of the
posterior by default (report selection) and the pooled posterior statistics are down-weighted to
`max(100, 10 d)` states before the next stage. After an `is_excluded=True` stage the next stage
restarts from the state this stage started at; its samples are also left out by default.

## How samples are stored

`samples/<stage>/rank%04d.csv` has one row per visited state: multiplicity, parameters,
log-posterior (log-likelihood plus the log of the internal prior). The multiplicity is the number of
iterations spent in the state, 1 plus the proposals rejected or pre-rejected from it. A row is
written when the chain leaves the state and at the end of the stage. The next stage starts from that
last state and, if this stage saved its samples, writes its first row without the leading 1 (it may
be 0), so every state is counted once. Averages weighted by multiplicity equal averages over the
full chain. Details: [`outputs.md`](outputs.md).

## Posterior-affecting fields

A `Configuration` or `Stage` field is *posterior-affecting* if changing it can change the target,
the accept/reject sequence (hence acceptance rate and effective sample size) or the
reproducibility of the run, rather than only performance or what is written to disk.
`describe()` marks these fields with `*`.
