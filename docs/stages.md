# `Stage` reference

`surrDAMH.stages.Stage` describes one sampling stage: an algorithm, a proposal and a stopping
rule. The list of stages runs in order on every chain; each stage continues from the last
sample of the previous one. Each stage writes its outputs to directories named
`alg%04d_<MH|MH-adaptive|DAMH|DAMH-SMU>` (one per kind of output, see `docs/outputs.md`).

The proposal is a spec object from `surrDAMH.proposals` (`RandomWalk`, `PCN`, `Hamiltonian`,
`Block`, `Mixture`), passed as `Stage(proposal=...)`.

```python
from surrDAMH.proposals import RandomWalk, PCN, Hamiltonian, Block, Mixture
from surrDAMH.stages import Stage

Stage(max_evaluations=1000)                                      # MH, random walk tuned online
Stage(proposal=RandomWalk(scale=0.5), max_evaluations=1000)      # MH, fixed step
Stage(algorithm="DAMH", subchain_length=5, max_evaluations=200)  # surrogate-accelerated
Stage(proposal=PCN(beta=0.2), time_limit=60)
Stage(proposal=Mixture([RandomWalk(scale=0.05), RandomWalk()], probabilities=[0.1, 0.9]),
      max_evaluations=1000)
```

## `Stage` fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `algorithm` | `"MH"\|"DAMH"` | `"MH"` | Plain Metropolis-Hastings, or delayed acceptance with the surrogate (see `docs/concepts.md`). |
| `proposal` | `RandomWalk\|PCN\|Hamiltonian\|Block\|Mixture` | `RandomWalk()` | How new samples are proposed; see "Proposal specs" below. |
| `max_evaluations` | `int` | unlimited | Stop after this many exact-model evaluations. |
| `max_samples` | `int` | unlimited | Stop after this many samples (chain states). |
| `time_limit` | `float` | `inf` | Stop after this many seconds. If none of the three stopping rules is given, `max_evaluations=10` is used with a printed note. |
| `subchain_length` | `int` | `1` | DAMH only: surrogate-only MH steps between two exact-model evaluations. |
| `surrogate_model_updates` | `bool\|None` | `None` | Keep receiving retrained surrogates during the stage. `None` resolves to `True` for DAMH (DAMH-SMU) and `False` for MH. An MH stage may set `True` only if its proposal needs surrogate gradients (`Hamiltonian`, also inside a `Block`/`Mixture`); the gradient surrogate is then refreshed once per iteration. On any other MH stage `True` is reset to `False` with a warning. |
| `use_only_surrogate` | `bool` | `False` | Use the surrogate in place of the exact model. For exploration only: the samples do not follow the posterior. Forces `send_snapshots_to_collector=False`. |
| `save_to_file` | `bool` | `True` | Write this stage's output files (samples, notes, statistics); `carry_over` and `last_sample` are written in any case. |
| `send_snapshots_to_collector` | `bool` | `True` | Use this stage's exact-model evaluations as surrogate training data. Set `False` on a final stage with a frozen surrogate, where nothing uses a retrained surrogate. |
| `is_excluded` | `bool` | `False` | Discarded exploration: the next stage restarts from the sample at which this stage started, and this stage is left out of the posterior by default. |
| `burn_in` | `bool` | `False` | Warm-up: the chain continues into the next stage as after a normal stage, but this stage is left out of the posterior by default. Cannot be combined with `is_excluded=True` (`ValueError`). |
| `name` | `str\|None` | `None` | Set by the library: the stage's output-directory name. |

`burn_in` and `is_excluded` only change the default selection: the stage gets `0` in the
`posterior` entry of the report's `selection.json` (see `docs/outputs.md`), which the user may
edit.

`Stage.adaptive` is a read-only property equal to `proposal.adaptive`. To make a stage adaptive,
set `adaptive=` on the proposal spec.

### Experimental fields

These fields work but are experimental. The four `exact_step_*`/`audit_prerejected` fields
apply to DAMH stages only; on an MH stage a non-default value is reset with a printed warning.
The other three apply to stages that use a surrogate.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `exact_step_probability` | `float` in `[0, 1]` | `0.0` | (experimental) Probability that an outer iteration is an exact MH step with its own proposal instead of the delayed-acceptance step. Each exact step costs one exact evaluation. |
| `exact_step_proposal` | `"random_walk"\|"prior"` | `"random_walk"` | (experimental) Proposal of the exact step: an adaptive random walk, or an independent draw from the prior. |
| `exact_step_scale` | `float > 0\|None` | `None` | (experimental) With a number `s`, the exact step's random walk is fixed with covariance `s * (2.38^2/d) * Σ̂`, `Σ̂` = the chain's posterior covariance estimate at stage start. Cannot be combined with `exact_step_proposal="prior"`. |
| `audit_prerejected` | `float` in `[0, 1]` | `0.0` | (experimental) Probability that a proposal rejected by the surrogate is also evaluated with the exact model. The chain is unchanged; the point is written to `raw_data` (with `save_snapshots_to_file=True`) and sent to the collector as training data (unless `send_snapshots_to_collector=False`). |
| `polyak_averaging` | `bool` | `False` | (experimental) Install a running mean of the network parameters of the surrogate versions of this stage instead of the newest version (neural network only). |
| `surrogate_error_model` | `bool` | `False` | (experimental) Replace every surrogate likelihood of the stage by `N(y; G~(u) + ε̄, Σ_noise + Σ_surr)`, with the mean and covariance of the surrogate residuals. Needs a `Normal` likelihood (otherwise ignored with a note). The exact likelihood is not changed. |
| `installation` | `RandomisedInstallation\|AveragedInstallation\|None` | `None` | (experimental) Rule for when and what the stage installs of the surrogate versions it receives; see "Installation rules". |

## Proposal specs (`surrDAMH.proposals`)

A spec is a small, picklable description of a proposal. The sampler builds a fresh runtime
proposal from it for every stage and chain, so one spec can be reused in several stages.

The step of every proposal (`scale`, `beta`, `step_size`) is optional. With the step left
`None`, the stage takes the value tuned by the previous adaptive stage with the same proposal
type, otherwise the proposal's default, and `adaptive` defaults to `True`. With a given step the
proposal is fixed, unless you also pass `adaptive=True`; it then adapts starting from that
value.

| Spec | Field | Type | Default | Meaning |
|---|---|---|---|---|
| `RandomWalk` | `scale` | `float\|ArrayLike\|None` | `None` | Gaussian step in the prior's internal space: a scalar sd, a vector of sds, or a covariance matrix. `None`: carried value, else the prior covariance times `2.38²/d`. |
| `RandomWalk` | `adaptive` | `bool\|None` | `None` | Adapt the covariance (estimated from the chain) and its scale (to reach `target_rate`). `None` = `True` iff `scale` is `None`. `adaptive=False` without a `scale` keeps the carried value for the whole stage; if no earlier stage provides one, it uses the default and prints a warning. |
| `RandomWalk` | `target_rate` | `float\|None` | `None` | Target acceptance rate of the adaptation; `None` = `0.234`. |
| `RandomWalk` | `adapt_shape` | `bool` | `True` | `False`: only the scale adapts; the covariance shape stays the starting one. A non-isotropic `scale` given to an adaptive walk (e.g. a Laplace approximation) is also the target towards which the early covariance estimate is shrunk. |
| `PCN` | `beta` | `float\|None` | `None` | Step in `(0, 1]`; `None`: carried value, else `0.5`. `beta=1` is an independent draw from the prior (an adaptive pCN needs `beta < 1`). |
| `PCN` | `adaptive` | `bool\|None` | `None` | Adapt `beta`; `None` = `True` iff `beta` is `None`. |
| `PCN` | `target_rate` | `float\|None` | `None` | `None` = `0.234`. |
| `PCN` | `reference_cov` | `ArrayLike\|None` | `None` | A matrix `Σ` gives generalized pCN, `x' = m + (I − β²Σ)^½ (x − m) + β Σ^½ ξ`, so the moves follow `Σ` (e.g. a Laplace approximation). `Σ` is in the prior's internal coordinates, symmetric `(d, d)`, eigenvalues in `(0, 1]`. Not allowed inside a `Block`. |
| `Hamiltonian` | `step_size` | `float\|None` | `None` | Integrator step; `None`: carried value, else `0.1`. |
| `Hamiltonian` | `num_steps` | `int\|None` | `None` | Steps per trajectory; `None` = `10`, unless `integration_time` is given. Not adapted. |
| `Hamiltonian` | `integration_time` | `float\|None` | `None` | Trajectory length `T` instead of `num_steps`: `num_steps = max(1, round(T / step_size))`, recomputed when the step adapts. Cannot be combined with `num_steps`. |
| `Hamiltonian` | `integration_time_jitter` | `float` in `[0, 1)` | `0.0` | Only with `integration_time`: every trajectory uses the length `T u`, `u ~ Uniform(1 − j, 1 + j)`. |
| `Hamiltonian` | `max_num_steps` | `int\|None` | `1000` | Cap on the steps derived from `integration_time`; `None` = no cap. Only with `integration_time`. |
| `Hamiltonian` | `mass` | `float\|ArrayLike\|"covariance"` | `1.0` | Mass matrix `M`: a scalar or vector `v` (`M = diag(v²)`), or a full SPD matrix. `"covariance"`: the inverse of the chain's posterior covariance estimate, fixed within the stage (identity while fewer than 100 states have been seen). |
| `Hamiltonian` | `integrator` | `"leapfrog"\|"dimension_robust"` | `"leapfrog"` | `"leapfrog"`: standard HMC. `"dimension_robust"`: the Gaussian prior part of the dynamics is solved exactly and only the likelihood gradient is integrated numerically, so the acceptance rate does not drop as the dimension grows. Recommended for the standard-normal internal prior (every `Normal` and `PriorIndependentComponents` prior). |
| `Hamiltonian` | `adaptive` | `bool\|None` | `None` | Adapt `step_size` by dual averaging; `None` = `True` iff `step_size` is `None`. |
| `Hamiltonian` | `target_rate` | `float\|None` | `None` | `None` = `0.8`. |
| `Hamiltonian` | `tempered_fraction` | `float` in `[0, 0.5]` | `0.0` | Tempered trajectories, see below. `> 0` needs `tempered_beta < 1`. |
| `Hamiltonian` | `tempered_beta` | `float` in `(0, 1]` | `1.0` | Inverse temperature in the middle of a tempered trajectory. `< 1` needs `tempered_fraction > 0`. |
| `Hamiltonian` | `likelihood_weight` | `float` in `[0, 1]` | `1.0` | Flattened likelihood, see below. |
| `Block` | `groups` | `list[list[int]]` | (required) | Parameter indices of each group, e.g. `[[0, 1], [2, 3, 4]]`; the groups must cover all parameters without overlap. |
| `Block` | `proposals` | `list[RandomWalk\|PCN\|Hamiltonian]` | (required) | One proposal per group. |
| `Block` | `probabilities` | `list[float]\|None` | `None` | Probability of choosing each group in an iteration; `None` = uniform. Normalised. |
| `Mixture` | `proposals` | `list[RandomWalk\|PCN\|Hamiltonian]` | (required, ≥ 2) | Components; each proposes all parameters. |
| `Mixture` | `probabilities` | `list[float]\|None` | `None` | Probability of each component; `None` = uniform. Normalised. |

`PCN` needs a `Normal` or `PriorIndependentComponents` prior. A `target_rate` given with
`adaptive=False` is not used (a warning is printed).

### Hamiltonian proposals and surrogate gradients

A `Hamiltonian` proposal (also as a `Block` or `Mixture` component) is driven by the gradients
of the surrogate, never of the exact model. Only the neural-network surrogate
(`NeuralNetworkUpdater`) provides gradients, and only with `transform_before_surrogate=False`;
otherwise `use_surrogate_gradients` is switched off with a warning and the stage raises an
`AssertionError`. The surrogate must exist when the stage starts, so a `Hamiltonian` (or DAMH)
first stage needs a pretrained, restored or fixed surrogate, or enough initial snapshots
(`min_snapshots_initial`); otherwise the run stops with an error at start-up. Usually a `Hamiltonian`
stage follows an MH stage that has produced training data.

In an MH stage the step adapts on the exact acceptance, which also reflects the error of the
surrogate gradients: with a poorly trained surrogate the adapted step becomes small. Give such a
stage enough evaluations, or fix the step in a following stage with
`Hamiltonian(adaptive=False)` (the step left `None` is then taken over from the previous stage).

### Mixtures and adaptive blocks

`Mixture`: every outer iteration chooses one component, which proposes all parameters (in a
DAMH stage it drives the whole sub-chain of that iteration). Each component is built as if it
were the stage's only proposal: it takes over carried steps and uses the chain's posterior
statistics. A component adapts only on the iterations it proposed. At most one adaptive
component per spec type is allowed (two adaptive `RandomWalk()`s raise `ValueError`); fix the
step of the others. The adaptive components pass their tuned values to later stages like bare
proposals.

`Block`: every iteration chooses one group, and only that group's parameters move. A
sub-proposal may adapt; it starts from its default step, never from a carried value, and a
`Block` passes nothing to later stages. A `Block` or `Mixture` cannot contain another `Block` or
`Mixture`.

`adaptive_stats/` holds the trace of the first adaptive component only; its index is
`adaptive_stats_component` in `proposal_resolution` of `run_manifest.json`.

### Tempered trajectories

`Hamiltonian(tempered_fraction=f, tempered_beta=beta)` runs Neal's tempered trajectory (Neal
2011, §5.5.2). On a trajectory of `L` steps the momentum is multiplied by `sqrt(alpha)` on each
of the first `n_t = min(floor(f L), L // 2)` steps and divided by `sqrt(alpha)` on each of the
last `n_t`, with `alpha = beta^(-1/n_t)`. The middle of the trajectory moves at temperature
`1/beta` and can cross barriers. The acceptance test is the ordinary one, so the posterior is
unchanged. Trajectories with `n_t = 0` are not tempered and are counted as `tempered_skipped` in
`notes`.

A tempered proposal does not adapt its step (`adaptive=True` raises `ValueError`). Use it as a
fixed component of a `Mixture`, next to an adaptive Hamiltonian component, with a 2-4 times longer
`integration_time`:

```python
Mixture([Hamiltonian(integrator="dimension_robust", mass="covariance",
                     integration_time=3, integration_time_jitter=0.5),
         Hamiltonian(integrator="dimension_robust", mass="covariance",
                     integration_time=9, integration_time_jitter=0.5,
                     adaptive=False, tempered_fraction=0.3, tempered_beta=0.1)],
        probabilities=[0.8, 0.2])
```

The fixed component with `step_size=None` uses the step carried from the previous adaptive
Hamiltonian stage.

### Flattened likelihood

`Hamiltonian(likelihood_weight=tau)` uses `tau * grad log L` instead of `grad log L` in every
momentum update of the trajectory; the prior part is unchanged. The acceptance test uses the
exact energy, so the posterior is unchanged. With `tau = 0`, `integrator="dimension_robust"`,
`mass=1`, `integration_time=pi/2` and no jitter, the proposal is an independent draw from the
prior (choose the step so that `round(T / step) * step = pi/2`). As with tempering, `tau < 1`
needs `adaptive=False`; use it as a fixed `Mixture` component. It can be combined with tempering.

### Adaptation in a DAMH stage

In a DAMH stage an adaptive proposal adapts its step on the per-step acceptance of the sub-chain
against the surrogate, once per sub-chain step and on every outer iteration (also those rejected
by the surrogate). The outer acceptance is reported but not targeted, because it measures the
surrogate error rather than the step. The adapted step therefore does not depend on
`subchain_length`. The chain statistics behind the random walk's covariance shape are updated
once per outer iteration.

## Cross-stage carry-over of an adaptive stage

At the end of an adaptive stage the tuned values are pooled over the chains and passed to every
later stage, also of a continued run, that leaves the corresponding step `None`:

| Proposal | Carried |
|---|---|
| `RandomWalk` | `scale` (the adapted covariance) |
| `PCN` | `beta` (a generalized pCN only to stages with the same `reference_cov`) |
| `Hamiltonian` | `step_size` and the dual-averaging state |

A later adaptive `Hamiltonian` stage with `step_size=None` continues the previous stage's dual
averaging if the mass changed by at most 20 % (relative spectral norm); otherwise it restarts
from the carried step rescaled to the new mass.

## Posterior statistics

Every chain keeps one estimate of the posterior mean and covariance, updated once per outer
iteration of every stage and pooled over the chains at every stage end. It is passed to the next
stage and to continued runs (`continue_sampling`), unless the continued run has a different
problem. The adaptive random walk's covariance and `Hamiltonian(mass="covariance")` use it. A
later adaptive random-walk stage therefore starts with the covariance of all previous stages.
At the end of a `burn_in=True` stage the estimate keeps its mean and covariance but its weight
is reduced to `max(100, 10 d)` states, so that the warm-up does not dominate later stages.

## Installation rules

`Stage.installation` (experimental, `surrDAMH.installation`) controls when and what a stage that
receives surrogate versions (DAMH-SMU, or MH with a `Hamiltonian` proposal and
`surrogate_model_updates=True`) installs. With `None` every received version is installed at the
next poll. On a stage that receives no versions the rule is reset to `None` with a warning.

```python
from surrDAMH.installation import RandomisedInstallation, AveragedInstallation
Stage(algorithm="DAMH", max_evaluations=20_000, exact_step_probability=0.05, exact_step_proposal="prior",
      installation=RandomisedInstallation(n_lambda=50, a_lambda=0.5))
Stage(algorithm="DAMH", proposal=RandomWalk(scale=0.5), max_evaluations=20_000,
      installation=AveragedInstallation(j0=5, a_zeta=0.6, weight_box=10.0))
```

- `RandomisedInstallation(n_lambda, a_lambda)` (both required; `n_lambda >= 1`, `a_lambda` in
  `(0, 1]`): before outer iteration `n + 1` the newest received version is installed with
  probability `lambda_n = min{1, (n/n_lambda)^(-a_lambda)}`; older pending versions are dropped.
  The adaptive sub-chain parameters change only at installs.
- `AveragedInstallation(j0=1, a_zeta=1.0, weight_box=None)` (`j0 >= 1` integer, `a_zeta` in
  `(0, 1]`, `weight_box` `None` or positive): installs the running average of the received
  versions, with gain `zeta_j = min{1, (j/j0)^(-a_zeta)}` for the `j`-th version. With
  `weight_box = omega` the network parameters are clipped to `[-omega, omega]` first. Only the
  neural network is averaged; other surrogates are installed unchanged. Needs fixed sub-chain
  parameters: an adaptive proposal, or an adaptive exact-step random walk, raises `ValueError`.

A rule cannot be combined with `polyak_averaging=True` (`ValueError`). A stage with a rule adds
`installations, versions_received` to `notes` and writes `installations/<stage>/rank%04d.csv` and
`versions/<stage>/rank%04d.csv` (see `docs/outputs.md`).

## Invalid combinations that raise

At `Stage()` or spec construction (`ValueError` unless noted):

- `burn_in=True` with `is_excluded=True`.
- `Hamiltonian`: `num_steps` with `integration_time`; `integration_time_jitter > 0` or
  `max_num_steps != 1000` without `integration_time`; `tempered_fraction > 0` without
  `tempered_beta < 1` or the reverse; tempering or `likelihood_weight < 1` with `adaptive=True`.
- `Mixture` with fewer than two components; a `Block` or `Mixture` nested in either; a
  `PCN(reference_cov=...)` inside a `Block`.
- `Block(..., adaptive=True)`: `TypeError`, since `adaptive` is a property, not a field.
- `exact_step_proposal="prior"` with `exact_step_scale`; `installation` with
  `polyak_averaging=True`; `AveragedInstallation` with adaptive sub-chain parameters.

When the run reaches the stage:

- An `algorithm` other than `"MH"`/`"DAMH"` (`ValueError` at start-up).
- `PCN` with a prior other than `Normal`/`PriorIndependentComponents` (`ValueError`).
- `Mixture` with two adaptive components of the same type (`ValueError`).
- `Hamiltonian` without surrogate gradients (`AssertionError`), or as the first stage without an
  available surrogate; see "Hamiltonian proposals and surrogate gradients".

## `Stage.describe()`

`Stage.describe(index)` returns a short text with every field's effective value (after the
corrections made at construction), marks with `*` the fields that change the sampled
distribution or the acceptance rate, and adds `[note]` lines, e.g. what a step left `None` will
resolve to. With `Configuration(debug=True)`, `Problem.run_sampling()` and `run_sampling_local()`
print it for every stage at start-up; see [`configuration.md`](configuration.md#configurationdescribe--stagedescribe).
