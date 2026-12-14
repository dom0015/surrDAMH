#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sampling stages: what the chain does, in which order.

``problem.run_sampling(conf, stages=[...])`` runs them in sequence on every chain; each
stage continues from the last sample of the previous one. A stage combines an algorithm
(plain MH, or surrogate-accelerated DAMH), a proposal (``surrDAMH.proposals``) and a
stopping rule::

    from surrDAMH.proposals import RandomWalk
    stages = [
        surrDAMH.Stage(max_evaluations=1000),                              # MH warm-up, proposal tuned online
        surrDAMH.Stage(algorithm="DAMH", subchain_length=5, max_evaluations=500),
    ]

See ``docs/stages.md`` for every field and ``docs/concepts.md`` for the algorithms.
"""

import sys
from dataclasses import dataclass, field
from typing import Literal as _Literal

import numpy as np

from surrDAMH.installation import AveragedInstallation, RandomisedInstallation
from surrDAMH.modules.describe import describe_fields
import surrDAMH.proposals as _proposals  # private alias: surrDAMH.stages must offer Stage only

#: Fields of ``Stage`` that change the sampled distribution or the acceptance rate.
#: ``describe()`` marks them with a trailing ``*``.
POSTERIOR_AFFECTING_FIELDS: frozenset[str] = frozenset({
    "algorithm", "proposal", "subchain_length", "surrogate_model_updates",
    "use_only_surrogate", "is_excluded", "burn_in", "exact_step_probability", "audit_prerejected",
    "polyak_averaging", "surrogate_error_model", "exact_step_scale",
    "exact_step_proposal", "installation",  # 2026-10-23, paper §6.5
})

#: Values of ``Stage.exact_step_proposal`` (2026-10-23, paper §6.5).
_EXACT_STEP_PROPOSALS: tuple[str, ...] = ("random_walk", "prior")

#: Stage fields of the S2 safety components (2026-10-09); only meaningful on a DAMH stage.
_S2_FIELDS: tuple[str, ...] = ("exact_step_probability", "audit_prerejected")


@dataclass
class Stage:
    """
    One sampling stage: algorithm + proposal + stopping rule. Stages run in order on every
    chain; each continues from the last sample of the previous one::

        Stage(max_evaluations=1000)                                    # MH, random walk tuned online
        Stage(proposal=RandomWalk(scale=0.5), max_evaluations=1000)    # MH, fixed step
        Stage(algorithm="DAMH", subchain_length=5, max_evaluations=200)  # surrogate-accelerated
        Stage(proposal=PCN(beta=0.2), time_limit=60)

    with ``from surrDAMH.proposals import RandomWalk, PCN, Hamiltonian, Block, Mixture``.

    Args:
        algorithm: ``"MH"`` (every proposal is evaluated with the exact model) or ``"DAMH"``
            (delayed acceptance: a surrogate pre-screens proposals, the exact model confirms). Default: ``"MH"``.
        proposal: how new samples are proposed; a ``RandomWalk`` (default), ``PCN``,
            ``Hamiltonian``, ``Block`` or ``Mixture`` from ``surrDAMH.proposals``. Each carries its own step
            and ``adaptive`` switch; by default the step is tuned online and handed to the
            following stages. Default: ``RandomWalk()``.
        max_evaluations: stop after this many exact-model evaluations. Default: unlimited.
        max_samples: stop after this many samples (chain states). Default: unlimited.
        time_limit: stop after this many seconds. Default: unlimited.
        subchain_length: DAMH only: surrogate-only MH steps between two exact-model evaluations. Default: ``1``.
        surrogate_model_updates: DAMH only (default ``True`` there): keep receiving retrained
            surrogates during the stage (DAMH-SMU); ``False`` freezes the surrogate for the
            stage. On an MH stage only a ``Hamiltonian`` proposal can opt in (gradient surrogate
            refreshed once per iteration). Default: ``None``.
        use_only_surrogate: evaluate the surrogate instead of the exact model (exploration
            only, the samples do not follow the posterior). Default: ``False``.
        save_to_file: write this stage's samples to ``sampling_output/``. Default: ``True``.
        send_snapshots_to_collector: use this stage's exact-model evaluations as surrogate
            training data. Set ``False`` on a final frozen-surrogate stage: nothing will use the
            retrained surrogate, and refitting an RBF or k-d tree on every new batch slows the
            samplers down (a start-up note says so). Default: ``True``.
        is_excluded: discarded exploration: the next stage RESTARTS from the sample this stage
            started at, and the stage's chains are left out of the posterior by default. Default: ``False``.
        burn_in: warm-up: the chain CONTINUES into the next stage (exactly as after a normal
            stage), but this stage's samples are left out of the posterior by default. Both flags
            only set the default ``include = 0`` of the report's ``selection.json``; every chain
            stays visible in the report. ``burn_in`` and ``is_excluded`` exclude each other. Default: ``False``.
        exact_step_probability: DAMH only, in ``[0, 1]``: probability that an outer iteration is
            an EXACT Metropolis-Hastings step instead of the delayed-acceptance step -- the
            proposal comes from a separate adaptive random walk (started from the carried
            ``scale`` when there is one, adapted on its own exact acceptances, never carried
            over) and is accepted with the exact likelihood; the surrogate only pre-scores it.
            The chain then follows the mixture of two kernels that both keep the exact posterior
            invariant, so it is exact for any surrogate, and it can move into regions the
            surrogate wrongly rules out (note 22's "blind spot"), also in a frozen stage. Cost:
            one exact evaluation per exact step (they count towards ``max_evaluations``). The
            stage proposal is not adapted on exact steps. Default: ``0.0`` (off).
        audit_prerejected: DAMH only, in ``[0, 1]``: probability that a proposal the surrogate
            pre-rejected is evaluated with the exact model anyway. The decision is not revisited
            (the chain's law is unchanged); the evaluation is written to ``raw_data`` as an
            ``audited`` row and sent to the collector as a training snapshot with multiplicity 0,
            and audits where the exact log-likelihood exceeds the surrogate's by more than
            ``AUDIT_HIDDEN_NATS`` (5 nats) are counted as ``audit_hidden`` in ``notes``. Cost: one
            exact evaluation per audit (counted towards ``max_evaluations``). On a frozen stage
            (``surrogate_model_updates=False``) the audit only measures: nothing retrains on it.
            Default: ``0.0`` (off).
        exact_step_scale: DAMH only, used only with ``exact_step_probability > 0``: ``None``
            (default) = the exact step's random walk is adaptive as described above; a positive
            number ``s`` = it is NON-adaptive with the fixed covariance ``s * (2.38^2 / d) *
            Sigma_hat``, where ``Sigma_hat`` is the chain's shared posterior-statistics covariance
            estimate at the stage start (the identity, with a printed note, while the statistics
            hold fewer than 100 states or give no usable covariance). Resolved per chain at stage
            start; recorded in the manifest's ``proposal_resolution``. Default: ``None``.
        exact_step_proposal: DAMH only, used only with ``exact_step_probability > 0`` (2026-10-23,
            paper §6.5): ``"random_walk"`` (default) = the exact step's random walk described above;
            ``"prior"`` = the exact step proposes ``y ~ prior`` (an independence sampler drawn in the
            internal space from the exact-proposal stream ``seed0 + 5``) and accepts with
            ``min{1, L(y)/L(x)}`` -- the prior cancels against the proposal; nothing adapts. Under a
            log-likelihood bounded above it makes the stage's kernels simultaneously uniformly
            ergodic (paper thm:prior-step). A draw outside the prior bound is rejected unevaluated. Refused
            together with ``exact_step_scale`` (``ValueError``); reset with a warning on an MH stage.
            Recorded in the manifest's ``proposal_resolution`` (``exact_step_proposal: "prior"``).
            Default: ``"random_walk"``.
        installation: ``None`` (default: every received surrogate version is installed at the next
            poll, as always), or an installation rule from ``surrDAMH.installation`` (2026-10-23,
            paper §6.5) that makes the installed surrogate satisfy diminishing adaptation:
            ``RandomisedInstallation(n_lambda, a_lambda)`` installs the newest received version
            before outer iteration ``n + 1`` only with probability ``lambda_n``, together with the
            adaptive sub-chain parameters (which otherwise stay frozen between installs);
            ``AveragedInstallation(j0, a_zeta, weight_box)`` installs the running average with gains
            ``zeta_j`` of the received versions (projected onto the weight box) and needs fixed
            sub-chain parameters (``ValueError`` on an adaptive proposal, or on an adaptive exact
            random walk). Refused together with ``polyak_averaging=True``; reset with a warning on
            a stage that receives no versions (``surrogate_model_updates=False``). ``notes`` gains
            ``installations, versions_received`` and the stage writes ``installations/`` (see
            ``docs/outputs.md``). Default: ``None``.
        polyak_averaging: install, instead of each surrogate evaluator received during the stage,
            the running MEAN of the parameters of all evaluators received so far in this stage
            (weight ``1/k`` for the ``k``-th; restarted at every stage). The installed surrogate
            then changes by ``O(1/k)`` per update -- the "diminishing adaptation" condition (A5)
            of the ergodicity argument for on-the-fly retraining (library_notes 18 §6 N1, 20 §6).
            Meaningful on a stage that receives evaluators (DAMH, or MH with a gradient proposal
            and ``surrogate_model_updates=True``); ignored elsewhere. Only evaluators exposing a
            parameter state (``Evaluator.averageable_state``: the neural network) are averaged;
            others pass through unchanged, with one printed note per stage. Each chain averages
            the evaluators IT received; chains may receive different subsets of the collector's
            versions, so their averages can differ. Default: ``False``.
        surrogate_error_model: use the global Gaussian approximation-error model of the surrogate
            (S1, ``surrDAMH.modules.error_model``): every SURROGATE log-likelihood of the stage --
            the DAMH sub-chain, the delayed-acceptance correction, the Hamiltonian potential and its
            gradient, the S2 exact step's surrogate scoring -- becomes ``N(y; G~(u) + eps,
            Sigma_noise + Sigma_surr)``, with the residual mean ``eps`` and covariance
            ``Sigma_surr`` the collector estimated for the installed evaluator (its snapshots plus
            the held-out set, ``Evaluator.error_model``). The exact likelihood is unchanged and the
            correction uses the same surrogate likelihood, so a DAMH chain still targets the exact
            posterior; what changes is which proposals pass the first stage (fewer confident
            surrogate pre-rejections where the surrogate is poor). Needs a ``Normal`` likelihood
            (otherwise one printed note and the flag is ignored); an evaluator without an error
            model is used uncorrected (one printed note per stage). With ``polyak_averaging`` the
            error model is averaged together with the network. Default: ``False``.
        name: set by the library (``alg0000_MH``, ...); the stage's output-directory name. Default: ``None``.

    If no stopping rule is given, ``max_evaluations=10`` is used with a printed note.
    Fields marked ``*`` in ``describe()`` change the posterior or the acceptance rate.
    Full field table and the algorithms: ``docs/stages.md``, ``docs/concepts.md``.
    """

    algorithm: _Literal["MH", "DAMH"] = "MH"
    proposal: _proposals.ProposalSpec = field(default_factory=_proposals.RandomWalk)
    max_evaluations: int = sys.maxsize
    max_samples: int = sys.maxsize
    time_limit: float = np.inf
    subchain_length: int = 1
    # Tri-state on input, always a plain bool after __post_init__ (WS7, 2026-09-18):
    #   None  - True for DAMH (DAMH-SMU), False for MH;
    #   True  - keep picking up newer surrogate evaluators during the stage (DAMH sub-chain
    #           surrogate, or the gradient surrogate of an MH stage with a Hamiltonian proposal;
    #           refused with a warning on any other MH stage);
    #   False - one evaluator for the whole stage.
    surrogate_model_updates: bool | None = None
    use_only_surrogate: bool = False
    save_to_file: bool = True
    send_snapshots_to_collector: bool = True
    is_excluded: bool = False
    burn_in: bool = False
    exact_step_probability: float = 0.0
    audit_prerejected: float = 0.0
    polyak_averaging: bool = False
    surrogate_error_model: bool = False
    exact_step_scale: float | None = None
    exact_step_proposal: _Literal["random_walk", "prior"] = "random_walk"
    installation: RandomisedInstallation | AveragedInstallation | None = None
    name: str | None = None

    # ------------------------------------------------------------------ derived properties
    @property
    def adaptive(self) -> bool:
        """Whether this stage's proposal tunes itself (``proposal.adaptive``; a ``Block`` or ``Mixture``
        iff one of its sub-proposals/components does)."""
        return bool(getattr(self.proposal, "adaptive", False))

    def proposal_needs_gradients(self) -> bool:
        """
        True for a ``Hamiltonian`` proposal and for a ``Block``/``Mixture`` containing one. Such a stage is
        handed a surrogate evaluator by both runners, and only such an MH stage may set
        ``surrogate_model_updates=True`` (WS7).
        """
        return bool(self.proposal.needs_gradients)

    def __post_init__(self):
        if not isinstance(self.proposal, (_proposals.RandomWalk, _proposals.PCN, _proposals.Hamiltonian, _proposals.Block,
                                         _proposals.Mixture)):
            raise TypeError(
                "Stage.proposal must be a RandomWalk, PCN, Hamiltonian, Block or Mixture from surrDAMH.proposals, "
                f"got {type(self.proposal).__name__}")
        if self.burn_in and self.is_excluded:
            raise ValueError("Stage: burn_in=True and is_excluded=True exclude each other -- burn_in continues the "
                             "chain into the next stage, is_excluded restarts it from this stage's starting sample; "
                             "set only one of them")
        if self.max_samples == sys.maxsize and self.max_evaluations == sys.maxsize and self.time_limit == np.inf:
            self.max_evaluations = 10
            print(self.algorithm, ": No stopping condition specified, max_evaluations set to", self.max_evaluations)
        if self.use_only_surrogate:
            self.send_snapshots_to_collector = False
        self._resolve_surrogate_model_updates()
        self._validate_safety_fields()
        if not isinstance(self.polyak_averaging, (bool, np.bool_)):
            raise TypeError(f"Stage.polyak_averaging must be True or False, got {self.polyak_averaging!r}")
        self.polyak_averaging = bool(self.polyak_averaging)
        if not isinstance(self.surrogate_error_model, (bool, np.bool_)):
            raise TypeError(f"Stage.surrogate_error_model must be True or False, got {self.surrogate_error_model!r}")
        self.surrogate_error_model = bool(self.surrogate_error_model)
        self._validate_installation()

    def _validate_safety_fields(self) -> None:
        """
        Check the S2 fields (``exact_step_probability``, ``audit_prerejected``): a real number in
        ``[0, 1]`` (``ValueError`` otherwise). On an MH stage a non-zero value is reset to 0 with a
        printed warning (same pattern as ``surrogate_model_updates``): every MH step is exact
        already and there is nothing pre-rejected to audit.
        """
        for name in _S2_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                    or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"Stage.{name} must be a number in [0, 1], got {value!r}")
            value = float(value)
            if self.algorithm == "MH" and value != 0.0:
                print(f"Warning: {name} is only used by a DAMH stage (an MH stage evaluates every proposal "
                      f"exactly), setting {name}=0")
                value = 0.0
            setattr(self, name, value)
        kind = self.exact_step_proposal
        if not isinstance(kind, str) or kind not in _EXACT_STEP_PROPOSALS:
            raise ValueError(f"Stage.exact_step_proposal must be one of {list(_EXACT_STEP_PROPOSALS)}, got {kind!r}")
        if kind == "prior" and self.exact_step_scale is not None:
            raise ValueError("Stage: exact_step_proposal='prior' and exact_step_scale conflict -- exact_step_scale "
                             "fixes the exact step's RANDOM WALK, the prior proposal has no scale; set only one")
        scale = self.exact_step_scale
        if scale is not None:
            if isinstance(scale, bool) or not isinstance(scale, (int, float, np.integer, np.floating)) \
                    or not (np.isfinite(float(scale)) and float(scale) > 0.0):
                raise ValueError(f"Stage.exact_step_scale must be None or a positive finite number, got {scale!r}")
            self.exact_step_scale = float(scale)
            if self.algorithm == "MH":
                print("Warning: exact_step_scale is only used by a DAMH stage with exact_step_probability > 0, "
                      "setting exact_step_scale=None")
                self.exact_step_scale = None
        if self.algorithm == "MH" and kind != "random_walk":
            print(f"Warning: exact_step_proposal={kind!r} is only used by a DAMH stage with exact_step_probability > 0, "
                  "setting exact_step_proposal='random_walk'")
            self.exact_step_proposal = "random_walk"

    def _validate_installation(self) -> None:
        """
        Check ``installation`` (2026-10-23, paper §6.5). Called after ``surrogate_model_updates`` is
        resolved and ``polyak_averaging`` is a bool.

        * not ``None``, a ``RandomisedInstallation`` or an ``AveragedInstallation`` -> ``TypeError``;
        * together with ``polyak_averaging=True`` -> ``ValueError`` (the legacy running mean and an
          ``AveragedInstallation`` are two averaging rules; use one or the other);
        * on a stage that receives no versions (``surrogate_model_updates`` resolved to ``False``: a
          frozen DAMH stage, an MH stage without a gradient proposal that opted in) -> printed
          warning and reset to ``None``;
        * ``AveragedInstallation`` needs FIXED sub-chain parameters (paper def:averaged): an adaptive
          proposal -> ``ValueError``; with ``exact_step_probability > 0`` the exact step must be the
          prior proposal or the fixed random walk (``exact_step_scale``) -> ``ValueError`` otherwise.
        """
        rule = self.installation
        if rule is None:
            return
        if not isinstance(rule, (RandomisedInstallation, AveragedInstallation)):
            raise TypeError("Stage.installation must be None, a RandomisedInstallation or an AveragedInstallation "
                            f"from surrDAMH.installation, got {type(rule).__name__}")
        if self.polyak_averaging:
            raise ValueError("Stage: installation and polyak_averaging=True conflict -- polyak_averaging=True is the "
                             "legacy running mean of the received versions (stage-start network included), "
                             "AveragedInstallation the paper's rule; set only one of them")
        if not self.surrogate_model_updates:
            print(f"Warning: installation={rule!r} is only used by a stage that receives surrogate versions "
                  "(surrogate_model_updates=True), setting installation=None")
            self.installation = None
            return
        if isinstance(rule, AveragedInstallation):
            if self.adaptive:
                raise ValueError("Stage: installation=AveragedInstallation(...) needs fixed sub-chain parameters, but the "
                                 f"proposal {type(self.proposal).__name__} adapts; pin its step (e.g. "
                                 "RandomWalk(scale=...), PCN(beta=...), Hamiltonian(step_size=...)) or set adaptive=False, "
                                 "or use RandomisedInstallation")
            if self.exact_step_probability > 0.0 and self.exact_step_proposal != "prior" \
                    and self.exact_step_scale is None:
                raise ValueError("Stage: installation=AveragedInstallation(...) needs fixed sub-chain parameters, but the "
                                 "exact step's random walk adapts; set exact_step_proposal='prior' or a fixed "
                                 "exact_step_scale")

    def _resolve_surrogate_model_updates(self) -> None:
        """
        Turn the tri-state ``surrogate_model_updates`` into a plain bool (WS7, 2026-09-18).

        * DAMH: ``None`` means the historical default ``True`` (DAMH-SMU); an explicit value
          is kept.
        * MH with a gradient-needing proposal (Hamiltonian, or a block proposal containing
          one): ``None`` means ``False``, i.e. the gradient evaluator is fetched once at stage
          start and kept for the whole stage. ``True`` opts in to polling the collector for a
          newer evaluator once per iteration; only the proposal's gradients change, the
          accept/reject test still uses the exact model, so the chain stays exact.
        * Any other MH stage: always ``False``. ``True`` is refused with a warning.
        """
        if self.algorithm != "MH":
            if self.surrogate_model_updates is None:
                self.surrogate_model_updates = True
            return
        if self.surrogate_model_updates and not self.proposal_needs_gradients():
            print("Warning: surrogate_model_updates is only supported in an MH stage whose proposal needs "
                  f"surrogate gradients (got proposal={type(self.proposal).__name__}), setting "
                  "surrogate_model_updates=False")
            self.surrogate_model_updates = False
        elif self.surrogate_model_updates is None:
            self.surrogate_model_updates = False

    def describe(self, index: int | None = None) -> str:
        """
        Multi-line summary of this stage's **effective** settings, printed once on rank 0 by
        ``Problem.run_sampling()`` and by ``Problem.run_sampling_local()``.

        Every field appears as ``name=value`` (the proposal spec with all its fields), with a
        trailing ``*`` on the ones that change the sampled distribution or the acceptance rate.
        The values shown are the ones after ``__post_init__`` (``surrogate_model_updates``
        resolved, the default ``max_evaluations=10``, the proposal's resolved ``adaptive``). A
        step left ``None`` is resolved only in ``build_proposal``, after this is printed; the
        ``[note]`` line says what it will resolve to.

        Args:
            index: position in ``list_of_stages``, used for the title (and the stage
                directory name via ``stage_name``); omit for a stand-alone stage.

        Returns:
            A string of a few lines, ready to ``print``.
        """
        title = "Stage" if index is None else f"Stage {index} ({stage_name(self, index)})"
        notes = []
        if self.algorithm == "MH":
            if self.surrogate_model_updates:
                notes.append("MH stage: subchain_length is not used; surrogate_model_updates refreshes "
                             "the proposal's gradient surrogate once per iteration (WS7)")
            else:
                notes.append("MH stage: subchain_length/surrogate_model_updates are not used")
        if self.algorithm == "DAMH" and self.audit_prerejected > 0.0:
            if not self.surrogate_model_updates:
                notes.append("audit_prerejected on a frozen stage (surrogate_model_updates=False): the audit only "
                             "measures the surrogate here, nothing retrains on the audited points")
            if not self.send_snapshots_to_collector:
                notes.append("audit_prerejected with send_snapshots_to_collector=False: audited points are written "
                             "to raw_data but not sent to the collector")
        if self.algorithm == "DAMH" and self.exact_step_scale is not None:
            if self.exact_step_probability > 0.0:
                notes.append(f"exact_step_scale={self.exact_step_scale:g}: the exact step's random walk is NOT adaptive, "
                             f"covariance {self.exact_step_scale:g} * 2.38^2/d * (pooled posterior covariance estimate "
                             "at stage start; identity while fewer than 100 states have been seen)")
            else:
                notes.append("exact_step_scale is not used (exact_step_probability=0)")
        if self.algorithm == "DAMH" and self.exact_step_proposal == "prior":  # 2026-10-23, paper §6.5
            if self.exact_step_probability > 0.0:
                notes.append("exact_step_proposal='prior': the exact step proposes y ~ prior (independence sampler, "
                             "stream seed0+5) and accepts with min{1, L(y)/L(x)}; nothing adapts; draws outside the "
                             "prior bound are rejected unevaluated")
            else:
                notes.append("exact_step_proposal is not used (exact_step_probability=0)")
        rule = self.installation
        if isinstance(rule, RandomisedInstallation):  # 2026-10-23, paper §6.5
            notes.append(f"installation: before outer iteration n+1 the newest received surrogate version is installed "
                         f"with probability lambda_n = min(1, (n/{rule.n_lambda:g})^-{rule.a_lambda:g}) (coins from "
                         "stream seed0+6); adaptive sub-chain parameters change only at installs")
        elif isinstance(rule, AveragedInstallation):
            box = "" if rule.weight_box is None else f", each version clipped to [-{rule.weight_box:g}, {rule.weight_box:g}]"
            notes.append(f"installation: the running average of the received surrogate versions with gain "
                         f"zeta_j = min(1, (j/{rule.j0})^-{rule.a_zeta:g}){box} is installed (averageable evaluators "
                         "only, i.e. the neural network; others are installed unchanged)")
            if self.proposal_needs_gradients():
                notes.append("installation=AveragedInstallation with a Hamiltonian proposal: the paper's averaged rule "
                             "covers sub-chains with a fixed proposal density only; RandomisedInstallation covers both")
        spec = self.proposal
        step_field = _proposals.STEP_FIELD.get(type(spec))
        if step_field is not None and getattr(spec, step_field) is None:
            default = {"scale": "prior covariance * 2.38^2/d", "beta": "0.5", "step_size": "0.1"}[step_field]
            source = type(spec).__name__
            if isinstance(spec, _proposals.PCN) and spec.reference_cov is not None:  # 2026-11-24
                source = "generalized PCN with the same reference_cov"
            notes.append(f"{step_field}=None = carried from the last adaptive {source} stage, else {default}"
                         + ("" if self.adaptive else " (fixed for the whole stage, with a warning)"))
        if isinstance(spec, _proposals.PCN) and spec.reference_cov is not None:  # 2026-11-24
            notes.append("reference_cov given: generalized pCN x' = m + (I - beta^2 Sigma)^(1/2) (x - m) + "
                         "beta Sigma^(1/2) xi (Rudolf & Sprungk 2018), Sigma in internal coordinates")
        if step_field is not None and not self.adaptive:
            notes.append("proposal not adaptive: target_rate is not used"
                         + (" (nor adapt_shape)" if isinstance(spec, _proposals.RandomWalk) and not spec.adapt_shape
                            else ""))
        if isinstance(spec, _proposals.RandomWalk) and spec.adaptive and not spec.adapt_shape:  # 2026-11-19
            notes.append("adapt_shape=False: only the random walk's scale adapts, its covariance shape stays the "
                         "starting one")
        if isinstance(spec, (_proposals.Block, _proposals.Mixture)):  # C2 (2026-10-12)
            kind = type(spec).__name__
            notes.append(f"{kind}({len(spec.proposals)} components, probabilities="
                         f"{'uniform' if spec.probabilities is None else list(spec.probabilities)})"
                         + (": a Block hands nothing over to later stages" if kind == "Block" and spec.adaptive else ""))
            for k, component in enumerate(spec.proposals):
                where = f" on parameters {list(spec.groups[k])}" if kind == "Block" else ""
                notes.append(f"component {k}{where}: {component!r}")
                if isinstance(component, _proposals.Hamiltonian) and component.tempered_fraction > 0.0:
                    notes.append(f"component {k}: {_tempered_note(component)}")
                if isinstance(component, _proposals.Hamiltonian) and component.likelihood_weight < 1.0:
                    notes.append(f"component {k}: {_flattened_note(component)}")
        if isinstance(spec, _proposals.Hamiltonian) and spec.tempered_fraction > 0.0:  # C3 (2026-10-12)
            notes.append(_tempered_note(spec))
        if isinstance(spec, _proposals.Hamiltonian) and spec.likelihood_weight < 1.0:  # note 32 (2026-10-13)
            notes.append(_flattened_note(spec))
        if isinstance(spec, _proposals.Hamiltonian):  # C1 (2026-10-11)
            if isinstance(spec.mass, str) and spec.mass == "covariance":
                notes.append("mass='covariance' = inverse of the chain's pooled posterior covariance estimate "
                             "(statistics of all previous stages/runs), resolved at stage start, fixed within it; "
                             "identity while fewer than 100 states have been seen")
            if spec.integration_time is not None:
                notes.append(f"integration_time={spec.integration_time:g}: num_steps = round(T / step_size), "
                             "recomputed whenever the step adapts")
            if spec.integration_time is not None and spec.max_num_steps != 1000:
                notes.append("max_num_steps=" + ("None (no cap)" if spec.max_num_steps is None else f"{spec.max_num_steps}")
                             + ": cap on the leapfrog steps derived from integration_time")
            if spec.integration_time_jitter > 0.0:  # C1b
                notes.append(f"integration_time_jitter={spec.integration_time_jitter:g}: every trajectory uses "
                             f"T * u, u ~ Uniform({1 - spec.integration_time_jitter:g}, "
                             f"{1 + spec.integration_time_jitter:g})")
            if spec.adaptive and spec.step_size is None:
                notes.append("the dual averaging continues the previous adaptive Hamiltonian stage's recursion "
                             "if the resolved mass changed by at most 20% (spectral norm), else restarts from the "
                             "carried step rescaled to the new mass")
        if self.adaptive and not self.burn_in and not self.is_excluded:
            pin = {_proposals.RandomWalk: "RandomWalk(scale=...)", _proposals.PCN: "PCN(beta=...)",
                   _proposals.Hamiltonian: "Hamiltonian(step_size=...)"}.get(type(spec), "the step of each component")
            hamiltonian = ("; for the Hamiltonian step tuned by dual averaging a bias has been measured"
                           if isinstance(spec, _proposals.Hamiltonian) else "")
            notes.append("WARNING: the proposal adapts during this stage, which counts towards the posterior: "
                         f"the chain is then not Markov{hamiltonian}. To freeze it, put a burn_in=True warm-up stage "
                         f"before this one and pin the proposal here: adaptive=False keeps the step carried from the "
                         f"warm-up stage, or give the step explicitly, e.g. {pin}")
        extra = [f"[note] {note}" for note in notes]
        return describe_fields(self, POSTERIOR_AFFECTING_FIELDS, f"{title} (* = posterior-/acceptance-rate-affecting):", extra)


def _tempered_note(spec) -> str:
    """``describe()`` line of a tempered ``Hamiltonian`` spec (C3, note 30)."""
    return (f"tempered_fraction={spec.tempered_fraction:g}, tempered_beta={spec.tempered_beta:g}: momentum x sqrt(alpha) "
            f"on the first n_t = floor(f L) steps, / sqrt(alpha) on the last n_t (alpha = beta^(-1/n_t)); "
            "no tempering when L < 2 (counted as tempered_skipped)")


def _flattened_note(spec) -> str:
    """``describe()`` line of a flattened-likelihood ``Hamiltonian`` spec (note 32 §1)."""
    return (f"likelihood_weight={spec.likelihood_weight:g}: the trajectory's kicks use "
            f"{spec.likelihood_weight:g} x grad log L (+ the full prior part); the acceptance uses the exact "
            "energy, so the posterior is unchanged")


def stage_name(stage: Stage, index: int) -> str:
    """Directory name of stage ``index`` under ``sampling_output/<data_name>/``, e.g. ``alg0001_DAMH-SMU``."""
    prefix = "alg" + str(index).zfill(4)
    if stage.algorithm == "MH":
        return prefix + ("_MH-adaptive" if stage.adaptive else "_MH")
    if stage.algorithm == "DAMH":
        return prefix + ("_DAMH-SMU" if stage.surrogate_model_updates else "_DAMH")
    raise ValueError(f"unknown algorithm {stage.algorithm!r} in stage {index} (expected 'MH' or 'DAMH')")

def check_stage_list(list_of_stages) -> None:
    """
    Refuse a stage list that holds something other than ``Stage`` objects, at construction
    time and with a message that names the fix (2026-09-22). Without it, a proposal spec
    appended in place of a stage surfaced only inside ``run()`` as
    ``AttributeError: 'RandomWalk' object has no attribute 'algorithm'``.
    """
    from surrDAMH import proposals as _proposals
    if isinstance(list_of_stages, Stage):
        raise TypeError("list_of_stages must be a list of Stage objects, got a single Stage; wrap it: [stage]")
    for i, item in enumerate(list_of_stages):
        if isinstance(item, Stage):
            continue
        hint = ""
        if isinstance(item, (_proposals.RandomWalk, _proposals.PCN, _proposals.Hamiltonian, _proposals.Block,
                             _proposals.Mixture)):
            hint = f"; a proposal is not a stage, wrap it: Stage(proposal={item!r}, max_evaluations=...)"
        raise TypeError(f"list_of_stages[{i}] is a {type(item).__name__}, not a surrDAMH.Stage{hint}")


def _needs_surrogate(stage: Stage) -> bool:
    return stage.algorithm == "DAMH" or stage.use_only_surrogate or stage.proposal_needs_gradients()


def wasted_snapshot_notes(stages: list) -> list[str]:
    """
    One note per stage that still streams snapshots to the collector although no stage from
    there on will ever pick up a retrained surrogate (2026-09-22, found by the GRF scheme study:
    the frozen final DAMH stage of an RBF/KD-tree run took 2-3x longer than the retraining stage,
    because the collector kept refitting on every 2000 new snapshots and the samplers stalled on
    their snapshot queue). The snapshots are not useless in every case -- a later run may reuse
    them through ``SurrogateRestart(mode="data")`` -- so this only tells the user, it changes nothing.
    """
    notes = []
    for i, stage in enumerate(stages):
        if not stage.send_snapshots_to_collector:
            continue
        later_pickup = any(_needs_surrogate(s) and bool(s.surrogate_model_updates) for s in stages[i:])
        later_first_use = any(_needs_surrogate(s) for s in stages[i + 1:]) and not any(_needs_surrogate(s) for s in stages[:i + 1])
        if _needs_surrogate(stage) and not stage.surrogate_model_updates and not later_pickup and not later_first_use:
            notes.append(f"stage {i} ({stage.name or stage.algorithm}): surrogate frozen and no later stage retrains, yet "
                         "send_snapshots_to_collector=True -- the collector will keep retraining a surrogate nobody "
                         "uses (slow for RBF/KD-tree); set send_snapshots_to_collector=False unless you want these "
                         "snapshots for a later SurrogateRestart(mode='data')")
    return notes
