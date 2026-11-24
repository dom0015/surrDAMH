#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone, single-chain sampling runner (no MPI orchestration); the internal engine of
``surrDAMH.Problem.run_sampling_local`` (scripts call that method, not ``run_local``).

``run_local()`` performs the same per-stage loop as
``surrDAMH.process_SAMPLER.run_SAMPLER``, but wires the in-process adapters from
``surrDAMH.modules.algorithm_interfaces_local`` instead of the MPI ones:

- the forward model is called directly (``LocalSolverAdapter``),
- snapshots are consumed in process (``LocalSurrogateManager``) instead of being
  sent to a collector process,
- surrogate evaluators are handed over in memory.

Single-chain semantics: the local chain corresponds to ``rank_world = 0`` of an
MPI run, and the proposal / algorithm seeds are computed with the same formula
(``seed0 = 10*(no_stages*rank_world + i)`` with ``rank_world = 0``), so a local
run reproduces chain 0 of an MPI run with the same configuration and the same
initial sample.

Continuation works in both directions: every stage's last sample is written to
``sampling_output/last_sample/<stage>/rank0000.npz`` like ``run_SAMPLER`` does, and
``initial_sample_type="continued"`` reads chain 0 of the source run.

Not covered here (MPI / collector territory, unchanged):
- multi-chain pooling of an adaptive proposal's and of the posterior statistics (one chain: the
  pooling formula runs on a single row),
- solver pools and spawned solver processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, cast

import numpy as np

from surrDAMH.configuration import Configuration
from surrDAMH.distributions.parent import Distribution, rvs_with_generator
from surrDAMH.distributions.normal import standardize_prior
from surrDAMH.modules import algorithms as alg
from surrDAMH.modules import lhs_normal as lhs
from surrDAMH.modules.algorithm_interfaces_local import (LocalEvaluatorProvider,
                                                         LocalSolverAdapter,
                                                         LocalSurrogateManager)
from surrDAMH.modules.continuation import (describe_initial_sample_type, initial_posterior_statistics,
                                           record_posterior_statistics, save_carry_over, save_last_sample,
                                           discount_burn_in_statistics)
from surrDAMH.modules.manifest import (build_run_manifest, finalize_run_manifest,
                                       write_reference_covs, write_run_manifest)
from surrDAMH.modules.proposal_builder import build_exact_step_proposal, build_proposal
from surrDAMH.modules.seeds import (EXACT_PROPOSAL_SEED_OFFSET, EXACT_STEP_SEED_OFFSET,
                                    INSTALLATION_SEED_OFFSET, conf_seed_offset, initial_sample_seed, seed_no_stages,
                                    stage_seed0)
from surrDAMH.modules.torch_threads import apply_torch_threads
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage, stage_name, check_stage_list
from surrDAMH.surrogates.parent import (Evaluator, Updater,
                                        apply_output_normalization_from_likelihood)

LOCAL_RANK_WORLD = 0  # a local run behaves like chain 0 of an MPI run


@dataclass
class StageResult:
    """Outcome of one sampling stage of a local run."""

    name: str
    stage: Stage
    current: alg.Sample  # last state of the chain in this stage
    counter_accepted: int
    counter_rejected: int
    counter_prerejected: int
    counter_out_of_bounds: int = 0  # proposals outside the prior bound, rejected unevaluated (S0)
    # S2 (2026-10-09), DAMH stages only: exact steps (all / accepted), audited pre-rejected
    # proposals and the audits with log L - log L~ > AUDIT_HIDDEN_NATS
    counter_exact_steps: int = 0
    counter_exact_accepted: int = 0
    counter_audited: int = 0
    counter_audit_hidden: int = 0
    # S3 (2026-10-09): evaluators averaged into the installed one (Stage.polyak_averaging), 0 when off
    counter_polyak_updates: int = 0
    # 2026-10-23 (Stage.installation): committed installs / versions received during the stage
    # (both without the stage-start one); 0 when no rule is set
    counter_installations: int = 0
    counter_versions_received: int = 0


@dataclass
class SamplingResult:
    """Outcome of a local sampling run (one chain, all stages in order)."""

    stage_results: List[StageResult] = field(default_factory=list)

    @property
    def final_sample(self) -> alg.Sample | None:
        """Last state of the chain after the last stage."""
        if not self.stage_results:
            return None
        return self.stage_results[-1].current

    @property
    def by_stage_name(self) -> dict[str, StageResult]:
        """Stage results keyed by the stage name assigned by the runner."""
        return {result.name: result for result in self.stage_results}

    def __len__(self) -> int:
        return len(self.stage_results)

    def __getitem__(self, index: int) -> StageResult:
        return self.stage_results[index]


def _get_initial_sample(conf: Configuration, prior: Distribution, no_stages: int) -> alg.Sample:
    """Initial sample of the local chain; mirrors ``run_SAMPLER`` for rank 0.

    The ``rvs``-based branches draw from the same per-rank generator as ``run_SAMPLER``
    (``initial_sample_seed(no_stages, 0)``, G4), so chain-0 reproduction also holds for
    ``initial_sample_type="prior"``/``"user_specified"``.
    """
    generation_offset = conf_seed_offset(conf)
    generator = np.random.default_rng(initial_sample_seed(no_stages, LOCAL_RANK_WORLD) + generation_offset)
    if conf.initial_sample_type == "lhs":
        initial_samples = lhs.lhs_normal(loc=prior.mean, scale=conf.lhs_scale, n=conf.no_samplers,
                                         seed=generation_offset)
        return alg.Sample(parameters=initial_samples[LOCAL_RANK_WORLD])
    if conf.initial_sample_type == "user_specified":
        assert conf.initial_samples_distribution is not None, "if initial_sample_type == 'user_specified', initial_samples_distribution must be specified"
        return alg.Sample(parameters=rvs_with_generator(conf.initial_samples_distribution, generator))
    if conf.initial_sample_type == "continued":
        assert conf.continued_samples is not None, "continued_samples must be populated by Configuration when initial_sample_type == 'continued'"
        return alg.Sample(parameters=conf.continued_samples[LOCAL_RANK_WORLD])
    return alg.Sample(parameters=rvs_with_generator(prior, generator))


def run_local(conf: Configuration, prior: Distribution, likelihood: Distribution, stages: List[Stage],
              solver: Solver, updater: Updater | None = None,
              evaluator: Evaluator | None = None, *, problem: Any = None,
              initial_carry_over: dict | None = None, initial_sample_is_carried_over: bool = False,
              lineage: dict | None = None, auto: dict | None = None,
              error_model_heldout: tuple | None = None) -> SamplingResult:
    """
    Run all sampling stages of a single chain in one process (no MPI roles).

    Internal engine of ``surrDAMH.Problem.run_sampling_local`` (2026-10-08); not exported from
    the package any more. Scripts use ``problem.run_sampling_local(conf, stages, ...)``, which
    resolves the problem sizes into ``conf`` and loads continued samples before calling this.

    Args:
        conf: configuration; ``use_collector`` and ``use_solvers_pool`` must be
            ``False``, because the local runner replaces both roles.
        prior: prior distribution.
        likelihood: likelihood.
        stages: sampling stages, executed in the given order.
        solver: forward model, called directly in this process.
        updater: optional surrogate updater; if given, snapshots are used to
            train the surrogate in process (``LocalSurrogateManager``) and the
            resulting evaluator is handed to DAMH stages.
        evaluator: optional fixed surrogate evaluator, used when no ``updater``
            is given (read-only, never retrained).
        problem: the calling ``surrDAMH.Problem``, if any: its ``describe()`` is printed with
            the settings and its resolved sizes are recorded under ``"problem"`` in the manifest.
        initial_carry_over: merged proposal carry-over of the earlier runs of a lineage; seeds
            the hand-over dict of the stage loop (``SamplingRun.continue_sampling_local``).
        initial_sample_is_carried_over: A30 flag of the first stage (the initial state was
            already written by the previous run).
        lineage: the manifest's ``"lineage"`` entry of a continued run (``None``: a plain run,
            no entry is written).
        auto: the manifest's ``"auto"`` entry of an automatic run (``Problem.run_sampling_local_auto``;
            ``None``: no entry is written).
        error_model_heldout: ``(parameters, observations)`` of a held-out set pooled with the
            snapshots for the surrogate error model (S1; ``run_sampling_local_auto`` passes its set).

    Returns:
        ``SamplingResult`` with one ``StageResult`` per stage.
    """
    check_stage_list(stages)
    prior = standardize_prior(prior)  # same internal space as Problem (2026-09-22); no-op for a Problem's prior
    if conf.use_collector or conf.use_solvers_pool:
        raise ValueError("run_local() requires a configuration with use_collector=False and use_solvers_pool=False "
                         "(the local runner replaces the collector and the solvers pool)")
    # continued samples (idempotent; Problem.run_sampling_local has normally loaded them already)
    conf.load_continuation()
    if updater is not None and evaluator is not None:
        raise ValueError("run_local() accepts either 'updater' (surrogate is trained in process) or 'evaluator' "
                         "(fixed surrogate), not both")

    # Configuration.torch_threads (WS4/2026-09-18): before anything evaluates/trains a network
    # and before the run manifest is built at the end of this function (so
    # manifest["environment"]["torch_num_threads"] records the effective value).
    apply_torch_threads(conf)

    # effective settings, once (WS5); same block as Problem.run_sampling() prints on rank 0 (debug)
    print(conf.describe(), flush=True)
    if problem is not None:
        print(problem.describe(), flush=True)
    for i, stage in enumerate(stages):
        print(stage.describe(int(getattr(conf, "stage_index_offset", 0) or 0) + i), flush=True)

    observation_provider = LocalSolverAdapter(solver)

    surrogate_manager: LocalSurrogateManager | None = None
    evaluator_provider: LocalSurrogateManager | LocalEvaluatorProvider | None = None
    if updater is not None:
        updater.set_use_gradients(conf.use_surrogate_gradients)
        # WS6: same hook as Problem.run_sampling -- an updater configured with
        # output_normalization="likelihood" takes its statistics from the likelihood here,
        # before any snapshot is added.
        apply_output_normalization_from_likelihood(updater, likelihood)
        surrogate_manager = LocalSurrogateManager(
            updater=updater,
            min_snapshots_initial=conf.min_snapshots_initial,
            min_snapshots_to_update=conf.min_snapshots_to_update,
            initial_snapshots=updater.get_initial_snapshots(),
            error_model_heldout=error_model_heldout,
            error_model_from_snapshots=any(bool(getattr(stage, "surrogate_error_model", False))
                                           for stage in stages),
        )
        evaluator_provider = surrogate_manager
    elif evaluator is not None:
        evaluator_provider = LocalEvaluatorProvider(evaluator)

    no_stages = len(stages)
    # lineage numbering (continue_sampling_local); 0 / len(stages) for a plain run
    stage_index_offset = int(getattr(conf, "stage_index_offset", 0) or 0)
    no_stages_seed = seed_no_stages(getattr(conf, "no_stages_lineage", None), no_stages)
    initial_sample = _get_initial_sample(conf, prior, no_stages_seed)
    print(f"Local sampler started with {describe_initial_sample_type(conf)} initial sample"
          + (f": {initial_sample.parameters}" if conf.debug else ""), flush=True)
    # bounded prior (S0): the chain must start inside the box
    alg.check_initial_sample_in_box(prior, initial_sample.parameters, f"chain {LOCAL_RANK_WORLD} (local run)")

    result = SamplingResult()
    # merged carry-over of the adaptive stages so far, exactly as in process_SAMPLER
    carried: dict = dict(initial_carry_over) if initial_carry_over else {}
    # A30 (see AlgorithmBase's docstring); set exactly as in process_SAMPLER
    initial_sample_is_carried_over = bool(initial_sample_is_carried_over)
    if initial_carry_over:
        for key, value in sorted(initial_carry_over.items()):
            print("Local sampler - carry-over from the previous run", key + ":",
                  np.asarray(value, dtype=float).ravel().tolist(), flush=True)
    # C1: the chain's persistent posterior statistics, exactly as in process_SAMPLER
    posterior_statistics = initial_posterior_statistics(carried, conf.no_parameters)
    proposal_resolution: list[dict] = []

    for i, stage in enumerate(stages):
        i_global = stage_index_offset + i
        seed0 = (stage_seed0(no_stages_seed, LOCAL_RANK_WORLD, i_global)
                 + conf_seed_offset(conf))

        statistics_n_start = int(posterior_statistics.n)
        posterior_statistics.begin_stage()  # as in process_SAMPLER
        proposal = build_proposal(stage=stage, conf=conf, prior=prior, seed=seed0+1,
                                  carried=carried, stage_index=i_global, statistics=posterior_statistics)
        # S2: the exact step's own random walk (seed0 + 5), only when the stage uses it; or its prior
        # proposal (Stage.exact_step_proposal="prior", 2026-10-23) on the same stream
        exact_proposal = None
        if stage.algorithm == "DAMH" and stage.exact_step_probability > 0.0:
            exact_proposal = build_exact_step_proposal(conf=conf, prior=prior, seed=seed0 + EXACT_PROPOSAL_SEED_OFFSET,
                                                       carried=carried, stage_index=i_global,
                                                       statistics=posterior_statistics,
                                                       scale=stage.exact_step_scale,
                                                       kind=stage.exact_step_proposal)

        # choice of services for this stage (mirrors process_SAMPLER):
        snapshot_collector_stage = surrogate_manager if stage.send_snapshots_to_collector else None
        evaluator_provider_stage = None
        if stage.algorithm == "DAMH" or stage.proposal_needs_gradients():
            assert evaluator_provider is not None, ("stage requires a surrogate model; pass 'updater' or 'evaluator' "
                                                    "to run_local()")
            evaluator_provider_stage = evaluator_provider
        if stage.use_only_surrogate:
            assert evaluator_provider is not None, "use_only_surrogate is True but no surrogate has been constructed yet"
            assert evaluator_provider.evaluator is not None, "use_only_surrogate is True but no surrogate has been constructed yet"
            observation_provider_stage: Any = LocalSolverAdapter(evaluator_provider.evaluator.as_solver())
        else:
            observation_provider_stage = observation_provider

        stage.name = stage_name(stage, i_global)
        alg_class = alg.Algorithm_MH if stage.algorithm == "MH" else alg.Algorithm_DAMH

        alg_instance = alg_class(proposal=proposal,
                                 observation_provider=cast(Any, observation_provider_stage),
                                 snapshot_collector=cast(Any, snapshot_collector_stage),
                                 evaluator_provider=cast(Any, evaluator_provider_stage),
                                 conf=conf,
                                 stage=stage,
                                 prior=prior,
                                 likelihood=likelihood,
                                 initial_sample=initial_sample,
                                 rank_world=LOCAL_RANK_WORLD,
                                 seed=seed0+2,
                                 initial_sample_is_carried_over=initial_sample_is_carried_over,
                                 exact_step_seed=seed0 + EXACT_STEP_SEED_OFFSET,
                                 exact_proposal=exact_proposal,
                                 posterior_statistics=posterior_statistics,
                                 # 2026-10-23: coins of Stage.installation=RandomisedInstallation
                                 installation_seed=seed0 + INSTALLATION_SEED_OFFSET)
        alg_instance.run()

        # C1: the "pooling" of the posterior statistics over one chain (the same stage-end code as
        # process_SAMPLER applies to its Allgather buffer of increments, here with a single row, so
        # the carried statistics equal those of a one-sampler MPI run)
        posterior_statistics.finish_stage(posterior_statistics.stage_increment_vector()[None, :])

        # carry-over of the adapted proposal for the next stage (2026-09-20). One chain, so the
        # "pooling" has a single row: ``set_pooled_state`` then keeps this chain's own adapted
        # state exactly, which is what makes a local run reproduce chain 0 of a one-sampler MPI
        # run (an MPI run with several samplers pools their statistics and gets a different,
        # better, carry-over -- as it did before, when it averaged their covariances).
        stage_carry_over: dict = {}
        summary: dict = {}
        if stage.adaptive:
            buf = np.ascontiguousarray(proposal.adapted_state(), dtype=np.float64)
            proposal.set_pooled_state(buf[None, :])
            stage_carry_over = proposal.carry_over()
            summary = proposal.adapted_summary()
        # C1b: burn-in discount of the statistics, exactly as in process_SAMPLER
        statistics_discounted_from_n = discount_burn_in_statistics(stage, posterior_statistics, summary)
        record_posterior_statistics(stage_carry_over, summary, posterior_statistics)  # C1, every stage
        carried.update(stage_carry_over)
        # same file as process_SAMPLER writes from sampler rank 0 (2026-09-21); a local
        # run has exactly one chain, so there is no rank to pick among
        save_carry_over(conf, stage.name, stage_carry_over, summary)
        proposal_resolution.append({"name": stage.name,
                                    "posterior_statistics_n_start": statistics_n_start,
                                    "posterior_statistics_n_end": int(posterior_statistics.n),
                                    "posterior_statistics_discounted_from_n": statistics_discounted_from_n,
                                    **getattr(proposal, "resolution", {}),
                                    # study 29: the fixed exact random walk (Stage.exact_step_scale) only
                                    **getattr(exact_proposal, "resolution", {})})

        # initial sample for the next stage (after a use_only_surrogate stage its surrogate
        # observations are dropped so that the next stage re-evaluates it exactly, finding A11):
        if not stage.is_excluded:
            initial_sample = alg.sample_carried_to_next_stage(alg_instance.current, stage)
        # A30: the sample handed to the next stage was written by this stage's samples file iff
        # this stage wrote one (same rule as process_SAMPLER, including the is_excluded case)
        initial_sample_is_carried_over = stage.save_to_file
        # persist this stage's last sample so another run (local or MPI) can continue from it,
        # exactly as run_SAMPLER does for every rank:
        save_last_sample(conf, stage.name, LOCAL_RANK_WORLD, alg_instance.current.parameters)

        assert stage.name is not None
        result.stage_results.append(StageResult(name=stage.name,
                                                stage=stage,
                                                current=alg_instance.current,
                                                counter_accepted=alg_instance.counter_accepted,
                                                counter_rejected=alg_instance.counter_rejected,
                                                counter_prerejected=alg_instance.counter_prerejected,
                                                counter_out_of_bounds=alg_instance.counter_out_of_bounds,
                                                counter_exact_steps=alg_instance.counter_exact_steps,
                                                counter_exact_accepted=alg_instance.counter_exact_accepted,
                                                counter_audited=alg_instance.counter_audited,
                                                counter_audit_hidden=alg_instance.counter_audit_hidden,
                                                counter_polyak_updates=alg_instance.counter_polyak_updates,
                                                counter_installations=(alg_instance.counter_installations
                                                                       if stage.installation is not None else 0),
                                                counter_versions_received=(alg_instance.counter_versions_received
                                                                           if stage.installation is not None else 0)))
        print("Stage", stage.name, "finished - acc/rej/prerej samples:", alg_instance.counter_accepted,
              alg_instance.counter_rejected, alg_instance.counter_prerejected,
              "- non-finite proposals:", alg_instance.counter_nonfinite_proposals,
              "- refused non-finite evaluators:", alg_instance.counter_nonfinite_evaluators,
              "- out-of-bounds proposals:", alg_instance.counter_out_of_bounds,
              f"- exact steps: {alg_instance.counter_exact_accepted}/{alg_instance.counter_exact_steps} accepted",
              f"- audited: {alg_instance.counter_audited} (hidden: {alg_instance.counter_audit_hidden})"
              + (f" - polyak updates: {alg_instance.counter_polyak_updates}" if stage.polyak_averaging else "")
              + (f" - installations: {alg_instance.counter_installations}/{alg_instance.counter_versions_received} versions received" if stage.installation is not None else "")
              + (f" - tempered skipped: {alg_instance.proposal.tempered_skipped}"
                 if getattr(alg_instance.proposal, "tempering_on", False) else ""),
              flush=True)

    if evaluator_provider is not None:
        evaluator_provider.close()

    # run manifest (WS4, library_notes/09_improvement_plan.md §0 principle 4): written after the
    # stage loop so stage.name (assigned above) is already correct; must never abort a run, so
    # any failure here is a printed warning, not an exception.
    try:
        manifest = build_run_manifest(
            conf, stages, prior, likelihood, runner="local",
            solver_instance=solver, surrogate_updater=updater, surrogate_evaluator=evaluator,
            # same snapshot as Problem.run_sampling uses; run_local() never mutates the flag, so
            # requested == effective here (there is also no cross-rank check to run: one process)
            mpi_layout=None, use_surrogate_gradients_requested=conf.use_surrogate_gradients_requested)
        if problem is not None:
            manifest["problem"] = problem._manifest_entry()
        if lineage is not None:  # continued runs only; a plain run's manifest is unchanged
            manifest["lineage"] = lineage
        if auto is not None:  # automatic runs only
            manifest["auto"] = auto
        write_reference_covs(conf.output_dir, stages, manifest)  # generalized pCN matrices (2026-11-24)
        write_run_manifest(conf.output_dir, manifest)
        stage_counters = [{"name": r.name, "counter_accepted": r.counter_accepted,
                           "counter_rejected": r.counter_rejected,
                           "counter_prerejected": r.counter_prerejected} for r in result.stage_results]
        finalize_run_manifest(conf.output_dir, extra={"stage_counters": stage_counters,
                                                      "proposal_resolution": proposal_resolution})
    except Exception as exc:
        print(f"WARNING: failed to write/finalize run manifest: {exc}", flush=True)

    return result


__all__ = ["run_local", "SamplingResult", "StageResult"]
