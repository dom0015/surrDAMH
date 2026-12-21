#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from typing import Any, List, cast

import numpy as np
from surrDAMH.modules.mpi_import import MPI

from surrDAMH.configuration import Configuration
from surrDAMH.distributions.parent import Distribution, rvs_with_generator
from surrDAMH.modules.algorithm_interfaces_local import LocalEvaluatorProvider
from surrDAMH.modules.algorithm_interfaces_mpi import (MpiEvaluatorProvider,
                                                       MpiSnapshotSink,
                                                       MpiSolverPoolObservationProvider)
from surrDAMH.modules.communication import recv_initial_surrogate_availability
from surrDAMH.modules import algorithms as alg
from surrDAMH.modules import lhs_normal as lhs
from surrDAMH.modules.proposal_builder import build_exact_step_proposal, build_proposal
from surrDAMH.modules.seeds import (EXACT_PROPOSAL_SEED_OFFSET, EXACT_STEP_SEED_OFFSET,
                                    INSTALLATION_SEED_OFFSET, conf_seed_offset, initial_sample_seed, seed_no_stages,
                                    stage_seed0)
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage, stage_name
from surrDAMH.surrogates.parent import Evaluator
from surrDAMH.modules.continuation import (describe_initial_sample_type, initial_posterior_statistics,
                                           record_posterior_statistics, save_carry_over, save_last_sample,
                                           discount_burn_in_statistics)


def run_SAMPLER(conf: Configuration, prior: Distribution, likelihood: Distribution, list_of_stages: List[Stage],
                solver_instance: Solver | None, surrogate_evaluator: Evaluator | None,
                initial_carry_over: dict | None = None, initial_sample_is_carried_over: bool = False):
    """
    Sampler role: run every stage of this rank's chain.

    ``initial_carry_over`` (merged ``Proposal.carry_over()`` of earlier runs of a lineage) seeds
    the hand-over dict every stage's proposal builder consumes, and
    ``initial_sample_is_carried_over`` tells the FIRST stage that its initial state was already
    written by the previous run. Both are set by ``SamplingRun.continue_sampling`` only; the
    defaults describe a plain run. ``conf.stage_index_offset`` / ``conf.no_stages_lineage`` shift
    the stage names and seeds of a continued run (``modules/seeds.py``).
    """
    comm_world = MPI.COMM_WORLD
    rank_world = comm_world.Get_rank()
    comm_sampler = comm_world.Split(color=0, key=rank_world)

    if conf.use_solvers_pool:
        commSolver = MpiSolverPoolObservationProvider(conf=conf)  # communication among solvers
    else:
        commSolver = solver_instance

    # initialization of communicators between sampler and collector:
    if conf.use_collector:
        assert conf.rank_collector is not None, "use_collector is True, but rank_collector is None"
        commEvaluator = MpiEvaluatorProvider.from_rank_collector(
            rank_collector=conf.rank_collector,
            max_buffer_size=conf.max_buffer_size,
            request_initial_evaluator=True,
        )
        commSnapshot = MpiSnapshotSink.from_rank_collector(
            rank_collector=conf.rank_collector,
            max_sampler_isend_requests=conf.max_sampler_isend_requests,
        )
    else:
        commEvaluator = LocalEvaluatorProvider(surrogate_evaluator) if surrogate_evaluator is not None else None
        commSnapshot = None

    no_stages = len(list_of_stages)
    # lineage numbering (continue_sampling); 0 / len(list_of_stages) for a plain run
    stage_index_offset = int(getattr(conf, "stage_index_offset", 0) or 0)
    no_stages_seed = seed_no_stages(getattr(conf, "no_stages_lineage", None), no_stages)

    # choice of initial sample:
    generation_offset = conf_seed_offset(conf)
    initial_sample_generator = np.random.default_rng(initial_sample_seed(no_stages_seed, rank_world)
                                                     + generation_offset)
    if conf.initial_sample_type == "lhs":
        initial_samples = lhs.lhs_normal(loc=prior.mean, scale=conf.lhs_scale, n=conf.no_samplers,
                                         seed=generation_offset)
        initial_sample = alg.Sample(parameters=initial_samples[rank_world])
    elif conf.initial_sample_type == "user_specified":
        assert conf.initial_samples_distribution is not None, "if initial_sample_type == 'user_specified', initial_samples_distribution must be specified"
        initial_sample = alg.Sample(parameters=rvs_with_generator(conf.initial_samples_distribution,
                                                                  initial_sample_generator))
    elif conf.initial_sample_type == "continued":
        assert conf.continued_samples is not None, "continued_samples must be populated by Configuration when initial_sample_type == 'continued'"
        initial_sample = alg.Sample(parameters=conf.continued_samples[rank_world])
    else:
        initial_sample = alg.Sample(parameters=rvs_with_generator(prior, initial_sample_generator))
    print(f"Sampler at rank {rank_world} started with {describe_initial_sample_type(conf)} initial sample"
          + (f": {initial_sample.parameters}" if conf.debug else ""), flush=True)
    # bounded prior: the chain must start inside the box (RuntimeError -> job-wide abort)
    alg.check_initial_sample_in_box(prior, initial_sample.parameters, f"chain {rank_world} (sampler rank {rank_world})")

    # Merged carry-over of every adaptive stage so far, keyed by Stage field name
    # ("scale", "beta", "step_size" -- the spec step fields); consumed by build_proposal
    # for every stage field left None.
    carried: dict = dict(initial_carry_over) if initial_carry_over else {}
    # True once a previous stage has written this chain's current state to its samples
    # file, so the next stage must not count that state again in its first row (for the first
    # stage of a continued run: the previous run's last stage wrote it).
    initial_sample_is_carried_over = bool(initial_sample_is_carried_over)
    if initial_carry_over:
        for key, value in sorted(initial_carry_over.items()):
            print('Sampler at rank', rank_world, 'carry-over from the previous run', key + ':',
                  np.asarray(value, dtype=float).ravel().tolist(), flush=True)
    # The chain's ONE persistent posterior-statistics object -- updated by every
    # stage, pooled over the samplers at every stage end, carried to the next stage and run
    posterior_statistics = initial_posterior_statistics(carried, conf.no_parameters)
    # what each stage resolved at run time (Hamiltonian mass source, integration time, dual
    # averaging continued or not, statistics count); returned to Problem.run_sampling (manifest)
    proposal_resolution: list[dict] = []

    first_stage = list_of_stages[0]
    first_stage_needs_surrogate = (first_stage.algorithm == "DAMH"
                                   or first_stage.proposal_needs_gradients())
    if conf.use_collector:
        # start-up handshake, counterpart of the send in process_COLLECTOR:
        # every sampler consumes exactly one message here, whether or not it needs a surrogate.
        assert conf.rank_collector is not None
        collector_can_provide_evaluator = recv_initial_surrogate_availability(conf.rank_collector)
        if first_stage_needs_surrogate and not collector_can_provide_evaluator:
            raise RuntimeError(
                "The first stage requires a surrogate model (DAMH algorithm or Hamiltonian proposal), but the"
                " collector cannot provide one: it has no pretrained surrogate and fewer than"
                f" min_snapshots_initial={conf.min_snapshots_initial} preloaded snapshots, while new snapshots"
                " can only be produced by the samplers themselves - the run would deadlock. Start with an MH"
                " stage, pass initial_snapshots, use a pretrained/restored surrogate updater, or lower"
                " min_snapshots_initial.")

    for i, stage in enumerate(list_of_stages):
        i_global = stage_index_offset + i
        seed0 = stage_seed0(no_stages_seed, rank_world, i_global) + generation_offset

        # choice of proposal distribution for this stage:
        statistics_n_start = int(posterior_statistics.n)
        # remember the (rank-identical) statistics at the stage start; the stage end pools only the
        # increments (states of this stage) on top of it, so the shared history is counted once
        posterior_statistics.begin_stage()
        my_Prop = build_proposal(stage=stage, conf=conf, prior=prior, seed=seed0+1,
                                 carried=carried, stage_index=i_global, statistics=posterior_statistics)
        # the exact step's own random walk (seed0 + 5), only when the stage uses it; or its prior
        # proposal (Stage.exact_step_proposal="prior") on the same stream
        exact_proposal = None
        if stage.algorithm == "DAMH" and stage.exact_step_probability > 0.0:
            exact_proposal = build_exact_step_proposal(conf=conf, prior=prior, seed=seed0 + EXACT_PROPOSAL_SEED_OFFSET,
                                                       carried=carried, stage_index=i_global,
                                                       statistics=posterior_statistics,
                                                       scale=stage.exact_step_scale,
                                                       kind=stage.exact_step_proposal)

        # choice of communicators for this stage:
        if stage.send_snapshots_to_collector:
            commSnapshot_stage = commSnapshot
        else:
            commSnapshot_stage = None
        if stage.algorithm == 'DAMH':  # or stage.use_only_surrogate:
            # the stage evaluates surrogate model
            # assert i > 0, "initial stage cannot use surrogate model"
            assert commEvaluator is not None
            commEvaluator_stage = commEvaluator
        else:
            commEvaluator_stage = None
        if stage.proposal_needs_gradients():
            # a gradient-needing proposal (Hamiltonian family, or a block proposal containing
            # one) is driven by the surrogate's gradients, so it needs the evaluator even in an
            # MH stage; with Stage.surrogate_model_updates=True the stage keeps re-polling it
            # for a newer one
            assert commEvaluator is not None
            commEvaluator_stage = commEvaluator
        if stage.use_only_surrogate:
            assert commEvaluator is not None, "use_only_surrogate is True but no surrogate has been constructed yet"
            assert commEvaluator.evaluator is not None, "use_only_surrogate is True but no surrogate has been constructed yet"
            commSolver_stage = commEvaluator.evaluator.as_solver()
        else:
            commSolver_stage = commSolver

        # choice of algorithm for this stage (stage_name raises for an unknown algorithm):
        stage.name = stage_name(stage, i_global)
        alg_class = alg.Algorithm_MH if stage.algorithm == 'MH' else alg.Algorithm_DAMH

        # run sampling algorithm:
        alg_instance = alg_class(proposal=my_Prop,
                                 observation_provider=cast(Any, commSolver_stage),
                                 snapshot_collector=cast(Any, commSnapshot_stage),
                                 evaluator_provider=cast(Any, commEvaluator_stage),
                                 conf=conf,
                                 stage=stage,
                                 prior=prior,
                                 likelihood=likelihood,
                                 initial_sample=initial_sample,
                                 rank_world=rank_world,
                                 seed=seed0+2,
                                 initial_sample_is_carried_over=initial_sample_is_carried_over,
                                 exact_step_seed=seed0 + EXACT_STEP_SEED_OFFSET,
                                 exact_proposal=exact_proposal,
                                 posterior_statistics=posterior_statistics,
                                 # coins of Stage.installation=RandomisedInstallation
                                 installation_seed=seed0 + INSTALLATION_SEED_OFFSET)
        alg_instance.run()

        # Pool the posterior statistics of all chains at EVERY stage end (one Allgather of a
        # fixed-length vector, 1 + d + d^2, on every sampler rank: this stage's INCREMENT) and
        # install start (+) increment_1 (+) ... (+) increment_R in place, before the adaptive
        # hand-over below reads them (pooling the full objects would count the shared start R times)
        buf = np.ascontiguousarray(posterior_statistics.stage_increment_vector(), dtype=np.float64)
        all_statistics = np.empty((conf.no_samplers, buf.size), dtype=np.float64)
        comm_sampler.Allgather(buf, all_statistics)
        posterior_statistics.finish_stage(all_statistics)

        # cross-rank hand-over of the adapted proposal: the chains exchange the SUFFICIENT
        # STATISTICS of their adaptation (``adapted_state()``: a fixed-length float64 vector, so
        # the buffer shape can never disagree between ranks) and every rank combines the same
        # pooled state, instead of averaging per-rank covariances (Craiu et al. 2009; Solonen et
        # al. 2012). The resulting carry-over is identical on every rank, so the next stage
        # starts from the same proposal everywhere.
        stage_carry_over: dict = {}
        summary: dict = {}
        if stage.adaptive:
            buf = np.ascontiguousarray(my_Prop.adapted_state(), dtype=np.float64)
            all_states = np.empty((conf.no_samplers, buf.size), dtype=np.float64)
            comm_sampler.Allgather(buf, all_states)
            my_Prop.set_pooled_state(all_states)
            stage_carry_over = my_Prop.carry_over()
            summary = my_Prop.adapted_summary()
        # After a burn-in stage, the pooled statistics keep only max(100, 10 d) states' weight
        # (mean and covariance unchanged); identical on every rank (they all pooled the same rows)
        statistics_discounted_from_n = discount_burn_in_statistics(stage, posterior_statistics, summary)
        # Every stage hands on the pooled posterior statistics (carried dict + carry_over file)
        record_posterior_statistics(stage_carry_over, summary, posterior_statistics)
        if conf.debug:
            for key, value in sorted(stage_carry_over.items()):
                print('Stage', alg_instance.stage.name, 'at MPI rank', rank_world,
                      'carry-over', key + ':',
                      np.asarray(value, dtype=float).ravel().tolist(), flush=True)
        carried.update(stage_carry_over)
        # persisted once, by sampler rank 0 -- every rank pooled to the identical state
        # so a per-rank file would only duplicate it; written for every stage
        if comm_sampler.Get_rank() == 0:
            save_carry_over(conf, alg_instance.stage.name, stage_carry_over, summary)
        proposal_resolution.append({"name": alg_instance.stage.name,
                                    "posterior_statistics_n_start": statistics_n_start,
                                    "posterior_statistics_n_end": int(posterior_statistics.n),
                                    "posterior_statistics_discounted_from_n": statistics_discounted_from_n,
                                    **getattr(my_Prop, "resolution", {}),
                                    # the fixed exact random walk (Stage.exact_step_scale) only
                                    **getattr(exact_proposal, "resolution", {})})

        # set initial sample for next stage (after a use_only_surrogate stage its surrogate
        # observations are dropped so that the next stage re-evaluates it exactly):
        if not stage.is_excluded:
            initial_sample = alg.sample_carried_to_next_stage(alg_instance.current, stage)
        # whichever sample the next stage starts from -- this stage's final state, or (with
        # is_excluded) the state this stage started from -- was written by this stage's samples
        # file iff it wrote one at all; the local runner sets the same flag the same way.
        initial_sample_is_carried_over = stage.save_to_file
        # persist this stage's last sample so another experiment can continue from it
        save_last_sample(conf, stage.name, rank_world, alg_instance.current.parameters)

        # terminate communicators between sampler and collector if they will not be used later:
        following_DAMH = [list_of_stages[j].algorithm == "DAMH" for j in range(i+1, no_stages)]
        following_onlySurr = [list_of_stages[j].use_only_surrogate for j in range(i+1, no_stages)]
        following_hamiltonian = [list_of_stages[j].proposal_needs_gradients() for j in range(i+1, no_stages)]
        stages_will_use_surrogate = any(following_DAMH) or any(following_onlySurr) or any(following_hamiltonian)
        if commSnapshot is not None:
            if stages_will_use_surrogate:
                pass
            else:
                assert commEvaluator is not None
                commEvaluator.get_evaluator_and_terminate()
                commSnapshot.terminate()
                commSnapshot = None

        # stage finished, wait for all samplers:
        print('Stage', alg_instance.stage.name, 'at MPI rank', rank_world, 'finished - acc/rej/prerej samples:',
              alg_instance.counter_accepted, alg_instance.counter_rejected, alg_instance.counter_prerejected,
              '- non-finite proposals:', alg_instance.counter_nonfinite_proposals,
              '- refused non-finite evaluators:', alg_instance.counter_nonfinite_evaluators,
              '- out-of-bounds proposals:', alg_instance.counter_out_of_bounds,
              f'- exact steps: {alg_instance.counter_exact_accepted}/{alg_instance.counter_exact_steps} accepted',
              f'- audited: {alg_instance.counter_audited} (hidden: {alg_instance.counter_audit_hidden})'
              + (f' - polyak updates: {alg_instance.counter_polyak_updates}' if stage.polyak_averaging else '')
              + (f' - installations: {alg_instance.counter_installations}/{alg_instance.counter_versions_received} versions received' if stage.installation is not None else '')
              + (f' - tempered skipped: {alg_instance.proposal.tempered_skipped}'
                 if getattr(alg_instance.proposal, 'tempering_on', False) else ''),
              flush=True)
        comm_sampler.Barrier()
    f = getattr(commSolver, "terminate", None)
    if callable(f):
        f()
    f = getattr(commSnapshot, "terminate", None)
    if callable(f):
        f()
    comm_world.Barrier()
    comm_world.Barrier()
    return proposal_resolution
