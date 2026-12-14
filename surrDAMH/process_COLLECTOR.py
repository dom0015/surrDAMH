#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  7 13:26:55 2019

@author: simona
"""

import csv
import os
import pickle
import time
import warnings

import numpy as np
from mpi4py import MPI

from surrDAMH.configuration import Configuration
from surrDAMH.modules.error_model import attach_error_model
from surrDAMH.modules.evaluator_transfer import file_publisher_for
from surrDAMH.modules.communication import (CommEvaluator_collector,
                                            CommSnapshot_collector,
                                            ServiceLoopThrottle,
                                            send_initial_surrogate_availability,
                                            snapshot_buffer_size)
from surrDAMH.modules.tools import ensure_dir
from surrDAMH.surrogates.parent import Updater

# Every sampler waits for its first surrogate and none can be trained or published from the
# snapshots received so far (none received, or every surrogate refused as non-finite): after this
# many seconds without a new snapshot (time for snapshots still in flight to arrive) the collector
# raises instead of waiting forever.
FIRST_SURROGATE_GRACE_SECONDS = 5.0


def _normalize_surrogate_test_data(conf: Configuration, surrogate_test_data):
    if surrogate_test_data is None:
        return None

    if len(surrogate_test_data) not in (2, 4):
        raise ValueError(
            "surrogate_test_data must contain either (parameters, observations) or "
            "(parameters, observations, log_posterior, weights)"
        )

    test_parameters, test_observations = surrogate_test_data[:2]
    test_parameters = np.asarray(test_parameters)
    test_observations = np.asarray(test_observations)

    if test_parameters.ndim == 1:
        test_parameters = test_parameters.reshape(1, -1)
    if test_observations.ndim == 1:
        test_observations = test_observations.reshape(1, -1)

    if test_parameters.ndim != 2:
        raise ValueError("surrogate_test_data parameters must have shape (n_test, no_parameters)")
    if test_observations.ndim != 2:
        raise ValueError("surrogate_test_data observations must have shape (n_test, no_observations)")
    if test_parameters.shape[0] != test_observations.shape[0]:
        raise ValueError("surrogate_test_data parameters and observations must have the same number of rows")
    if test_parameters.shape[1] != conf.no_parameters:
        raise ValueError(
            f"surrogate_test_data parameters have width {test_parameters.shape[1]}, expected {conf.no_parameters}"
        )
    if test_observations.shape[1] != conf.no_observations:
        raise ValueError(
            f"surrogate_test_data observations have width {test_observations.shape[1]}, expected {conf.no_observations}"
        )
    if test_parameters.shape[0] == 0:
        return None

    if len(surrogate_test_data) == 2:
        test_log_posterior = np.zeros((test_parameters.shape[0], 1), dtype=float)
        test_weights = np.full((test_parameters.shape[0], 1), 1.0 / test_parameters.shape[0], dtype=float)
    else:
        test_log_posterior = np.asarray(surrogate_test_data[2], dtype=float).reshape(-1, 1)
        test_weights = np.asarray(surrogate_test_data[3], dtype=float).reshape(-1, 1)

        if test_log_posterior.shape[0] != test_parameters.shape[0]:
            raise ValueError("surrogate_test_data log_posterior must match the number of test points")
        if test_weights.shape[0] != test_parameters.shape[0]:
            raise ValueError("surrogate_test_data weights must match the number of test points")

        weight_sum = float(np.sum(test_weights))
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("surrogate_test_data weights must sum to a positive finite value")
        test_weights = test_weights / weight_sum

    return test_parameters, test_observations, test_log_posterior, test_weights


def _compute_surrogate_quality_metrics(evaluator, parameters: np.ndarray, true_observations: np.ndarray,
                                       weights: np.ndarray | None = None):
    # evaluator contract (WS6): (n, no_parameters) -> (n, no_observations), i.e. already the
    # shape of true_observations -- no reshape needed to absorb a flattened torch output
    predicted_observations = np.asarray(evaluator(parameters))
    errors = true_observations - predicted_observations
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    max_abs_error = float(np.max(np.abs(errors)))
    if weights is None:
        weighted_rmse = rmse
        weighted_mean_abs_error = float(np.mean(np.abs(errors)))
        # uniform weights: ESS equals the number of test points by definition
        weighted_ess = float(true_observations.shape[0])
    else:
        normalized_weights = np.asarray(weights, dtype=float).reshape(-1, 1)
        normalized_weights = normalized_weights / np.sum(normalized_weights)
        weighted_rmse = float(np.sqrt(np.sum(normalized_weights * (errors ** 2))))
        weighted_mean_abs_error = float(np.sum(normalized_weights * np.abs(errors)))
        # effective sample size of the posterior weights (Kish's formula): 1 / sum(w_i^2) for
        # normalized weights summing to 1. Diagnoses finding S10 -- a concentrated posterior with
        # few informative test points can make weighted_rmse essentially the error at one point.
        weighted_ess = float(1.0 / np.sum(normalized_weights ** 2))
    return rmse, max_abs_error, weighted_rmse, weighted_mean_abs_error, weighted_ess


def _evaluator_is_finite_on(evaluator, parameters: np.ndarray | None) -> bool:
    """
    Does a freshly retrained ``evaluator`` predict finite values on the newest snapshots?

    2026-09-20: a neural-network updater that was fed one outlier snapshot can come out of
    ``train()`` with NaN weights; the evaluator built from it returns NaN everywhere, and once
    a sampler installs it every leapfrog gradient, every proposal and every acceptance
    probability is NaN for the rest of the run. One batched call here is enough to see it.
    ``True`` when there is nothing to probe on (the check cannot then say anything). An
    evaluator that raises is a separate failure and is deliberately not swallowed here as
    "non-finite". Non-finite probe points are dropped first, so that a healthy surrogate is
    never vetoed for being unable to predict at ``inf``.
    """
    if parameters is None:
        return True
    probe_points = np.asarray(parameters, dtype=float)
    if probe_points.shape[0] == 0:
        return True
    probe_points = probe_points[np.all(np.isfinite(probe_points), axis=1)]
    if probe_points.shape[0] == 0:
        return True
    predictions = np.asarray(evaluator(probe_points), dtype=float)
    return bool(np.all(np.isfinite(predictions)))


def _finite_snapshot_rows(snapshots: list) -> tuple[list, int]:
    """
    Keep the snapshot rows whose parameters and observations are all finite.

    A failed model evaluation can come back as NaN or inf under a non-negative solver tag. Trained
    on such a row, interpolating surrogates (RBF, nearest neighbours) predict non-finite values
    near the failed point, and the out-of-sample quality metrics become non-finite. Returns the
    ``[parameters, observations, multiplicity]`` rows to use and the number of rows dropped; the
    input list itself when nothing is dropped.
    """
    parameters, observations = np.asarray(snapshots[0]), np.asarray(snapshots[1])
    no_rows = parameters.shape[0]
    if no_rows == 0:
        return snapshots, 0
    keep = (np.all(np.isfinite(parameters.reshape(no_rows, -1)), axis=1)
            & np.all(np.isfinite(observations.reshape(no_rows, -1)), axis=1))
    no_dropped = int(no_rows - np.count_nonzero(keep))
    if no_dropped == 0:
        return snapshots, 0
    return [np.asarray(array)[keep] for array in snapshots], no_dropped


def _check_evaluator_pickle_size(evaluator, max_buffer_size: int) -> None:
    """
    Finding 4.1/M10: ``CommEvaluator_sampler`` posts a fixed-size ``irecv(buf=max_buffer_size)``
    for the pickled ``Evaluator`` the collector sends. If the pickled evaluator does not fit,
    mpi4py/MPI truncates or errors far from here, with no clue what caused it. Check the actual
    pickled size against the configured buffer right when a fresh evaluator is built, so an
    oversized surrogate (e.g. a large NN) fails loudly and immediately here instead.
    """
    size = len(pickle.dumps(evaluator))
    if size > max_buffer_size:
        raise RuntimeError(
            f"Pickled evaluator ({type(evaluator).__name__}) is {size} bytes, which exceeds "
            f"Configuration.max_buffer_size ({max_buffer_size} bytes). Sending it to a sampler "
            "would truncate the message. Increase Configuration.max_buffer_size to at least "
            f"{size} bytes (a comfortable margin above it, since it will grow as more snapshots "
            "are added)."
        )
    if size > 0.5 * max_buffer_size:
        warnings.warn(
            f"Pickled evaluator ({type(evaluator).__name__}) is {size} bytes, over half of "
            f"Configuration.max_buffer_size ({max_buffer_size} bytes). It may grow past the "
            "buffer as more snapshots are added, which would truncate the MPI message to "
            "samplers. Consider raising Configuration.max_buffer_size.",
            RuntimeWarning,
        )


def run_COLLECTOR(conf: Configuration, surrogate_updater: Updater, surrogate_delayed_init_data=None,
                  initial_snapshots: list | None = None,
                  surrogate_test_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
                  error_model_from_snapshots: bool = True):
    surrogate_updater.delayed_init(surrogate_delayed_init_data)

    # 2026-11-18 (note 42 Section 3): with Configuration.evaluator_transfer="file" every evaluator
    # version is written once to a file and the TAG_EVALUATOR_OBJECT message carries only a token
    # naming it (same messages, same order); None otherwise. No pickle-size check in file mode: no
    # large MPI message exists, so max_buffer_size does not matter.
    publisher = file_publisher_for(conf)

    def _check_pickle_size(evaluator):
        if publisher is None:
            _check_evaluator_pickle_size(evaluator, conf.max_buffer_size)

    def _payload(evaluator, sampler_index: int):
        # never a token for None; call only for a message that is really sent (deletion rule of
        # FilePublisher.token_for)
        if publisher is None or evaluator is None:
            return evaluator
        return publisher.token_for(evaluator, sampler_index)

    # one start-up line stating how incoming snapshot multiplicities are used for training
    # (WS6 decision 3) and, for updaters that normalize their targets, where the
    # normalization statistics came from:
    startup_line = surrogate_updater.describe_weighting()
    provenance = getattr(surrogate_updater, "output_normalization_provenance", None)
    if provenance is not None:
        startup_line += f", output_normalization={provenance!r}"
    print("Collector -", startup_line, flush=True)

    comm_world = MPI.COMM_WORLD
    rank_world = comm_world.Get_rank()
    comm_world.Split(color=2, key=rank_world)

    comms_snapshots: list[CommSnapshot_collector] = []  # communicators for receiving snapshots
    comms_evaluators: list[CommEvaluator_collector] = []  # communicators for sending evaluators
    sampler_ranks = conf.sampler_ranks
    snapshot_buffer = snapshot_buffer_size(conf.no_parameters, conf.no_observations)
    for r in sampler_ranks:
        comms_snapshots.append(CommSnapshot_collector(r, buffer_size=snapshot_buffer))
        comms_evaluators.append(CommEvaluator_collector(r))

    # indicates if the samplers will require evaluator update later:
    needs_evaluator = [True] * conf.no_samplers

    no_snapshots_total = 0  # how many snapshots the surrogate model updater got
    no_snapshots_used = 0  # using how many snapshots the current evaluator was created
    evaluator_instance = None

    # related to surrogate evaluators:
    sampler_got_last_evaluator = np.array([True] * conf.no_samplers)

    # newest snapshot batch handed to the updater, kept so that a retrained evaluator can be
    # probed for non-finite predictions before it is published (2026-09-20); and how many
    # consecutive retrainings were refused for that reason (one printed line per streak)
    last_snapshot_parameters: np.ndarray | None = None
    nonfinite_evaluator_streak = 0
    # since when every sampler has been waiting for its first surrogate with no usable one and no
    # new snapshot (None while that is not the case)
    stalled_since: float | None = None

    # snapshot rows with non-finite parameters or observations are not used for training or
    # monitoring; how many were dropped (one printed line at the first, a total at the end)
    no_nonfinite_snapshots = 0

    def _drop_nonfinite_rows(snapshots: list) -> tuple[list, int]:
        nonlocal no_nonfinite_snapshots
        snapshots, no_dropped = _finite_snapshot_rows(snapshots)
        if no_dropped > 0:
            if no_nonfinite_snapshots == 0:
                print(f"collector: dropped {no_dropped} snapshot(s) with non-finite parameters or observations; "
                      "they are not used for surrogate training or quality monitoring", flush=True)
            no_nonfinite_snapshots += no_dropped
        return snapshots, no_dropped

    # related to received snapshots
    preloaded_snapshots = None
    if initial_snapshots is None:
        list_new_snapshots = [np.empty((0, conf.no_parameters)), np.empty((0, conf.no_observations)), np.empty((0, 1))]
    else:
        preloaded_snapshots = initial_snapshots
        list_new_snapshots = initial_snapshots

    if preloaded_snapshots is not None:
        no_preloaded_snapshots = int(preloaded_snapshots[0].shape[0])
        if getattr(surrogate_updater, "training_data_loaded", False):
            # the updater already contains these snapshots (restored training data or state):
            # count them here and do NOT hand the same batch to add_data() again
            no_snapshots_total = no_preloaded_snapshots
            list_new_snapshots = [np.empty((0, conf.no_parameters)), np.empty((0, conf.no_observations)), np.empty((0, 1))]
        # otherwise the preloaded snapshots stay in list_new_snapshots and are counted exactly
        # once, below, when they are added to the updater (finding 2.8: no_snapshots_total used
        # to be pre-set to N here and incremented by the same N in the loop -> 2N)
        if getattr(surrogate_updater, "pretrained_ready", False) and no_preloaded_snapshots > 0:
            no_snapshots_used = no_preloaded_snapshots
            evaluator_instance = surrogate_updater.get_evaluator()
            _check_pickle_size(evaluator_instance)
            sampler_got_last_evaluator = [False] * conf.no_samplers

    # surrogate quality monitoring:
    monitoring_evaluator = evaluator_instance  # evaluator used for out-of-sample quality assessment
    surrogate_quality_csv_path = os.path.join(conf.output_dir, "sampling_output", "surrogate_quality.csv")
    surrogate_quality_rows = []  # accumulate rows: [no_snapshots_total, no_new_snapshots, rmse, max_abs_error,
    #                               error_bias_norm, error_cov_trace]
    surrogate_test_data = _normalize_surrogate_test_data(conf, surrogate_test_data)
    # S1 (2026-10-09): every published evaluator carries the error model of its residuals on the
    # updater's snapshots and on the held-out set (Evaluator.error_model; used by stages with
    # Stage.surrogate_error_model=True). One start-up note when it cannot be estimated at all.
    # 2026-11-18: that is the rule when some stage uses the model (error_model_from_snapshots=True). When
    # no stage does, the model comes from the held-out set alone, and is not estimated (error_model=None)
    # without one: evaluating every snapshot after every retraining is expensive.
    error_model_heldout = None if surrogate_test_data is None else (surrogate_test_data[0], surrogate_test_data[1])
    if error_model_from_snapshots and error_model_heldout is None \
            and not hasattr(surrogate_updater, "get_training_data_arrays"):
        print(f"Collector - surrogate error model unavailable: {type(surrogate_updater).__name__} exposes no "
              "get_training_data_arrays() and no held-out set (surrogate_test_data) is given; evaluators carry "
              "error_model=None", flush=True)

    def _attach_error_model(evaluator):
        if not error_model_from_snapshots and error_model_heldout is None:
            evaluator.error_model = None
            return
        try:
            attach_error_model(evaluator, surrogate_updater, error_model_heldout,
                               use_training_snapshots=error_model_from_snapshots)
        except Exception as exc:  # never let the monitoring model break the run
            evaluator.error_model = None
            print(f"Collector - surrogate error model estimation failed: {exc}", flush=True)

    if evaluator_instance is not None:  # pretrained evaluator (restored updater)
        _attach_error_model(evaluator_instance)
        _check_pickle_size(evaluator_instance)
    surrogate_test_csv_path = os.path.join(conf.output_dir, "sampling_output", "surrogate_quality_test.csv")
    surrogate_test_rows = []  # accumulate rows with unweighted and posterior-weighted metrics
    surrogate_update_index = 1 if evaluator_instance is not None else 0
    if evaluator_instance is not None:
        evaluator_instance.version = surrogate_update_index  # 2026-10-23: version id (Evaluator.version)

    # start-up handshake (WS8, finding 2.2): tell every sampler whether a surrogate evaluator can
    # be provided before any new snapshot arrives. A sampler whose first stage needs a surrogate
    # (DAMH or a Hamiltonian proposal) then raises immediately instead of deadlocking: it would
    # wait in get_evaluator() for a surrogate that can only be trained from snapshots which only
    # that very sampler can produce. Sent before the main loop and without waiting for anything
    # from the samplers, so it cannot deadlock against their own start-up messages.
    list_new_snapshots, _ = _drop_nonfinite_rows(list_new_snapshots)
    no_snapshots_available = no_snapshots_total + int(list_new_snapshots[0].shape[0])
    can_provide_evaluator = bool(evaluator_instance is not None
                                 or no_snapshots_available >= conf.min_snapshots_initial)
    for r in sampler_ranks:
        send_initial_surrogate_availability(int(r), can_provide_evaluator)

    # findings 4.2/M11: the loop below is otherwise a pure busy-wait on Get_status/get_status and
    # pegs a core at 100% while the samplers are busy with the full model. did_something tracks
    # whether an iteration did any real work (received a snapshot, trained, sent an evaluator,
    # consumed a stop signal); the throttle yields the core only once the loop has been idle for a
    # while (see ServiceLoopThrottle). No message is sent, received or reordered because of this.
    throttle = ServiceLoopThrottle()

    while any(needs_evaluator):  # while at least 1 sampling algorithm still requires updates
        did_something = False

        # receiving snapshots from samplers:
        num_new_snapshots = list_new_snapshots[0].shape[0]
        while True:
            # try to receive one snapshot from each sampler
            counter = 0
            for comm_s in comms_snapshots:
                if not comm_s.all_snapshots_received():
                    if comm_s.snapshot_is_available():
                        snapshot = comm_s.get_snapshot_and_request_new()
                        list_new_snapshots = [np.vstack((list_new_snapshots[j], snapshot[j])) for j in range(3)]
                        counter += 1
            num_new_snapshots += counter
            if counter == 0:  # if no snapshots received (from any sampler), break
                break
            did_something = True
            if num_new_snapshots > conf.max_collected_snapshots_per_loop:
                break
        list_new_snapshots, no_dropped = _drop_nonfinite_rows(list_new_snapshots)
        num_new_snapshots -= no_dropped

        # surrogate quality monitoring: evaluate new snapshots with current evaluator
        # before adding them to the training set (out-of-sample assessment)
        if num_new_snapshots > 0 and monitoring_evaluator is not None:
            try:
                new_parameters = list_new_snapshots[0]
                true_observations = list_new_snapshots[1]
                predicted_observations = monitoring_evaluator(new_parameters)  # (n, no_observations)
                errors = true_observations - predicted_observations
                rmse = float(np.sqrt(np.mean(errors ** 2)))
                max_abs_error = float(np.max(np.abs(errors)))
                error_model = getattr(monitoring_evaluator, "error_model", None)
                surrogate_quality_rows.append([no_snapshots_total, num_new_snapshots, rmse, max_abs_error,
                                               np.nan if error_model is None else error_model.bias_norm,
                                               np.nan if error_model is None else error_model.cov_trace])
                if conf.debug:
                    print(f"Surrogate quality (out-of-sample): RMSE={rmse:.4e}, MaxAbsErr={max_abs_error:.4e}, "
                        f"snapshots_total={no_snapshots_total}, batch_size={num_new_snapshots}", flush=True)
            except Exception as e:
                print(f"Surrogate quality monitoring error: {e}", flush=True)

        # add received snapshots to the surorgate model updater:
        if num_new_snapshots > 0:
            no_snapshots_total += num_new_snapshots
            surrogate_updater.add_data(list_new_snapshots[0], list_new_snapshots[1], list_new_snapshots[2])
            # kept for the finiteness probe below: the training arrays are cleared here, but a
            # retrained evaluator must still be checked on the newest snapshot batch
            last_snapshot_parameters = list_new_snapshots[0]
            list_new_snapshots = [np.empty((0, conf.no_parameters)), np.empty((0, conf.no_observations)), np.empty((0, 1))]
        # create initial evaluator or update:
        cond_init = no_snapshots_used == 0 and no_snapshots_total >= conf.min_snapshots_initial  # initial surrogate model
        retrain_refused_first = False
        if num_new_snapshots > 0 or evaluator_instance is not None:
            stalled_since = None
        if evaluator_instance is None and not cond_init and num_new_snapshots == 0:
            # 2026-09-22: a surrogate stage that starts before min_snapshots_initial snapshots exist
            # used to deadlock -- every sampler blocked in get_evaluator(), the collector waiting for
            # snapshots that only those samplers could produce. A blocked sampler announces itself
            # (TAG_EVALUATOR_NEEDED); once every active sampler has, train on what there is.
            active = [i for i in range(conf.no_samplers) if needs_evaluator[i]]
            blocked = [comms_evaluators[i].sampler_is_blocked() for i in active]
            if active and all(blocked):
                if no_snapshots_used == 0 and no_snapshots_total > 0:
                    print(f"collector: every sampler is waiting for the first surrogate but only {no_snapshots_total} "
                          f"snapshots exist (< min_snapshots_initial={conf.min_snapshots_initial}); training the "
                          "initial surrogate on them now instead of deadlocking -- lower min_snapshots_initial or "
                          "lengthen the preceding stage to avoid this", flush=True)
                    cond_init = True
                elif no_snapshots_used > 0 and no_snapshots_total > no_snapshots_used:
                    # every surrogate trained so far was refused as non-finite (below) and the samplers
                    # can send no more snapshots: retrain now with the ones that arrived since, even if
                    # fewer than min_snapshots_to_update
                    retrain_refused_first = True
                elif stalled_since is None:
                    # a sampler's short "waiting" message can overtake its own larger snapshot messages,
                    # so give snapshots still in flight time to arrive before giving up
                    stalled_since = time.monotonic()
                elif time.monotonic() - stalled_since <= FIRST_SURROGATE_GRACE_SECONDS:
                    pass
                elif no_snapshots_total == 0:
                    dropped = (f" ({no_nonfinite_snapshots} non-finite snapshot(s) were dropped)"
                               if no_nonfinite_snapshots > 0 else "")
                    raise RuntimeError(
                        f"every sampler is waiting for a surrogate but no usable snapshot has been collected{dropped}, "
                        "so none can be trained: the stage that needs the surrogate must be preceded by a stage "
                        "with send_snapshots_to_collector=True, or pass surrogate_initial_training_data / "
                        "surrogate_restart to Problem.run_sampling")
                else:
                    raise RuntimeError(
                        "every sampler is waiting for its first surrogate, but every surrogate trained so far "
                        f"(the last one on {no_snapshots_total} snapshots) predicted non-finite values on the "
                        "newest snapshots and was not published, and no new snapshot can arrive: check the "
                        "surrogate settings and whether the model returns NaN/inf observations with a "
                        "non-negative solver tag (return a negative tag for a failed evaluation)")
            else:
                stalled_since = None
        new_snapshots = no_snapshots_total - no_snapshots_used
        cond_update = (no_snapshots_used > 0 and new_snapshots >= conf.min_snapshots_to_update
                       and surrogate_updater.needs_retraining(new_snapshots))  # 2026-09-23: no identical refits
        cond_update = cond_update or retrain_refused_first
        if (cond_init or cond_update):
            did_something = True
            surrogate_updater.train()
            no_snapshots_used = no_snapshots_total
            retrained_evaluator = surrogate_updater.get_evaluator()
            if not _evaluator_is_finite_on(retrained_evaluator, last_snapshot_parameters):
                # never publish a non-finite surrogate (2026-09-20): the samplers keep the
                # evaluator they already have, and the next update (with more data) may succeed
                if nonfinite_evaluator_streak == 0:
                    print(f"collector: retrained surrogate is non-finite on the newest "
                          f"{int(np.asarray(last_snapshot_parameters).shape[0])} snapshots; "
                          "keeping the previous evaluator", flush=True)
                nonfinite_evaluator_streak += 1
            else:
                if nonfinite_evaluator_streak > 0:
                    print(f"collector: retrained surrogate is finite again after "
                          f"{nonfinite_evaluator_streak} rejected update(s)", flush=True)
                    nonfinite_evaluator_streak = 0
                # evaluator changed
                sampler_got_last_evaluator = [False] * conf.no_samplers
                evaluator_instance = retrained_evaluator
                _attach_error_model(evaluator_instance)
                _check_pickle_size(evaluator_instance)
                monitoring_evaluator = evaluator_instance  # update monitoring evaluator
                surrogate_update_index += 1
                evaluator_instance.version = surrogate_update_index  # 2026-10-23: version id (Evaluator.version)

                if surrogate_test_data is not None:
                    try:
                        test_parameters, test_observations, test_log_posterior, test_weights = surrogate_test_data
                        rmse, max_abs_error, weighted_rmse, weighted_mean_abs_error, weighted_ess = _compute_surrogate_quality_metrics(
                            evaluator_instance, test_parameters, test_observations, test_weights
                        )
                        surrogate_test_rows.append([
                            surrogate_update_index,
                            no_snapshots_total,
                            test_parameters.shape[0],
                            float(np.max(test_log_posterior)),
                            rmse,
                            max_abs_error,
                            weighted_rmse,
                            weighted_mean_abs_error,
                            weighted_ess,
                        ])
                        if conf.debug:
                            print(
                                f"Surrogate quality on fixed test set: RMSE={rmse:.4e}, MaxAbsErr={max_abs_error:.4e}, "
                                f"WeightedRMSE={weighted_rmse:.4e}, WeightedMAE={weighted_mean_abs_error:.4e}, "
                                f"WeightedESS={weighted_ess:.2f}, "
                                f"update_index={surrogate_update_index}, snapshots_total={no_snapshots_total}, "
                                f"n_test={test_parameters.shape[0]}",
                                flush=True,
                            )
                    except Exception as e:
                        print(f"Surrogate fixed-test monitoring error: {e}", flush=True)
        # send evaluator to samplers:
        # invariant: an update request (TAG_UPDATE) is consumed only together with sending an
        # evaluator; CommEvaluator_collector.terminate() relies on this to know whether a final
        # message is owed to the sampler
        for i in range(conf.no_samplers):
            if needs_evaluator[i]:
                comm: CommEvaluator_collector = comms_evaluators[i]
                if not sampler_got_last_evaluator[i]:
                    if comm.sampler_requests_evaluator():
                        comm.send_evaluator(_payload(evaluator_instance, i))
                        sampler_got_last_evaluator[i] = True
                        did_something = True
                elif evaluator_instance is not None and comm.sampler_waits_for_answer():
                    # 2026-09-30: a stage that never polls (frozen DAMH, gradient-only MH) asks for
                    # the newest evaluator at its start; this sampler already has it, so it is sent
                    # again rather than leaving the sampler blocked until the next retraining
                    if comm.sampler_requests_evaluator():
                        comm.send_evaluator(_payload(evaluator_instance, i))
                        did_something = True
                # poll the stop signal even before the first surrogate exists; otherwise a
                # run whose samplers never need a surrogate (or stop before one is trained)
                # hangs here forever
                if comm.sampler_stops():
                    needs_evaluator[i] = False
                    did_something = True
                    if sampler_got_last_evaluator[i]:
                        comm.terminate(None)
                    else:
                        # terminate() sends only when the last request is unanswered; the token is
                        # made only then: a token made for nothing would let token_for delete the
                        # file of the previous token, which this chain may not have read yet
                        comm.terminate(_payload(evaluator_instance, i) if comm.final_message_owed()
                                       else evaluator_instance)

        throttle.step(did_something)

    if no_nonfinite_snapshots > 0:
        print(f"collector: {no_nonfinite_snapshots} snapshot(s) in total had non-finite parameters or observations "
              "and were not used for surrogate training or quality monitoring", flush=True)

    # save surrogate quality metrics to CSV:
    if len(surrogate_quality_rows) > 0:
        ensure_dir(os.path.dirname(surrogate_quality_csv_path))
        with open(surrogate_quality_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            # error_bias_norm / error_cov_trace (S1, appended): ||eps|| and tr(Sigma_surr) of the error
            # model carried by the evaluator that was monitored (NaN when it has none)
            writer.writerow(["snapshots_total", "batch_size", "rmse", "max_abs_error", "error_bias_norm",
                             "error_cov_trace"])
            writer.writerows(surrogate_quality_rows)
        print(f"Surrogate quality metrics saved to {surrogate_quality_csv_path}", flush=True)

    if len(surrogate_test_rows) > 0:
        ensure_dir(os.path.dirname(surrogate_test_csv_path))
        with open(surrogate_test_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "update_index",
                "snapshots_total",
                "n_test",
                "max_log_posterior",
                "rmse",
                "max_abs_error",
                "weighted_rmse",
                "weighted_mean_abs_error",
                "weighted_ess",
            ])
            writer.writerows(surrogate_test_rows)
        print(f"Surrogate fixed-test metrics saved to {surrogate_test_csv_path}", flush=True)

    idx = 0
    for comm_s in comms_snapshots:
        idx += 1
        comm_s.terminate()
    comm_world.Barrier()
    # every sampler reaches this barrier only after get_evaluator_and_terminate(), i.e. after it read
    # its last version file: nobody reads one after this point
    if publisher is not None:
        publisher.close(final_evaluator=evaluator_instance)
    comm_world.Barrier()
