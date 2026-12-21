#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

import numpy as np


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def finite_snapshot_rows(snapshots: list) -> tuple[list, int]:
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
