#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The one guarded ``from mpi4py import MPI`` of the library.

``MPI`` is the ``mpi4py.MPI`` module when mpi4py and an MPI library load, else ``None``. Without
MPI, ``import surrDAMH`` and the one-chain path (``Problem.run_sampling_local``,
``SamplingRun.continue_sampling_local``) still work; the MPI entry points call
:func:`require_mpi` and raise a clear ``RuntimeError``. mpi4py 4.x binary wheels install without
an MPI library and then fail when ``mpi4py.MPI`` is loaded, hence the broad ``except``.
"""

from __future__ import annotations

from typing import Any

MPI: Any
MPI_IMPORT_ERROR: BaseException | None
try:
    from mpi4py import MPI
    MPI_IMPORT_ERROR = None
except (ImportError, RuntimeError, OSError) as error:  # no mpi4py, or no MPI library behind it
    MPI = None
    MPI_IMPORT_ERROR = error


def require_mpi(what: str) -> None:
    """Raise ``RuntimeError`` naming ``what`` if mpi4py or the MPI library is not available."""
    if MPI is None:
        raise RuntimeError(
            f"{what} needs mpi4py and an MPI library ({type(MPI_IMPORT_ERROR).__name__}: "
            f"{MPI_IMPORT_ERROR}); use the Docker environment, or run one chain without MPI "
            "with Problem.run_sampling_local") from MPI_IMPORT_ERROR
