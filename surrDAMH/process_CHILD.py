#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 12:47:09 2019

@author: simona
"""

import os
import sys

# The child is started as "python process_CHILD.py", so sys.path[0] is this package
# directory. Drop it before anything else is imported: otherwise a user module named like a
# library module (solvers, core, stages, ...) would resolve to the library file here.
if sys.path and sys.path[0] and os.path.realpath(sys.path[0]) == os.path.dirname(os.path.realpath(__file__)):
    del sys.path[0]

import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

from surrDAMH.configuration import Configuration  # noqa: E402
from surrDAMH.modules.communication import ABORT_GRACE_SECONDS  # noqa: E402
from surrDAMH.solver_specification import SolverSpec  # noqa: E402
from surrDAMH.solvers import check_observations_shape, get_solver_from_spec  # noqa: E402

assert (len(sys.argv) == 3)
solver_id = int(sys.argv[1])
solver_output_dir = sys.argv[2]

parent_comm = MPI.Comm.Get_parent()
rank = parent_comm.Get_rank()

# WS8 fail-loud: the child is spawned as a plain "python process_CHILD.py" (not
# "python -m mpi4py"), so an uncaught exception used to kill only this process while the
# solvers pool kept polling Iprobe() forever and the whole job hung until it was killed
# (measured: a solver raising on its 5th evaluation hangs the job indefinitely). Aborting
# MPI_COMM_WORLD of the spawned group makes the launcher tear the whole job down.
# KeyboardInterrupt / SystemExit are re-raised untouched: they are a requested interruption
# or exit rather than a solver failure, and the launcher forwards signals to every process.
try:
    # new:
    tmp = None
    try:
        # the pool sends a plain SolverSpec and a conf without user-defined objects
        # (process_SOLVER.child_payload), so this needs no user module unless
        # solver_parameters itself holds instances of user classes
        [conf, solver_spec] = parent_comm.bcast(tmp, root=0)
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"spawned solver child could not unpickle the configuration and solver specification sent by the solvers "
            f"pool: module {error.name!r} is not importable here (sys.path searched: {sys.path}). "
            "Objects in SolverSpec.solver_parameters must come from modules on PYTHONPATH "
            "(Configuration.paths_to_append is applied only after this step).", name=error.name) from error
    conf: Configuration
    solver_spec: SolverSpec
    # paths_to_append arrives absolute (resolved against the solvers pool's working directory)
    conf._append_path()

    """ INITIALIZATION OF THE SOLVER """
    solver_instance = get_solver_from_spec(solver_spec, solver_id, solver_output_dir)
    # C2 (2026-10-08): report the declared sizes (None if not declared) to the solvers pool,
    # which compares them with conf (CommunicationWithChild.__init__, matching gather)
    parent_comm.gather((getattr(solver_instance, "no_parameters", None),
                        getattr(solver_instance, "no_observations", None)), root=0)

    """ SOLVING INCOMING REQUESTS USING LINKED SOLVER """
    # tag is broadcasted by parent
    # parameters are broadcasted by parent
    # methods "set_parameters" and "get_observations" are called by all ranks
    # observations are sent to parent by rank 0
    received_data = np.empty(conf.no_parameters, dtype='d')
    tag = np.array(0, dtype='i')
    solver_is_active = True
    counter = 0
    observations_shape_checked = False
    while solver_is_active:
        parent_comm.Bcast([tag, MPI.INT], root=0)
        if tag == 0:
            parent_comm.Barrier()
            parent_comm.Disconnect()
            solver_is_active = False
        else:
            parent_comm.Bcast([received_data, MPI.DOUBLE], root=0)
            solver_instance.set_parameters(received_data.reshape((conf.no_parameters,)))
            # 2026-09-21 (author decision): no Configuration flag any more -- a solver either returns
            # the observations or an (observations, tag) tuple, detected here exactly as the
            # sampler's Algorithm does for a local solver (algorithms.py, isinstance(result, tuple))
            result = solver_instance.get_observations()
            if isinstance(result, tuple):
                sent_data, solver_tag = result
                if solver_tag < 0:
                    sent_data = np.zeros((conf.no_observations,))
            else:
                sent_data = result
                solver_tag = 0
            counter += 1
            if rank == 0 and not observations_shape_checked and solver_tag >= 0:
                # C3 (2026-10-08): the first successful evaluation must have the configured shape
                check_observations_shape(sent_data, conf.no_observations, type(solver_instance).__name__)
                observations_shape_checked = True
            if rank == 0:
                # solver_tag travels inside the pickled payload; the MPI tag is the request
                # counter, so a negative (error) solver_tag is never used as an MPI tag (2.4)
                parent_comm.send([sent_data, solver_tag], dest=0, tag=int(tag))
    print("Solver at spawned process - evaluations:", counter, flush=True)
except (KeyboardInterrupt, SystemExit):
    raise
except Exception:
    print(f"FATAL: unhandled exception in spawned solver child (solver_id={solver_id},"
          f" rank {rank} of the spawned group); aborting the whole job.", file=sys.stderr, flush=True)
    traceback.print_exc()
    sys.stderr.flush()
    sys.stdout.flush()
    time.sleep(ABORT_GRACE_SECONDS)  # let the launcher forward the traceback before it kills the job
    MPI.COMM_WORLD.Abort(1)
    raise  # not reached (Abort does not return), kept so the exception is never swallowed
