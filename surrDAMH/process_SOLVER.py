#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 14:55:37 2019

@author: simona
"""

import os
import sys
from collections import deque
from typing import Any, List

import numpy as np
from surrDAMH.modules.mpi_import import MPI

from surrDAMH.configuration import Configuration
from surrDAMH.modules.communication import ServiceLoopThrottle
from surrDAMH.solver_specification import SolverSpec


_undeclared_sizes_warned = False


def check_declared_solver_sizes(declared, conf: Configuration, solver_id: int, solver_spec: SolverSpec) -> None:
    """
    C2 (2026-10-08): compare the ``(no_parameters, no_observations)`` declared by each rank of a
    spawned solver with ``conf``; ``ValueError`` on a mismatch (the pool's ``_run_role`` turns it
    into a job-wide abort). Sizes a solver does not declare (``None``) are not checked; that
    prints one warning per process.
    """
    global _undeclared_sizes_warned
    class_name = getattr(solver_spec, "solver_class_name", type(solver_spec).__name__)
    for child_rank, (no_parameters, no_observations) in enumerate(declared):
        for name, value, configured in (("no_parameters", no_parameters, conf.no_parameters),
                                        ("no_observations", no_observations, conf.no_observations)):
            if value is None:
                if not _undeclared_sizes_warned:
                    print(f"WARNING: solver {class_name} (solver_id={solver_id}) does not declare {name}; "
                          "its sizes cannot be checked against the configuration", flush=True)
                    _undeclared_sizes_warned = True
            elif int(value) != int(configured):
                raise ValueError(
                    f"solver {class_name} (solver_id={solver_id}, child rank {child_rank}) declares "
                    f"{name}={value}, but the run is configured with {name}={configured}")


def child_payload(conf: Configuration, solver_spec: SolverSpec) -> list:
    """
    The ``[conf, solver_spec]`` pair broadcast to every spawned solver child, made loadable there.

    The child does not see the launching script's directory on ``sys.path``, so it must be able
    to unpickle both objects without user modules: ``solver_spec`` is replaced by a plain
    ``SolverSpec`` with the same four fields (a user subclass would be pickled by reference to
    its module), and ``conf`` by ``Configuration._copy_for_solver_child()`` (no user objects,
    absolute ``paths_to_append``). The originals are not modified.
    """
    child_conf = conf._copy_for_solver_child()
    child_spec = SolverSpec(solver_module_path=solver_spec.solver_module_path,
                            solver_module_name=solver_spec.solver_module_name,
                            solver_class_name=solver_spec.solver_class_name,
                            solver_parameters=solver_spec.solver_parameters)
    return [child_conf, child_spec]


class CommunicationWithChild:
    def __init__(self, conf: Configuration, solver_spec: SolverSpec, solver_output_dir: str, solver_id: int) -> None:
        child_process_path = os.path.dirname(os.path.abspath(__file__))
        self.comm = MPI.COMM_SELF.Spawn(sys.executable,
                                        args=[child_process_path+'/process_CHILD.py', str(solver_id), solver_output_dir],
                                        maxprocs=conf.solver_maxprocs)
        self.tag = 0
        self.received_data = np.zeros((conf.no_observations,))
        self.comm.bcast(child_payload(conf, solver_spec), root=MPI.ROOT)
        # C2 (2026-10-08): every child rank reports the sizes its solver declares (matching
        # gather in process_CHILD.py, right after get_solver_from_spec)
        declared = self.comm.gather(None, root=MPI.ROOT)
        check_declared_solver_sizes(declared, conf, solver_id, solver_spec)

    def send_parameters(self, data_par):
        self.tag += 1
        self.comm.Bcast([np.array(self.tag, 'i'), MPI.INT], root=MPI.ROOT)
        self.comm.Bcast([np.ascontiguousarray(data_par, dtype=np.float64), MPI.DOUBLE], root=MPI.ROOT)

    def recv_observations(self):
        # the child answers with a pickled [observations, solver_tag] payload tagged with the
        # request counter; the solver status code travels inside the payload, never as an MPI tag
        self.received_data, solver_tag = self.comm.recv(source=0, tag=self.tag)
        return self.received_data.flatten().copy(), solver_tag

    def is_solved(self):
        # check the parent-child communicator if there is an incoming message
        return bool(self.comm.Iprobe(source=0, tag=self.tag))

    def terminate(self):
        self.comm.Bcast([np.array(0, 'i'), MPI.INT], root=MPI.ROOT)
        self.comm.Barrier()
        self.comm.Disconnect()


def run_SOLVER(conf: Configuration, solver_spec: SolverSpec):
    comm_world = MPI.COMM_WORLD
    rank_world = comm_world.Get_rank()
    comm_world.Split(color=1, key=rank_world)

    comm_with_child = []
    for i in range(conf.no_solvers):
        # path only; Solver.output_dir creates the directory on first use (2026-09-22)
        solver_output_dir = os.path.join(conf.output_dir, "solver_output", "rank{}".format(i))
        comm_with_child.append(CommunicationWithChild(conf=conf, solver_spec=solver_spec,
                                                      solver_output_dir=solver_output_dir, solver_id=i))
    samplers_rank = np.arange(conf.no_samplers)
    sampler_is_active = np.array([True] * conf.no_samplers)
    sampler_can_send = np.array([True] * conf.no_samplers)
    occupied_by_source: List[Any] = [None] * conf.no_solvers
    occupied_by_tag: List[Any] = [None] * conf.no_solvers
    child_can_solve = np.array([True] * conf.no_solvers)
    no_parameters = conf.no_parameters
    received_data = np.zeros(no_parameters)
    status = MPI.Status()
    parameters_queue = deque()

    def receive_observations_and_resend(i):
        sent_data, solver_tag = comm_with_child[i].recv_observations()
        child_can_solve[i] = True  # mark the solver as free
        rank_dest = occupied_by_source[i]
        # answer the sampler with a pickled [observations, solver_tag] payload, tagged with the
        # sampler's own request tag; solver_tag may be negative (solver error) and must never be
        # used as an MPI tag (finding 2.4)
        comm_world.send([sent_data.copy(), solver_tag], dest=rank_dest, tag=occupied_by_tag[i])
        sampler_can_send[samplers_rank == rank_dest] = True

    def receive_parameters_from_sampler() -> bool:
        """Receive at most one message from each sampler; returns True if any was received."""
        received_any = False
        sources = samplers_rank[sampler_can_send]
        sources = np.random.permutation(sources)
        for rank in sources:
            probe = comm_world.Iprobe(source=rank, tag=MPI.ANY_TAG, status=status)
            if probe:  # if there is an incoming message from any sampler
                # receive this message (one message from one sampler)
                rank_source = status.Get_source()
                tag = status.Get_tag()
                comm_world.Recv(received_data, source=rank_source, tag=tag)
                received_any = True
                sampler_can_send[samplers_rank == rank_source] = False
                if tag == 0:  # if received message has tag 0, switch corresponding sampler to inactive
                    # there will be no other message from that sampler
                    sampler_is_active[samplers_rank == rank_source] = False
                else:  # put the request into queue (remember source and tag)
                    parameters_queue.append([rank_source, tag, received_data.copy()])
                    # nothing else will come from this sampler until completion of this request
        return received_any

    # findings 4.2/M11: the loop below is otherwise a pure busy-wait on Iprobe/Iprobe-with-child and
    # pegs a core at 100% while every child is still computing. did_something tracks whether an
    # iteration did any real work; the throttle yields the core only once the loop has been idle
    # for a while (see ServiceLoopThrottle). No message is sent, received or reordered because of
    # this, and a busy pool spins exactly as it did before.
    throttle = ServiceLoopThrottle()

    while any(sampler_is_active):  # while at least 1 sampling algorithm is active
        did_something = receive_parameters_from_sampler()
        for i in range(conf.no_solvers):  # for all child solvers
            if not child_can_solve[i]:  # if the child is busy, check if it finished its request
                if comm_with_child[i].is_solved():  # if finished, send solution to sampler
                    receive_observations_and_resend(i)
                    did_something = True
            if child_can_solve[i]:
                if parameters_queue:  # if the queue is not empty
                    rank_source, tag, received_data = parameters_queue.popleft()
                    occupied_by_source[i] = rank_source
                    occupied_by_tag[i] = tag
                    comm_with_child[i].send_parameters(received_data)
                    child_can_solve[i] = False
                    did_something = True
        throttle.step(did_something)
    for i in range(conf.no_solvers):
        f = getattr(comm_with_child[i], "terminate", None)
        if callable(f):
            comm_with_child[i].terminate()

    comm_world.Barrier()
    comm_world.Barrier()
    return []
