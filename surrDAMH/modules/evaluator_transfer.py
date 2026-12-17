#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hand-over of surrogate evaluators from the collector to the chains through files
(``Configuration.evaluator_transfer="file"``, 2026-11-18, library_notes/42 Section 3).

With ``evaluator_transfer="mpi"`` the collector answers a chain's request (``TAG_UPDATE``) with the
pickled evaluator as the ``TAG_EVALUATOR_OBJECT`` message itself. MPICH moves a large message
between processes in 16 KB cells, about one per MPI call of the receiver, and a chain with an
in-process solver makes about one MPI call per outer iteration, so a 0.78 MB network took ~150
iterations to arrive (12 chains). In file mode the collector writes every version once to a file and
answers with an :class:`EvaluatorToken` on the SAME message: number, order and tags of the MPI
messages are unchanged, and a small message arrives at the chain's next poll.

Collector side: :class:`FilePublisher`. Chain side: :func:`resolve_received_evaluator`, applied to
whatever the ``TAG_EVALUATOR_OBJECT`` message carried (an ``Evaluator``, ``None`` or a token), so
the chain does not need to know the mode.
"""

from __future__ import annotations

import atexit
import os
import pickle
import tempfile
import time
from dataclasses import dataclass
from typing import Any

from surrDAMH.modules.mpi_import import MPI

#: Pickle protocol of the version files: the one mpi4py uses for ``isend(obj=...)``, so that both
#: modes deliver the same object (``pickle.HIGHEST_PROTOCOL`` without mpi4py).
PICKLE_PROTOCOL: int = (pickle.HIGHEST_PROTOCOL if MPI is None
                        else getattr(MPI.pickle, "PROTOCOL", pickle.HIGHEST_PROTOCOL))

#: How long a chain waits for a version file that is not visible yet before it raises. The collector
#: renames the file into place before it sends the token, so on one node the file is always there;
#: a network file system can show a renamed file on another node late.
FILE_WAIT_SECONDS: float = 60.0
FILE_WAIT_POLL_SECONDS: float = 0.01

#: ``evaluator_transfer_dir=None``: version files go to ``<output_dir>/<DEFAULT_SUBDIRECTORY>``.
DEFAULT_SUBDIRECTORY = os.path.join("sampling_output", "surrogate_versions")

#: 2026-11-18: backup of the newest evaluator (note 42, decision D3), always under ``output_dir``.
BACKUP_FILE_NAME = os.path.join("sampling_output", "surrogate_evaluator.pkl")


@dataclass(frozen=True)
class EvaluatorToken:
    """What the ``TAG_EVALUATOR_OBJECT`` message carries in file mode: the evaluator's version and
    the absolute path of the file holding the pickled evaluator."""

    version: int
    path: str


class FilePublisher:
    """
    Collector side of ``evaluator_transfer="file"``: writes each evaluator version once and hands
    out tokens pointing at it.

    Every publisher works in its own sub-directory of ``base_directory``, created with
    ``tempfile.mkdtemp`` (mode 0700, unique), so two runs sharing a base directory, or files left
    over by a killed run, never collide. :meth:`close` removes it (and ``base_directory`` itself
    when ``remove_base_if_empty`` is set and nothing else is in it); it is also registered with
    ``atexit`` so that an exception on the collector does not leave files behind.

    With ``backup_path`` the newest evaluator is also kept there (2026-11-18, note 42 decision D3):
    every new version file is written to it as well, atomically, and :meth:`close` adds the
    collector's final evaluator if no chain ever received it. The publisher never deletes it.
    """

    def __init__(self, base_directory: str, remove_base_if_empty: bool = False,
                 backup_path: str | None = None) -> None:
        self.base_directory = os.path.abspath(base_directory)
        self.remove_base_if_empty = remove_base_if_empty
        os.makedirs(self.base_directory, exist_ok=True)
        self.directory = tempfile.mkdtemp(prefix="run_", dir=self.base_directory)
        self._files: dict[int, str] = {}  # version -> path of an existing version file
        self._pending: dict[int, int] = {}  # sampler index -> version of the last token sent to it
        self._unversioned: tuple[Any, int] | None = None  # (evaluator, version) without .version
        self._next_unversioned = -1
        self.files_written = 0
        self.backup_path = os.path.abspath(backup_path) if backup_path is not None else None
        self._backup_version: int | None = None  # version last written to the backup
        self._backup_failed = False
        self._closed = False
        atexit.register(self.close)

    def _version_of(self, evaluator: Any) -> int:
        version = getattr(evaluator, "version", None)
        if version is not None:
            return int(version)
        # the collector always sets Evaluator.version; for an evaluator without one, a negative
        # number per distinct object (never equal to a collector version)
        if self._unversioned is None or self._unversioned[0] is not evaluator:
            self._unversioned = (evaluator, self._next_unversioned)
            self._next_unversioned -= 1
        return self._unversioned[1]

    def token_for(self, evaluator: Any, sampler_index: int) -> EvaluatorToken:
        """
        Token for sending ``evaluator`` to chain ``sampler_index``. Call it only when the message is
        really sent, i.e. right after the chain's request was consumed, never for ``None``.
        """
        if self._closed:
            raise RuntimeError("FilePublisher.token_for() called after close()")
        version = self._version_of(evaluator)
        path = self._files.get(version)
        if path is None:
            path = os.path.join(self.directory, f"evaluator_v{version}.pkl")
            data = pickle.dumps(evaluator, protocol=PICKLE_PROTOCOL)
            # written under a temporary name and renamed into place, so that a reader never sees a
            # partial file under the final name (no fsync: readers are on the same node or see the
            # file through the file system's own coherence)
            descriptor, temporary_path = tempfile.mkstemp(prefix=f".evaluator_v{version}_", suffix=".tmp",
                                                          dir=self.directory)
            try:
                with os.fdopen(descriptor, "wb") as file:
                    file.write(data)
                os.replace(temporary_path, path)
            except BaseException:
                _remove_quietly(temporary_path)
                raise
            self._files[version] = path
            self.files_written += 1
            self._write_backup(version, data)
        self._pending[sampler_index] = version
        # Deletion rule: a file is kept while it is the last one announced to some chain. Safe because
        # the collector sends to chain i only after consuming a NEW TAG_UPDATE from it (send loop of
        # run_COLLECTOR; CommEvaluator_collector.terminate sends only for an unanswered request), and a
        # chain posts a new request only after it has received -- hence read -- the previous evaluator
        # (request_evaluator() follows get_evaluator() in algorithms.py and in
        # CommEvaluator_sampler.get_newest_evaluator). So when this is called for chain i, chain i has
        # already read the file of its previous token. A chain's LAST token may be unread when it stops
        # (get_evaluator_and_terminate waits for it), so _pending is never cleared before close(),
        # which runs after the end-of-run barrier.
        needed = set(self._pending.values())
        for stale_version in [v for v in self._files if v not in needed]:
            _remove_quietly(self._files.pop(stale_version))
        return EvaluatorToken(version=version, path=path)

    def _write_backup(self, version: int, data: bytes) -> None:
        """Write ``data`` (the pickled evaluator of ``version``) to ``backup_path``; never raises OSError."""
        if self.backup_path is None:
            return
        try:
            directory = os.path.dirname(self.backup_path)
            os.makedirs(directory, exist_ok=True)
            descriptor, temporary_path = tempfile.mkstemp(prefix=".surrogate_evaluator_", suffix=".tmp",
                                                          dir=directory)
            try:
                with os.fdopen(descriptor, "wb") as file:
                    file.write(data)
                os.replace(temporary_path, self.backup_path)
            except BaseException:
                _remove_quietly(temporary_path)
                raise
            self._backup_version = version
        except OSError as exc:
            if not self._backup_failed:
                self._backup_failed = True
                print(f"Collector - surrogate evaluator backup could not be written: {exc}", flush=True)

    def close(self, final_evaluator: Any = None) -> None:
        """
        Remove every version file and the run's directory. Idempotent. With ``backup_path`` and a
        ``final_evaluator`` whose version is not the one last written to the backup, the backup is
        updated first (the last retrained version may never have been handed to a chain).
        """
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        if self.backup_path is not None and final_evaluator is not None:
            version = self._version_of(final_evaluator)
            if version != self._backup_version:
                try:
                    data = pickle.dumps(final_evaluator, protocol=PICKLE_PROTOCOL)
                except Exception as exc:  # the backup must not break the end of the run
                    if not self._backup_failed:
                        self._backup_failed = True
                        print(f"Collector - surrogate evaluator backup could not be written: {exc}", flush=True)
                else:
                    self._write_backup(version, data)
        for path in self._files.values():
            _remove_quietly(path)
        self._files.clear()
        if os.path.isdir(self.directory):
            for name in os.listdir(self.directory):  # temporary files of an interrupted write
                _remove_quietly(os.path.join(self.directory, name))
            try:
                os.rmdir(self.directory)
            except OSError:
                pass
        if self.remove_base_if_empty:
            try:
                os.rmdir(self.base_directory)  # only succeeds when empty
            except OSError:
                pass


def file_publisher_for(conf: Any) -> FilePublisher | None:
    """
    The collector's publisher for ``conf``: a :class:`FilePublisher` with
    ``evaluator_transfer="file"``, else ``None``. ``getattr`` because some code paths build the
    configuration as a plain namespace.
    """
    if getattr(conf, "evaluator_transfer", "mpi") != "file":
        return None
    base_directory = getattr(conf, "evaluator_transfer_dir", None)
    backup_path = os.path.join(conf.output_dir, BACKUP_FILE_NAME)
    if base_directory is None:
        return FilePublisher(os.path.join(conf.output_dir, DEFAULT_SUBDIRECTORY), remove_base_if_empty=True,
                             backup_path=backup_path)
    return FilePublisher(base_directory, backup_path=backup_path)


def load_evaluator_backup(output_dir: str) -> Any:
    """
    The evaluator of the newest surrogate version of a finished (or killed) run with
    ``evaluator_transfer="file"``: ``<output_dir>/sampling_output/surrogate_evaluator.pkl``.
    Unpickle only files you trust.
    """
    path = os.path.join(output_dir, BACKUP_FILE_NAME)
    try:
        with open(path, "rb") as file:
            return pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} does not exist: the surrogate evaluator backup is written only by runs with "
            "Configuration.evaluator_transfer=\"file\" and a collector (use_collector=True) that built a "
            "surrogate") from None


def resolve_received_evaluator(received: Any) -> Any:
    """
    Chain side: what a ``TAG_EVALUATOR_OBJECT`` message carried, as an evaluator. An ``Evaluator``
    or ``None`` is returned unchanged; an :class:`EvaluatorToken` is read from its file and
    unpickled. A file that is not visible yet is waited for up to :data:`FILE_WAIT_SECONDS`.
    """
    if not isinstance(received, EvaluatorToken):
        return received
    deadline = time.monotonic() + FILE_WAIT_SECONDS
    while True:
        try:
            with open(received.path, "rb") as file:
                data = file.read()
            break
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"surrogate evaluator version {received.version} was announced in {received.path}, but that "
                    f"file did not become visible on this rank within {FILE_WAIT_SECONDS:g} s. With "
                    "evaluator_transfer=\"file\" every rank must see Configuration.evaluator_transfer_dir under "
                    "the same path (a shared file system on a cluster; /dev/shm only on one node); set it to "
                    "such a directory, or use evaluator_transfer=\"mpi\"") from None
            time.sleep(FILE_WAIT_POLL_SECONDS)
    return pickle.loads(data)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
