# surrDAMH: retrained surrogates reach the chains only about every 170 iterations

> Saved 2026-11-17 verbatim from a note written in another repository
> (`Bayes_Malta_arxiv_paper/notes/surrdamh_evaluator_transfer_2026-11-17.md`), pasted by the author.
> Assessment against the code: `10_manual_review_notes.md`, item 28.

Problem description for a session working in the surrDAMH repository. Written
2026-11-17 in the repository `Bayes_Malta_arxiv_paper` (TSX paper), where the
effect was measured; background in its
`notes/forward_model_notes_2026-10-23.md`, Sec. 12.72, item 41. Everything below
was measured with surrDAMH at commit `70725229` (the version the sampling image
is built from), not with the working tree of the clone. The library was not
modified; the counters were patched in from outside.

## Symptom

In a DAMH stage with surrogate updates (`surrogate_model_updates=True`), 12
chains and one collector, a chain receives a new surrogate version only about
once in 170 outer iterations (about 6 minutes here), although the collector
retrains continuously. The version is correspondingly old when it is installed.
It happens with and without `Stage.installation`; it is not caused by the
installation rule, by the surrogate restart or by the training settings.

Measured in a 10-minute stage (12 chains, started from a restored surrogate):

- the collector called `surrogate_updater.train()` 334 times and
  `send_evaluator` 42 times (12 of them at the start);
- every chain polled `evaluator_is_available()` 257 to 296 times (once per
  outer iteration) and got `True` once or twice;
- the first retrained version became available after 129 to 436 s, i.e. after
  53 to 200 polls, one chain after the other at intervals of about 28 s; the
  second about 345 s (about 173 polls) after the first;
- in two 2-minute stages (40 to 60 polls per chain), one without and one with
  `RandomisedInstallation`, no chain received any version.

## Set-up in which it was measured

- surrDAMH `70725229`; MPICH 4.3.1 (device `ch4:ofi`, shared memory inside one
  Docker container), mpi4py 4.1.1, Python 3.12; image built on
  `dolfinx/dolfinx:v0.10.0`; container started with `--shm-size=4g`,
  `OMP_NUM_THREADS=1`, one GPU (RTX 5090) used by the collector.
- `mpiexec -n 13`: 12 sampler processes + 1 collector. The forward model (a
  dolfinx solve, about 2.2 s) runs inside each sampler process
  (`use_solvers_pool=False`), so a sampler calls MPI only between forward
  solves. Throughput about 4.7 to 5 evaluations per second in total.
- `Configuration(use_solvers_pool=False, use_collector=True,
  save_snapshots_to_file=True, initial_sample_type='user_specified',
  min_snapshots_initial=300, max_buffer_size=1 << 27)`; everything else default
  (`min_snapshots_to_update=0`).
- Problem: 137 parameters (internal coordinates, prior N(0, I)), 100
  observations, Normal likelihood.
- Surrogate:
  `NeuralNetworkUpdater(no_parameters=137, no_observations=100,
  hidden_layer_sizes=(256, 256, 256), activation='silu', seed=0, solver='adamw',
  learning_rate=1e-4, iterations_batch=100, loss_target=1e-6, batch_size=1024,
  weight_decay=1e-3, gradient_clip_norm=2.0, shuffle_batches=True,
  replay_ratio=1.0, replay_max_old_samples=4096, train_on_added_data=False,
  device='cuda', verbose=False)`; the collector reports `weighting='uniform'`,
  `output_normalization='likelihood'`. The network has 192 612 parameters in
  float32. The evaluator the collector sends (`PyTorchNNEvaluator`: model,
  output mean and scale) pickles to **775 785 bytes** (`MPI.pickle.dumps`).
  The surrogate was restored with `SurrogateRestart` (69 490 snapshots, network
  and optimizer).
- Stage: `Stage(algorithm='DAMH', proposal=Hamiltonian(step_size=0.01,
  integrator='dimension_robust', mass=1.0, integration_time=1.5708,
  integration_time_jitter=0.5), subchain_length=1, surrogate_model_updates=True,
  send_snapshots_to_collector=True, time_limit=...)`, optionally with
  `installation=RandomisedInstallation(...)`, `exact_step_probability`,
  `exact_step_proposal='prior'`. One outer iteration = one surrogate trajectory
  + one forward solve.

## Cause (reproduced outside the library)

The evaluator travels as one pickled message: the collector sends it with
`comm.isend(obj=evaluator, ...)` (`CommEvaluator_collector.send_evaluator`,
`surrDAMH/modules/communication.py`), the chain has posted
`comm.irecv(buf=max_buffer_size, ...)` (`CommEvaluator_sampler.request_evaluator`)
and asks `request_irecv.get_status()` (`evaluator_is_available`) once per outer
iteration (`_refresh_surrogate_evaluator_if_needed` /
`_receive_pending_evaluator` in `surrDAMH/modules/algorithms.py`).

MPICH moves a message between two processes of one node through shared-memory
cells of 16 KB (`MPIR_CVAR_CH4_SHM_POSIX_IQUEUE_CELL_SIZE=16384`,
`..._NUM_CELLS=64`), and a cell is taken over only when the RECEIVING process
calls an MPI function. A chain makes, in effect, one such call per outer
iteration. A toy with the same calls (script below; sender answers a request
with `comm.isend` of a pickled array, receivers call `get_status()` once per
period):

| receivers | message | MPI calls per poll | polls until the message is available |
|---|---|---|---|
| 1 | 0.023 MB | 1 | 4 |
| 1 | 0.23 MB | 1 | 17 |
| 1 | 0.78 MB (the evaluator) | 1 | 50 |
| 1 | 2.3 MB | 1 | 143 |
| 1 | 2.3 MB | 5 | 31 |
| 12 | 0.78 MB | 1 | first round 50 to 191 (one receiver after the other), later rounds 140 to 220, typically 167 |
| 12 | 0.78 MB | 2 | about 85 |
| 12 | 0.78 MB | 3 | about 60 |

For one receiver the number of calls does not depend on the time between the
calls (0.02 to 0.1 s) nor on how often the sender calls MPI (period 0.001 to
0.2 s). The row "12 receivers, 1 call" is the real run (173 iterations per
version, the first version arriving chain after chain).

So the delay, counted in outer iterations, is set by: the pickled size of the
evaluator (proportional), the number of chains (their transfers compete), and
the number of MPI calls a chain makes per iteration. In wall time it is that
number times the duration of one iteration.

Tried at the level of the launcher, without success:
`MPIR_CVAR_CH4_CMA_ENABLE=1` (with and without `--cap-add SYS_PTRACE`): no
change; `MPIR_CVAR_CH4_SHM_POSIX_IQUEUE_CELL_SIZE` set to anything else (32 KB
to 4 MB): MPICH aborts with "Internal error". 200 `get_status()` calls in a row
per poll (2.3 MB, three receivers): 5 to 31 polls, i.e. better but not
immediate, because the sender has to refill the cells in between.

## Second, separate observation (not explained)

The collector makes one `train()` of 100 optimizer steps (0.14 s on the GPU) per
pass of its main loop, and a pass takes about 1.8 s (334 trainings in 600 s),
so the online training runs at about 3 300 optimizer steps per minute; the same
network trained offline on the same data makes about 96 000 steps per minute.
Where the remaining 1.7 s per pass go (adding data, building and checking the
evaluator, the sends to the chains, receiving snapshots) was not measured.

## What a fix should achieve, and ideas

Goal: a version the collector has sent is available to the chain at its next
poll (or after very few), for an evaluator of about 1 MB and 12 or more chains,
without changing the law of the chain (the installed surrogate must still change
only between sub-chains, as now).

Ideas, none tested inside the library:
- the chain drives the transfer once it has started (repeat the status call
  until the request completes or stops advancing, or switch to a blocking
  receive once `Iprobe` shows the message), instead of one status call per
  iteration;
- a smaller message (raw float32 buffer of the weights instead of the pickled
  module; send only what changed);
- make the collector's sends to different chains not wait on each other.
The second observation suggests looking at the collector loop as well (more
optimizer steps per pass, or less work per pass).

A check for any fix: the toy below with 12 receivers and one call per poll, and
in a real stage the files `versions/<stage>/rank*.csv` (written when
`Stage.installation` is set: one row per received version) or a counter of
`evaluator_is_available() == True`.

## Toy script

Run in the sampling image, e.g.
`mpiexec -n 13 python3 -m mpi4py toy_transfer.py 775785 0.05 1 3 0.02`
(arguments: message size in bytes, period of the receiver's polls in seconds,
MPI calls per poll, rounds, period of the sender's loop in seconds).

```python
import sys, time
import numpy as np
from mpi4py import MPI
comm = MPI.COMM_WORLD; rank = comm.Get_rank(); n = comm.Get_size() - 1
SIZE, PERIOD, CALLS, ROUNDS, CPERIOD = int(float(sys.argv[1])), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
if rank == 0:                      # "collector": answers every request with one pickled object
    obj = np.random.default_rng(0).standard_normal(SIZE // 8)
    bufs = [np.zeros(1, dtype=int) for _ in range(n)]
    reqs = [comm.Irecv(buf=bufs[i], source=i + 1, tag=3) for i in range(n)]
    sends = [None] * n; done = 0
    while done < n * ROUNDS:
        for i in range(n):
            if reqs[i].Get_status():
                reqs[i].Wait(); reqs[i] = comm.Irecv(buf=bufs[i], source=i + 1, tag=3)
                if sends[i] is not None:
                    sends[i].wait()
                sends[i] = comm.isend(obj, dest=i + 1, tag=4); done += 1
        time.sleep(CPERIOD)
    for s in sends:
        s.wait()
else:                              # "chain": one request outstanding, polled once per period
    out = []
    for r in range(ROUNDS):
        comm.Isend(np.array([r + 1], dtype=int), dest=0, tag=3).Wait()
        req = comm.irecv(buf=1 << 27, source=0, tag=4); t0 = time.time(); polls = 0
        while True:
            polls += 1
            if any([req.get_status() for _ in range(CALLS)]):
                break
            time.sleep(PERIOD)
        req.wait(); out.append((polls, round(time.time() - t0, 2)))
    print(f'rank {rank}: (polls, s) {out}', flush=True)
```

## Not known

- Whether other MPI implementations or a multi-node run behave the same (only
  MPICH 4.3.1 in one container was tried).
- How many MPI calls a chain really makes per iteration (the real run matches
  the toy with one call; the snapshot send apparently does not advance the
  transfer).
- Whether the runs of the arXiv paper (other surrDAMH version, network and
  machine) were affected.
