# SurrDAMH documentation

SurrDAMH is a Python library for Bayesian inversion by MCMC sampling: Metropolis–Hastings (MH) and
delayed-acceptance MH (DAMH) with a surrogate model trained during the sampling, with parallel
chains (mpi4py). Installation, a minimal example and the citation are in the main
[README](../README.md).

This documentation was written with the use of AI: the Claude models of Anthropic, through Claude Code.

## Pages

| Page | Covers |
|---|---|
| [`concepts.md`](concepts.md) | Bayesian setting, the prior's internal coordinates, MH, DAMH |
| [`configuration.md`](configuration.md) | Every `Configuration` field |
| [`stages.md`](stages.md) | Every `Stage` field and the proposals |
| [`writing_a_solver.md`](writing_a_solver.md) | The `Solver` contract, `SolverSpec`, the solvers pool |
| [`writing_a_surrogate.md`](writing_a_surrogate.md) | The `Updater`/`Evaluator` contract and the shipped surrogates |
| [`outputs.md`](outputs.md) | Files written by a run, reading the results |
| [`running.md`](running.md) | Process counts, `mpiexec`, running without MPI, continuing a run, tests |

## Quick start

From `toy_examples/`:

```bash
mpiexec -n 2 python3 -m mpi4py minimal_example.py       # plain MH, no surrogate
mpiexec -n 4 python3 -m mpi4py template_experiment.py   # MH, then DAMH with a polynomial surrogate
python3 without_mpi.py                                  # one chain without MPI
```

`template_experiment.py` is the starting point for a new experiment: copy it and edit its numbered
sections (forward model, prior and likelihood, configuration, surrogate, stages); the alternatives
are in its comments.

## Examples (`toy_examples/`)

The launch command is in each file's header.

- **basic**: `minimal_example.py`, `own_solver.py`
- **template**: `template_experiment.py`
- **without MPI and PyTorch**: `without_mpi.py`
- **neural-network surrogate**: `neural_network_random_walk.py`, `neural_network_hamiltonian.py`
  (the same problem with a Hamiltonian proposal)
- **advanced** (pCN warm-up, Hamiltonian proposal in 20 dimensions, held-out test data, surrogate
  restart; needs FEniCSx): `diffusion_grf.py`
- **Jupyter notebooks**: `notebook_without_mpi.ipynb`, `notebook_with_mpi.ipynb`
- **continuing a run, working with the results**: `continue_sampling.py`, `post_processing.py`
