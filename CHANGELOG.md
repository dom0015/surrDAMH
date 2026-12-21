# Changelog

## 2.0.0

Changes from version 1.0. The library was rewritten; a problem set up for 1.0 has to be set up again.

- **Set-up in Python instead of JSON.** A run is described in a Python script (`Problem`,
  `Configuration`, a list of `Stage`s) and started with `mpiexec -n N python3 -m mpi4py script.py`,
  instead of a JSON configuration file and `run.py`. A forward model still provides
  `set_parameters` and `get_observations`; it is now a subclass of `surrDAMH.Solver`, run inside the
  samplers or in spawned processes (`SolverSpec`).
- **Proposals.** Besides the Gaussian random walk: pCN (also with a reference covariance), Hamiltonian
  proposals on the gradients of the surrogate, and block and mixture combinations. The proposal
  parameters can be tuned during a stage and are handed over to the following stages.
- **Delayed acceptance with sub-chains:** several surrogate steps between two evaluations of the model.
- **Surrogates.** Polynomial and radial basis functions as before, plus nearest neighbours and a
  neural network (PyTorch, optionally trained on a GPU). A surrogate can be saved and restored.
- **Running.** One chain can run in one process without MPI and without PyTorch. A finished run
  can be continued.
- **Outputs.** A new on-disk format with a run manifest (not compatible with 1.0), an HTML
  report, and a selection file for the chains that form the posterior.
- **Examples.** New examples in `toy_examples/`, among them a diffusion problem with a Gaussian
  random field solved with FEniCSx; the "Darcy" example of 1.0 and its dependencies are gone.
- **Experimental** (may change): the automatic mode and the stage options `exact_step_*`,
  `audit_prerejected`, `polyak_averaging`, `surrogate_error_model`, `installation`.
- **Licence:** GPL-3.0-or-later (version 1.0 had no licence file).
