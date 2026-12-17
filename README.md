# SurrDAMH

SurrDAMH is a Python library for Bayesian inversion by MCMC sampling of the posterior of
an expensive forward model. It implements Metropolis–Hastings (MH) and delayed-acceptance
MH (DAMH), in which a surrogate model of the forward model is trained during the sampling
and screens the proposals, so that the expensive model is evaluated only for promising
ones. Several chains run in parallel with MPI; they share one surrogate and, optionally, a pool of
solver processes. Available surrogates: polynomial, radial basis functions, nearest neighbours
(kd-tree) and a neural network (PyTorch). Available proposals: random walk, pCN and
Hamiltonian (plus block and mixture combinations).

## Installation

The recommended way is the Docker environment in `.devcontainer/` (based on the dolfinx
image). It provides MPI, mpi4py, the Python dependencies and FEniCSx, which only the GRF
example needs.

- Open the repository in VS Code with the Dev Containers extension and choose
  "Reopen in Container", or
- build and start it yourself from the repository root:
  `docker build -t surrdamh .devcontainer && docker run -it -v "$PWD":/work -w /work surrdamh`.

Then, inside the container: `pip install -e .`

Alternative (an MPI implementation must already be installed; the library itself does not
need FEniCSx):
`pip install "git+https://github.com/dom0015/surrDAMH.git@v2.0.0"`

GPU training of the neural-network surrogate: pass `device="cuda"` to `NeuralNetworkUpdater`;
in Docker, also uncomment the `runArgs` line in `.devcontainer/devcontainer.json` (needs the
NVIDIA driver and the NVIDIA Container Toolkit). Sampling itself runs on the CPU.

### Quick try without Docker and MPI (one chain)

```bash
git clone https://github.com/dom0015/surrDAMH.git && cd surrDAMH
pip install .
cd toy_examples && python3 one_process_only.py
```

This runs one chain in one process (no MPI library needed). Several chains, the shared
surrogate and the solvers pool need MPI (use the Docker environment above).

## Minimal usage

```python
import surrDAMH
from surrDAMH.proposals import RandomWalk
from solver_examples.solver_spec_examples import SolverSpecExample1   # from toy_examples/

conf = surrDAMH.Configuration(output_dir="out_minimal_example", use_collector=False, no_solvers=1)
prior = surrDAMH.distributions.PriorIndependentComponents([
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
])
likelihood = surrDAMH.distributions.Normal(mean=[5.0], sd=1.0)       # observed data, noise sd
stages = [surrDAMH.stages.Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=500)]

problem = surrDAMH.Problem(prior, likelihood, solver=SolverSpecExample1())
run = problem.run_sampling(conf, stages)
```

Run it from `toy_examples/` (2 processes is the minimum; more processes give more chains):

```bash
cd toy_examples && mpiexec -n 2 python3 -m mpi4py minimal_example.py
```

## Examples (`toy_examples/`)

Run them from `toy_examples/`; the launch command is in each file's header.

- `minimal_example.py`: smallest run, plain MH, no surrogate.
- `typical_example.py`: typical workflow with collector and solvers pool, MH followed by DAMH stages with a polynomial surrogate.
- `own_solver.py`: your own `Solver` subclass evaluated inside the samplers.
- `neural_network_surrogate.py`: neural-network surrogate instead of the polynomial one.
- `hamiltonian_neural_network_example.py`: Hamiltonian proposal on a neural-network surrogate, with an HTML report.
- `sampling_diffusion_grf.py`: advanced workflow (pCN warm-up, Hamiltonian DAMH, held-out test data) on a diffusion problem with a Gaussian random field; needs MPI and FEniCSx (Docker).
- `one_process_only.py`: one chain in one process without MPI (MH, then DAMH with a polynomial surrogate); run with `python3 one_process_only.py`.
- `continue_sampling_example.py`: continuing a finished run with new stages.
- `post_processing_with_html_report.py`: single-process sampling followed by plots and an HTML report.

## Documentation

Start at [`docs/README.md`](docs/README.md). Pages in `docs/`:

- `concepts.md`: Bayesian setting, MH, DAMH.
- `configuration.md`: all `Configuration` fields.
- `stages.md`: all `Stage` fields.
- `writing_a_solver.md`: the `Solver` contract, `SolverSpec`, the solvers pool.
- `writing_a_surrogate.md`: the `Updater`/`Evaluator` contract.
- `outputs.md`: on-disk layout, `read_run`.
- `running.md`: process counts, `mpiexec`, local runs, continuation, tests.

## Tests

`./run_tests.sh` (fast unit tests; see the script header for the other modes).

## Authors and contact

Simona Bérešová, simona.beresova@ugn.cas.cz

## Citation

If you use SurrDAMH, please cite the method paper:

S. Bérešová, M. Béreš, T. Luber, S. Sysala, *Delayed acceptance sampling with Hamiltonian
proposal subchains for random field materials inference*, arXiv:2606.14743, 2026
(submitted to Optimization Methods and Software).
https://doi.org/10.48550/arXiv.2606.14743

```bibtex
@misc{beresova2026delayed,
  author        = {Bérešová, S. and Béreš, M. and Luber, T. and Sysala, S.},
  title         = {Delayed acceptance sampling with {H}amiltonian proposal subchains
                   for random field materials inference},
  year          = {2026},
  eprint        = {2606.14743},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2606.14743},
  note          = {Submitted to Optimization Methods and Software}
}
```

To refer to this version of the software:

S. Bérešová, *SurrDAMH: surrogate-accelerated delayed-acceptance Metropolis–Hastings sampling
for Bayesian inversion*, version 2.0.0, 2026. https://github.com/dom0015/surrDAMH/tree/v2.0.0

```bibtex
@software{surrdamh_v2,
  author  = {Bérešová, Simona},
  title   = {{SurrDAMH}: surrogate-accelerated delayed-acceptance
             {M}etropolis--{H}astings sampling for {B}ayesian inversion},
  version = {2.0.0},
  year    = {2026},
  url     = {https://github.com/dom0015/surrDAMH/tree/v2.0.0}
}
```

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later); see [`LICENSE`](LICENSE).
