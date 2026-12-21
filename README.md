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

Choose one of the three ways. Tested with Python 3.12.3, PyTorch 2.11.0 (on a GPU, CUDA 13.0)
and 2.16.0 (without a GPU), mpi4py 4.1.1, MPICH 4.3.1, FEniCSx/dolfinx 0.10.0, NumPy 2.2.6,
SciPy 1.16.3, scikit-learn 1.8.0 and 1.10.0, pandas 3.0.3 and 3.1.2.

Installations 1 and 2 (default) can train the neural-network surrogate on a GPU. To use it,
pass `device="auto"` (GPU if available, otherwise CPU) or `device="gpu"` to
`NeuralNetworkUpdater`; the examples use `"auto"`. Without `device`, the network is trained
on the CPU. Sampling itself always runs on the CPU.

### 1. Docker (recommended)

The Docker environment in `.devcontainer/` provides MPI, mpi4py, PyTorch, FEniCSx (needed
only by the GRF example) and Jupyter (base image about 1 GB to download). Clone the repository
(`git clone https://github.com/dom0015/surrDAMH.git`), open its folder in VS Code (with the
Dev Containers extension and Docker running), run the command "Dev Containers: Reopen in
Container" and choose

- `.devcontainer/devcontainer.json` (default): PyTorch with GPU support (about 4.5 GB).
  Runs on any machine; on a machine with an NVIDIA GPU, the NVIDIA driver and the NVIDIA
  Container Toolkit it can also train the network on the GPU.
- `.devcontainer/cpu/devcontainer.json`: a smaller image with PyTorch for the CPU only
  (about 0.7 GB); the network is always trained on the CPU.

VS Code installs SurrDAMH in the container (`pip install -e .`) when it creates it.
Not sure whether the machine has an NVIDIA GPU? Run `nvidia-smi` on it: it lists the GPU if
there is one with its driver installed.

Without VS Code, from the repository root:

```bash
docker build -t surrdamh .devcontainer                          # default (GPU support)
docker build --build-arg TORCH=cpu -t surrdamh .devcontainer    # or: CPU only, smaller
docker run -it -v "$PWD":/work -w /work surrdamh                # add --gpus all to use a GPU
pip install -e .                                                # inside the container
```

### 2. Without Docker

An MPI implementation must already be installed.

```bash
git clone https://github.com/dom0015/surrDAMH.git && cd surrDAMH
pip install -e .
```

This installs PyTorch with GPU support (on Linux, about 4.5 GB; runs on any machine). If the
machine has no NVIDIA GPU (`nvidia-smi` is not found or lists none), or you do not need GPU
training, first install the smaller CPU-only PyTorch (about 0.7 GB):
`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -e .`.
For a specific CUDA version see https://pytorch.org/get-started/locally/.

### 3. Quick try without Docker, MPI and PyTorch (one chain, polynomial surrogate)

```bash
git clone https://github.com/dom0015/surrDAMH.git && cd surrDAMH
pip install -r requirements-minimal.txt      # about 0.4 GB
pip install --no-deps -e .
cd toy_examples && python3 without_mpi.py
```

One chain in one process with a polynomial surrogate; no MPI library, no PyTorch and no GPU
are needed. Several chains, the shared surrogate, the solvers pool and the neural-network
surrogate need way 1 or 2.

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

Run them from `toy_examples/`; the launch command is in each file's header. Most examples end with
an HTML report, `<output directory>/post_processing_output/report_extended.html`; open it in a web
browser. For a notebook, open it in VS Code (or Jupyter) and select the Python of the environment
where SurrDAMH is installed as its kernel.

- `minimal_example.py`: smallest run, plain MH, no surrogate.
- `template_experiment.py`: template to copy for a new experiment: collector and solvers pool, MH followed by DAMH stages with a polynomial surrogate; the alternatives (priors, surrogates, proposals) are in its comments.
- `own_solver.py`: your own `Solver` subclass evaluated inside the samplers.
- `neural_network_random_walk.py`: neural-network surrogate with a random-walk proposal.
- `neural_network_hamiltonian.py`: the same problem with Hamiltonian proposals on the neural-network surrogate; a second component with a flattened likelihood moves between the two separate regions of this posterior.
- `diffusion_grf.py`: advanced workflow (pCN warm-up, Hamiltonian DAMH, held-out test data) on a diffusion problem with a Gaussian random field; needs MPI and FEniCSx (Docker).
- `without_mpi.py`: one chain in one process without MPI and PyTorch (MH, then DAMH with a polynomial surrogate), with an HTML report; run with `python3 without_mpi.py`.
- `notebook_without_mpi.ipynb`: Jupyter notebook with one chain in the notebook kernel, no MPI and no PyTorch (MH, then DAMH with a polynomial surrogate), results and HTML report.
- `notebook_with_mpi.ipynb`: Jupyter notebook that writes an MPI sampling script (neural-network surrogate, Hamiltonian proposals), launches it with `mpiexec` and loads the results.
- `continue_sampling.py`: continuing a finished run with new stages.
- `post_processing.py`: working with the results: posterior mean, covariance and effective sample size, own figures saved to files, the HTML report with own settings; runs without MPI.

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

- Department of Applied Mathematics and Computational Sciences,
  Institute of Geonics of the Czech Academy of Sciences, Ostrava, Czech Republic
- Department of Applied Mathematics, Faculty of Electrical Engineering and Computer Science,
  VSB – Technical University of Ostrava, Czech Republic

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

## Acknowledgements

This work was co-funded by the European Union under Grant Agreement no. 101166718 (EURAD-2 project).
The research was co-funded by the European Union under the project INODIN,
no. CZ.02.01.01/00/23_020/0008487.

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later); see [`LICENSE`](LICENSE).
