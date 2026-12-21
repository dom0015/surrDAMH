# Writing a solver

A solver wraps the forward model `G`: parameters in, observations out. Subclass
`surrDAMH.Solver` (the same class as `surrDAMH.solvers.Solver`).

## The `Solver` contract

```python
class MySolver(surrDAMH.Solver):
    def __init__(self, solver_id=0, output_dir=None, my_option=1.0):
        super().__init__(solver_id, output_dir, no_parameters=3, no_observations=2)
        ...
    def get_observations(self):
        ...  # run the model on self.parameters, return an (no_observations,) array
```

- `__init__(solver_id, output_dir, no_parameters, no_observations)`: `solver_id`
  identifies the instance (rank of the spawned child, or of the sampler running it
  locally). Key scratch files by it: several instances run concurrently. `output_dir` is
  created the first time `self.output_dir` is read. Keep both keyword arguments in your own
  `__init__`; the library passes them when it builds the solver from a `SolverSpec`.
- `no_parameters`, `no_observations`: declare both, via `super().__init__(...)` or by
  assignment. `Problem` reads them from a solver instance to resolve the sizes of the run.
  A `SolverSpec` carries no sizes: give them on the prior and the likelihood (`dim=` or a
  vector) or as `Problem(no_parameters=..., no_observations=...)`. They must agree with the
  prior and the likelihood.
- `set_parameters(parameters)`: the default stores the array in `self.parameters` and raises
  `ValueError` if its size differs from `no_parameters`. Override it only if the model needs
  the parameters in another form.
- `get_observations()`: returns an array of shape `(no_observations,)`. The shape is
  checked on the first evaluation of each stage and a mismatch raises `ValueError`.

The parameters are in physical space (after `prior.transform`, see `docs/concepts.md`). One
instance is called many times; it must not depend on anything from a previous call except
what `set_parameters` stored.

**Failures.** A model that can fail may return `(observations, tag)` from
`get_observations()`. `tag < 0` marks a failed solve: the log-likelihood is `-inf`, the
sample is kept out of the surrogate training data, and (in a solvers pool) zeros are
passed on as observations. Do not use `tag = -2`; the library uses it for non-finite
proposals that never reach the solver. A failed solve of the initial sample stops the run
with `RuntimeError`.

**Optional extras** for `SamplingRun.write_report()`: `visualize_solution(show=False)`
returns a list of matplotlib `(figure, axes)` pairs for the best-fit sample (default: none);
a `par_names` attribute gives parameter names; a solver of a spatial field that has the attributes
`field_builder`, `coords` and `measurement_points` (see
`toy_examples/solver_examples/diffusion_grf_solver.py`) adds the posterior mean and standard deviation of
the field to the report. These need a `Solver` instance, i.e. `use_solvers_pool=False`.

## Where the solver runs

| `Configuration` | The solver runs | `Problem(solver=...)` |
|---|---|---|
| `use_solvers_pool=False` | inside every sampler process | a `Solver` instance or a `SolverSpec` |
| `use_solvers_pool=True` (default) | in `no_solvers` processes spawned by one pool rank, each on `solver_maxprocs` MPI processes | a `SolverSpec` |

Defaults: `no_solvers=2`, `solver_maxprocs=1`. The process-count table is in
`docs/running.md`. The pool rank only routes requests; each child builds its solver once.
Without the pool every sampler rank builds its own instance, so keep the constructor
deterministic (seed any random data).

## `SolverSpec`

A `SolverSpec` tells a spawned process how to build the solver:

```python
solver_spec = surrDAMH.SolverSpec(
    solver_module_path="my_solver.py",     # file defining the class
    solver_module_name="my_solver",        # name the module is imported under
    solver_class_name="MySolver",
    solver_parameters={"my_option": 1.0},  # keyword arguments of the constructor
)
```

The child calls `MySolver(**solver_parameters, solver_id=..., output_dir=...)`; do not put
`solver_id` or `output_dir` into `solver_parameters`. A relative path is made absolute
when the spec is created, so create the spec before any `os.chdir`.

The sampling script itself can hold the class only if everything else in it is under
`if __name__ == "__main__":` (the file is imported afresh in every child).

**Imports in the child.** A child does not inherit the launcher's `sys.path`. If your solver
module imports code from another directory, list it in `Configuration.paths_to_append`
(applied in the children too) or put it on `PYTHONPATH`. Objects of your own classes inside
`solver_parameters` are unpickled before `paths_to_append` is applied, so their module must
be on `PYTHONPATH`. A failed import stops the child with a `ModuleNotFoundError` that names
the module, the solver file and the searched `sys.path`.

With the pool, every child reports its declared sizes at start-up; a mismatch with the
configuration aborts the run with a `ValueError`.

## Synthetic data

`calculate_artificial_observations(parameters, solver_instance=...)` (or `solver_spec=...`)
returns the model's observations as a flat array, to build a likelihood from:

```python
observations = surrDAMH.solvers.calculate_artificial_observations(
    solver_instance=my_solver, parameters=[-2, 2])
likelihood = surrDAMH.distributions.Normal(mean=observations, sd=1.0)
```

## Examples

- `toy_examples/own_solver.py`: a `Solver` subclass evaluated inside the samplers.
- `toy_examples/template_experiment.py`: a `SolverSpec` with the solvers pool.
- `toy_examples/solver_examples/`: example solvers and their specs.
