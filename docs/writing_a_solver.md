# Writing a solver

A solver wraps the forward model `G`: parameters in, observations out. Subclass
`surrDAMH.solvers.Solver`.

## The `Solver` contract

```python
class MySolver(surrDAMH.solvers.Solver):
    def __init__(self, solver_id=0, output_dir=None, **your_params):
        super().__init__(solver_id, output_dir, no_parameters=..., no_observations=...)
        ...
    def get_observations(self):
        ...  # run the model on self.parameters, return an (no_observations,) array
```

`set_parameters` has a working default since 2026-09-21: it stores the array in
`self.parameters` and raises `ValueError` if its size differs from `no_parameters` (when
that attribute is set). Override it only if the model needs the parameters in another form.
`no_parameters`/`no_observations` are *declared* on `Solver` as `int` but not assigned, so a
type checker (Pylance/pyright) knows every solver has them as plain `int` —
`surrDAMH.Problem(prior, likelihood, solver=my_solver)` type-checks and, at run time, reads
these two attributes off `my_solver` to resolve `no_parameters`/`no_observations` for the
whole run (see `docs/configuration.md`'s "Sizes" section) if nothing else pins them first. Set
them via `super().__init__(...)` or by plain assignment — **always declare both**, since a
solver that sets neither raises `AttributeError` at the attribute the first time anything
reads it (instead of silently reporting `None`), and `Problem` then has one less source to
resolve the sizes from. A `SolverSpec` cannot be inspected this way (point 2 of the "Sizes"
precedence list does not apply to it — it is not imported until the run starts), so a script
that passes a `SolverSpec` needs the prior/likelihood (or an explicit `no_parameters=`/
`no_observations=`) to supply the sizes instead.

- `__init__(solver_id, output_dir, **kwargs)`: `solver_id` identifies this instance
  (e.g. the spawned child's rank, or the sampler rank running it locally) — key any
  scratch files by it if you write to disk, since the same class may be instantiated
  concurrently by several processes. `output_dir`, if given, is created the first time you read `self.output_dir` (2026-09-22; it used to be created eagerly, leaving an empty directory per solver that never wrote anything).
- `set_parameters(parameters)` / `get_observations() -> (no_observations,)`: the two-step
  contract; `__call__` and `set_parameters_and_get_observations` compose them. A solver
  instance is called repeatedly with different parameters — it must not depend on
  anything from a previous call beyond what `set_parameters` just set.
- `solver_tag`: a model that can fail may return `(observations, tag)` from
  `get_observations()` instead of the bare array; the tuple is detected automatically
  (the former `Configuration.solver_returns_tag` flag was removed on 2026-09-21). `tag < 0`
  marks a failed solve (the solvers pool then substitutes zeros and forwards the negative tag).
  `tag = -2` is **reserved by the library** and must not be returned by a solver: it
  marks a proposal that was not finite and therefore never reached the solver at all
  (`surrDAMH.modules.algorithms.SOLVER_TAG_NONFINITE_PROPOSAL`, 2026-09-20). Like any
  negative tag it yields `log_likelihood = -inf` and keeps the sample out of the
  surrogate training data.
- `visualize_solution(show=False) -> list[(figure, axes)]`: optional, called by
  `SamplingRun.write_report()` on the best-fit sample; default returns `[]`.
- Optional duck-typed attributes (checked with `hasattr`, not required): `par_names`
  (parameter names, used in the HTML report), `field_builder`/`coords`/
  `measurement_points` (all three together enable the report's posterior-field-statistics
  section).

`parameters` received by `set_parameters` are already in PHYSICAL space (post
`prior.transform`, see `docs/concepts.md`) — a solver never sees internal-space samples.

## `SolverSpec`: constructing a solver out-of-process

```python
solver_spec = surrDAMH.solver_specification.SolverSpec(
    solver_module_path="/absolute/path/to/my_solver.py",
    solver_module_name="my_solver",
    solver_class_name="MySolver",
    solver_parameters={"some_kwarg": 1.0},
)
```

`get_solver_from_spec` imports `solver_module_path` fresh with
`importlib.util.spec_from_file_location` and instantiates
`solver_class_name(**solver_parameters, solver_id=..., output_dir=...)`. Required
whenever `Configuration.use_solvers_pool=True` (the pool rank loads the class once per
spawned child); optional when `use_solvers_pool=False` (an already-built `Solver`
instance passed as `Problem(..., solver=my_solver)` also works there).

**`solver_module_path` is stored absolute.** Since WS5 (2026-09-17), `SolverSpec`
resolves a relative path with `os.path.abspath` in `__post_init__`
(`SolverSpec.resolve_module_path()`, called again by `Problem.__init__` so that
subclasses defining their own `__init__` are covered too). The resolution happens on the
**launching rank, at construction time**, so what the solvers pool broadcasts to its
spawned children is always an absolute path. A relative path like
`"solver_examples/solver_examples.py"` (what the `toy_examples` specs use, hence the
documented `cd toy_examples/` step) is therefore resolved against the working directory
of the process that builds the spec — build the spec before any `os.chdir`.

**What a spawned child can import.** A child is started as `python process_CHILD.py`
and does not inherit the parent's `sys.path`; in particular the directory of your driver
script is not on it. The library therefore takes care of three things:

- the child receives a plain `SolverSpec` with the four fields above, even if you pass a
  subclass (such as the `toy_examples` `SolverSpecExample*` classes), so the module that
  defines the subclass need not be importable in the child;
- the library's own package directory is removed from the child's `sys.path`, so a local
  module named like a library module (`solvers`, `core`, `stages`, ...) is not shadowed by
  the library file;
- `Configuration.paths_to_append` is applied in the child as well, each entry made
  absolute against the launching working directory.

So if your *solver module* imports local code from another directory, list that directory
in `paths_to_append` (or put it on `PYTHONPATH`, which children inherit). If the import
still fails, the child stops with a `ModuleNotFoundError` naming the missing module, the
solver file and the `sys.path` it searched. One case remains outside the library's reach:
objects of your own classes inside `solver_parameters` are unpickled before
`paths_to_append` is applied, so their module must be on `PYTHONPATH`.

## How the pool spawns children

With `use_solvers_pool=True`, the rank at `Configuration.rank_solvers_pool` spawns
`no_solvers` children via `MPI.COMM_SELF.Spawn(sys.executable, [process_CHILD.py,
solver_id, output_dir], maxprocs=solver_maxprocs)` and broadcasts `[conf, solver_spec]`
(as the child-safe copies described above) to each; every child then loops: receive parameters, call
`solver.set_parameters`/`get_observations`, send the result back, until it receives the
terminate signal. The pool rank itself never calls the solver directly — it only routes
requests from sampler ranks to whichever child is free. See `docs/running.md` for the
resulting process-count table and `library_notes/00_overview.md` §7 for the full
request/response protocol.

## Two checks that catch a mis-declared solver

- **Start-up (solver-pool only):** every spawned child gathers its own declared
  `(no_parameters, no_observations)` (`None` if the solver sets neither attribute) to the
  pool rank, which compares them against the resolved `Configuration` values and aborts the
  job with a `ValueError` naming the `solver_id` and both sets of values on a mismatch. A
  solver that declares neither attribute only gets a printed warning, not an error — declare
  both if you want the mismatch caught here rather than at first evaluation.
- **First evaluation (every run):** the first time a solver (in-process, spawned child, or
  `Stage.use_only_surrogate=True`) returns observations, their shape is checked against
  `(no_observations,)`; a mismatch raises `ValueError` naming the solver class and the two
  shapes. Checked once per stage, not every call, to keep the per-evaluation overhead at
  zero.
