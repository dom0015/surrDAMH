#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPI tests for what a spawned solvers-pool child can import.

The child is started as ``python process_CHILD.py``: its ``sys.path`` does not contain the
driver script's directory, and ``sys.path[0]`` would be the library package directory. These
tests lay out a small user project the way the toy examples do (a ``SolverSpec`` subclass in a
module next to the driver, a solver module importing local helper code) and run it with a
``PYTHONPATH`` that has **no empty entry**, so the working directory is not importable in the
child by accident.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

import surrDAMH

from .conftest import requires_mpiexec, stage_sample_files

pytestmark = [pytest.mark.mpi, requires_mpiexec]

LIBRARY_ROOT = str(Path(surrDAMH.__file__).resolve().parent.parent)

SOLVER_SOURCE = '''\
import numpy as np

import surrDAMH
from surrDAMH.solvers import Solver
{extra_import}
print("CHILD_SURRDAMH_FILE", surrDAMH.__file__, flush=True)


class UserSolver(Solver):
    def __init__(self, solver_id=0, output_dir=None, scale=1.0):
        self.no_parameters = 2
        self.no_observations = 2
        self.scale = scale

    def set_parameters(self, parameters):
        self.parameters = np.asarray(parameters, dtype=float).reshape(-1)

    def get_observations(self):
        return {forward}
'''

SPEC_SOURCE = '''\
from surrDAMH.solver_specification import SolverSpec


class UserSpec(SolverSpec):
    def __init__(self, scale=1.0):
        super().__init__(solver_module_path="models/user_solver.py", solver_module_name="user_solver",
                         solver_class_name="UserSolver", solver_parameters={{"scale": scale}})


class FixedStart:
    """Initial-sample 'distribution' from the driver's directory (part of the broadcast conf)."""

    def rvs(self):
        return [0.1, -0.1]
'''

DRIVER_SOURCE = '''\
import os

import surrDAMH
from surrDAMH.proposals import RandomWalk
from surrDAMH.stages import Stage

{spec_import}

conf = surrDAMH.Configuration(output_dir=os.path.abspath("out_run"), use_collector=False, no_solvers=1,
                              paths_to_append={paths_to_append!r}{conf_extra})
prior = surrDAMH.distributions.PriorIndependentComponents([
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
    surrDAMH.distributions.NormalComponent(mu=0.0, sigma=1.0),
])
likelihood = surrDAMH.distributions.Normal(mean=[0.3, -0.2], sd=0.5)
problem = surrDAMH.Problem(prior, likelihood, solver={spec_expression})
problem.run_sampling(conf, [Stage(algorithm="MH", proposal=RandomWalk(scale=0.5), max_evaluations=40)])
'''


PLAIN_SPEC_IMPORT = "from surrDAMH.solver_specification import SolverSpec"
PLAIN_SPEC_EXPRESSION = ('SolverSpec(solver_module_path="models/user_solver.py", solver_module_name="user_solver", '
                         'solver_class_name="UserSolver", solver_parameters={"scale": 1.0})')


def write_project(root: Path, extra_import: str = "", forward: str = "self.scale * self.parameters",
                  paths_to_append: list[str] | None = None, helpers: str | None = None,
                  subclass_spec: bool = True) -> Path:
    """
    Write driver.py, user_specs.py, models/user_solver.py (and helpers/solvers.py) into root.

    ``subclass_spec``: the driver passes ``user_specs.UserSpec()`` (a ``SolverSpec`` subclass from
    the driver's directory) and starts the chain from ``user_specs.FixedStart()`` if True, an
    equivalent plain ``SolverSpec`` and the default prior start otherwise.
    """
    (root / "models").mkdir()
    (root / "models" / "user_solver.py").write_text(SOLVER_SOURCE.format(extra_import=extra_import,
                                                                          forward=forward))
    (root / "user_specs.py").write_text(SPEC_SOURCE.format())
    if helpers is not None:
        (root / "helpers").mkdir()
        # deliberately named like the library module surrDAMH/solvers.py
        (root / "helpers" / "solvers.py").write_text(textwrap.dedent(helpers))
    driver = root / "driver.py"
    if subclass_spec:
        spec_import, spec_expression = "from user_specs import FixedStart, UserSpec", "UserSpec()"
        conf_extra = (',\n                              initial_sample_type="user_specified",'
                      ' initial_samples_distribution=FixedStart()')
    else:
        spec_import, spec_expression, conf_extra = PLAIN_SPEC_IMPORT, PLAIN_SPEC_EXPRESSION, ""
    driver.write_text(DRIVER_SOURCE.format(paths_to_append=paths_to_append, spec_import=spec_import,
                                           spec_expression=spec_expression, conf_extra=conf_extra))
    return driver


def env_without_cwd_entry() -> dict:
    """PYTHONPATH with the library under test first and without empty (= current directory) entries."""
    entries = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    return {"PYTHONPATH": os.pathsep.join([LIBRARY_ROOT] + entries)}


def assert_child_used_library_under_test(stdout: str) -> None:
    lines = [line for line in stdout.splitlines() if line.startswith("CHILD_SURRDAMH_FILE")]
    assert lines, "the solver module was never imported in a child"
    for line in lines:
        assert line.split(maxsplit=1)[1].startswith(LIBRARY_ROOT), line


def test_spec_subclass_from_driver_directory_reaches_child(tmp_path, run_mpi):
    """A SolverSpec subclass and an initial-sample distribution defined next to the driver work in pool mode."""
    driver = write_project(tmp_path)
    result = run_mpi(driver, n=2, timeout=120, env=env_without_cwd_entry())
    assert result.returncode == 0 and not result.timed_out, result.describe()
    assert "No module named" not in result.stderr, result.describe()
    assert_child_used_library_under_test(result.stdout)
    assert stage_sample_files(tmp_path / "out_run", "alg0000_MH"), result.describe()


def test_relative_paths_to_append_and_user_module_named_solvers_in_child(tmp_path, run_mpi):
    """The child applies a relative paths_to_append and resolves `solvers` to the user's module."""
    helpers = '''\
        import numpy as np

        def user_forward(parameters, scale):
            return scale * np.asarray(parameters)
        '''
    driver = write_project(tmp_path, extra_import="from solvers import user_forward",
                           forward="user_forward(self.parameters, self.scale)",
                           paths_to_append=["helpers"], helpers=helpers, subclass_spec=False)
    result = run_mpi(driver, n=2, timeout=120, env=env_without_cwd_entry())
    assert result.returncode == 0 and not result.timed_out, result.describe()
    assert_child_used_library_under_test(result.stdout)
    assert stage_sample_files(tmp_path / "out_run", "alg0000_MH"), result.describe()


def test_missing_solver_dependency_gives_clear_error(tmp_path, run_mpi):
    """A solver module importing an unreachable module aborts with a message naming it and the fix."""
    driver = write_project(tmp_path, extra_import="import no_such_module_for_child_test  # noqa: F401",
                           subclass_spec=False)
    result = run_mpi(driver, n=2, timeout=120, env=env_without_cwd_entry())
    assert not result.timed_out, result.describe()
    assert result.returncode != 0, result.describe()
    assert "needs module 'no_such_module_for_child_test'" in result.stderr, result.describe()
    assert "user_solver.py" in result.stderr, result.describe()
    assert "paths_to_append" in result.stderr and "PYTHONPATH" in result.stderr, result.describe()
