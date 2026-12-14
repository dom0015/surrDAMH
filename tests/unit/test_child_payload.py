#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for what the solvers pool sends to a spawned child (``process_SOLVER.child_payload``)
and for the error raised when a solver module cannot import one of its dependencies
(``solvers.get_solver_from_spec``).
"""

from __future__ import annotations

import os
import pickle
import sys

import pytest

import surrDAMH
from surrDAMH.process_SOLVER import child_payload
from surrDAMH.solver_specification import SolverSpec
from surrDAMH.solvers import get_solver_from_spec

pytestmark = pytest.mark.unit

USER_MODULE_SOURCE = '''\
from surrDAMH.solver_specification import SolverSpec


class UserSpec(SolverSpec):
    def __init__(self):
        super().__init__(solver_module_path="models/user_solver.py", solver_module_name="user_solver",
                         solver_class_name="UserSolver", solver_parameters={"scale": 2.0})


class UserDistribution:
    def rvs(self):
        return [0.0, 0.0]
'''


@pytest.fixture
def user_module(tmp_path, monkeypatch):
    """A throw-away module ``child_payload_user_module`` with a SolverSpec subclass and a distribution."""
    (tmp_path / "child_payload_user_module.py").write_text(USER_MODULE_SOURCE)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    import child_payload_user_module
    yield child_payload_user_module
    sys.modules.pop("child_payload_user_module", None)


def test_child_receives_payload_loadable_without_user_module(user_module, tmp_path, monkeypatch):
    user_spec = user_module.UserSpec()
    conf = surrDAMH.Configuration(output_dir=str(tmp_path / "out"), use_collector=False, use_solvers_pool=False,
                                  paths_to_append=["helpers", "/abs/dir"], initial_sample_type="user_specified",
                                  initial_samples_distribution=user_module.UserDistribution())
    child_conf, child_spec = child_payload(conf, user_spec)

    assert type(child_spec) is SolverSpec
    assert child_spec.solver_module_path == str(tmp_path / "models" / "user_solver.py")
    assert (child_spec.solver_module_name, child_spec.solver_class_name) == ("user_solver", "UserSolver")
    assert child_spec.solver_parameters == {"scale": 2.0}
    assert child_conf.paths_to_append == [str(tmp_path / "helpers"), "/abs/dir"]
    assert child_conf.initial_samples_distribution is None
    assert (child_conf.no_parameters, child_conf.output_dir) == (conf.no_parameters, conf.output_dir)
    # the originals are untouched
    assert type(user_spec) is user_module.UserSpec
    assert conf.paths_to_append == ["helpers", "/abs/dir"]
    assert isinstance(conf.initial_samples_distribution, user_module.UserDistribution)
    assert isinstance(conf.requested_posterior_fields()["initial_samples_distribution"], user_module.UserDistribution)

    # what a child does: unpickle with the user module gone
    data = pickle.dumps([child_conf, child_spec])
    original_data = [pickle.dumps(user_spec), pickle.dumps(conf)]
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(tmp_path)])
    sys.modules.pop("child_payload_user_module", None)
    restored_conf, restored_spec = pickle.loads(data)
    assert type(restored_spec) is SolverSpec
    assert restored_conf.paths_to_append == child_conf.paths_to_append
    assert restored_conf.requested_posterior_fields()["initial_samples_distribution"] is None
    for original in original_data:  # the originals would not load
        with pytest.raises(ModuleNotFoundError):
            pickle.loads(original)


def test_missing_solver_dependency_message(tmp_path):
    solver_file = tmp_path / "broken_solver.py"
    solver_file.write_text("import no_such_module_for_unit_test  # noqa: F401\n")
    spec = SolverSpec(solver_module_path=str(solver_file), solver_module_name="broken_solver",
                      solver_class_name="Broken", solver_parameters={})
    with pytest.raises(ModuleNotFoundError) as excinfo:
        get_solver_from_spec(spec)
    message = str(excinfo.value)
    assert excinfo.value.name == "no_such_module_for_unit_test"
    assert "needs module 'no_such_module_for_unit_test'" in message
    assert str(solver_file) in message
    assert "paths_to_append" in message and "PYTHONPATH" in message
    assert repr(sys.path[0]) in message
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


def test_spec_loads_unchanged_when_dependency_present(tmp_path, monkeypatch):
    (tmp_path / "dep_for_unit_test.py").write_text("FACTOR = 3.0\n")
    solver_file = tmp_path / "ok_solver.py"
    solver_file.write_text(
        "from dep_for_unit_test import FACTOR\n"
        "from surrDAMH.solvers import Solver\n\n\n"
        "class Ok(Solver):\n"
        "    def __init__(self, solver_id=0, output_dir=None, scale=1.0):\n"
        "        self.scale = FACTOR * scale\n"
        "        self.solver_id = solver_id\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = SolverSpec(solver_module_path=str(solver_file), solver_module_name="ok_solver",
                      solver_class_name="Ok", solver_parameters={"scale": 2.0})
    solver = get_solver_from_spec(spec, solver_id=4, solver_output_dir=os.fspath(tmp_path))
    assert (solver.scale, solver.solver_id) == (6.0, 4)
    sys.modules.pop("dep_for_unit_test", None)
