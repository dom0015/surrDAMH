#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smoke test of ``toy_examples/hamiltonian_neural_network_example.py`` (neural-network surrogate,
MH warm-up, DAMH with a tuned Hamiltonian step, DAMH with that step fixed, HTML report).

The example file itself is run under MPI (3 ranks) from a copy in ``tmp_path``: only the output
directory and the evaluation budgets are replaced by short ones, and ``solver_examples`` is
copied next to it. Asserted: exit 0, a non-empty sample file per stage and sampler, and the
HTML report written.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from .conftest import requires_mpiexec, sampling_output, stage_sample_files

pytestmark = [pytest.mark.mpi, requires_mpiexec]

TOY_EXAMPLES = Path(__file__).resolve().parents[2] / "toy_examples"


def test_hamiltonian_neural_network_example_runs(tmp_path, run_mpi):
    source = (TOY_EXAMPLES / "hamiltonian_neural_network_example.py").read_text()
    for old, new in [('output_dir="out_hamiltonian_neural_network"', f'output_dir="{tmp_path / "result"}"'),
                     ("max_evaluations=1000", "max_evaluations=200"),
                     ("max_evaluations=1500", "max_evaluations=200"),
                     ("max_evaluations=3000", "max_evaluations=300")]:
        assert old in source, old
        source = source.replace(old, new)
    script = tmp_path / "hamiltonian_neural_network_example.py"
    script.write_text(source)
    shutil.copytree(TOY_EXAMPLES / "solver_examples", tmp_path / "solver_examples",
                    ignore=shutil.ignore_patterns("__pycache__", "out_*"))

    result = run_mpi(script, n=3, timeout=300)

    assert not result.timed_out, result.describe()
    assert result.returncode == 0, result.describe()
    output_dir = tmp_path / "result"
    for stage in ("alg0000_MH-adaptive", "alg0001_DAMH-SMU", "alg0002_DAMH-SMU"):
        files = stage_sample_files(output_dir, stage)
        assert [f.name for f in files] == ["rank0000.csv", "rank0001.csv"], stage + "\n" + result.describe()
        assert all(f.stat().st_size > 0 for f in files), stage + "\n" + result.describe()
    assert sampling_output(output_dir).is_dir()
    assert (output_dir / "post_processing_output" / "report_extended.html").is_file(), result.describe()
