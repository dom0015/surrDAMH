#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Executes the user notebooks ``toy_examples/notebook_without_mpi.ipynb`` and
``toy_examples/notebook_with_mpi.ipynb`` end to end with nbconvert, from a copy of
``toy_examples`` in ``tmp_path`` (nothing is written into the repository).

Asserted: no cell raises, the run manifest of the output directory exists, the HTML report
was written and the plots are shown in the notebook (``import surrDAMH`` leaves the inline backend
of a Jupyter kernel alone). The MPI notebook launches ``mpiexec`` itself (3 ranks), so it needs MPI
and PyTorch.
Skipped when nbconvert / ipykernel are not installed.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from .conftest import requires_mpiexec

pytestmark = [pytest.mark.mpi, requires_mpiexec]

TOY_EXAMPLES = Path(__file__).resolve().parents[2] / "toy_examples"


def _execute(notebook: str, workdir: Path, timeout: int = 600):
    nbformat = pytest.importorskip("nbformat")
    preprocessors = pytest.importorskip("nbconvert.preprocessors")
    pytest.importorskip("ipykernel")
    path = TOY_EXAMPLES / notebook
    assert path.is_file(), path
    shutil.copy(path, workdir / notebook)
    shutil.copytree(TOY_EXAMPLES / "solver_examples", workdir / "solver_examples",
                    ignore=shutil.ignore_patterns("__pycache__", "out_*"))
    nb = nbformat.read(str(workdir / notebook), as_version=4)
    # make sure the kernel runs the same interpreter (and thus the same surrDAMH) as the tests
    nb.metadata["kernelspec"] = {"display_name": "python3", "language": "python", "name": "python3"}
    executor = preprocessors.ExecutePreprocessor(timeout=timeout, kernel_name="python3")
    # the kernel inherits PATH, so put this interpreter's directory first
    import os
    env_path = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    old_path = os.environ["PATH"]
    os.environ["PATH"] = env_path
    try:
        executor.preprocess(nb, {"metadata": {"path": str(workdir)}})  # raises CellExecutionError on a failing cell
    finally:
        os.environ["PATH"] = old_path
    return nb


def _check_output(output_dir: Path) -> None:
    assert (output_dir / "sampling_output" / "run_manifest.json").is_file()
    assert (output_dir / "post_processing_output" / "report_extended.html").is_file()


def _check_plots_shown(nb, expected: int) -> None:
    outputs = [output for cell in nb.cells if cell.cell_type == "code" for output in cell.get("outputs", [])]
    images = [output for output in outputs if "image/png" in output.get("data", {})]
    stderr = "".join(output.get("text", "") for output in outputs if output.get("name") == "stderr")
    assert "non-interactive" not in stderr, stderr
    assert len(images) == expected


def test_notebook_without_mpi_runs(tmp_path):
    nb = _execute("notebook_without_mpi.ipynb", tmp_path)
    _check_output(tmp_path / "out_notebook_without_mpi")
    _check_plots_shown(nb, expected=4)  # 4 library plots


def test_notebook_with_mpi_runs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("mpi4py")
    nb = _execute("notebook_with_mpi.ipynb", tmp_path)
    assert (tmp_path / "notebook_mpi_run.py").is_file()
    _check_output(tmp_path / "out_notebook_with_mpi")
    _check_plots_shown(nb, expected=5)  # 5 library plots
