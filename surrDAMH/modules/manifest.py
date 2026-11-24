#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run manifest: a machine-readable record of everything that affects the posterior
for one sampling run (``library_notes/09_improvement_plan.md`` WS4, §0 principle 4).

This module is MPI-free on purpose (no ``mpi4py`` import): MPI layout numbers are passed
in as a plain dict (``mpi_layout``) by the caller (``Problem.run_sampling()`` on rank 0,
or ``runner_local.run_local()``), so the module can be unit-tested without MPI and reused
by both runners.

This records the *seed architecture the code uses today* (``surrDAMH.modules.seeds``:
``seed0 = 10*(no_stages*rank+i)`` plus the ``+1``/``+2``/``+3`` stream offsets). It does NOT
implement the seed architecture described in WS4 (``np.random.SeedSequence`` per (chain,
stage, stream)).
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np

from surrDAMH.modules.seeds import (ALGORITHM_SEED_OFFSET, EXACT_PROPOSAL_SEED_OFFSET,
                                    EXACT_STEP_SEED_OFFSET, INSTALLATION_SEED_OFFSET, PROPOSAL_SEED_OFFSET,
                                    SEED_FORMULA, conf_seed_offset, initial_sample_seed,
                                    seed_no_stages, stage_seed0)

from surrDAMH.modules.tools import ensure_dir

MANIFEST_VERSION = 1
FORMAT_VERSION = 2  # on-disk sampling_output layout (v2, WS9a: headers + rectangular raw_data)


class RunFormatError(RuntimeError):
    """
    Raised when a sampling-output directory cannot be read as format
    :data:`FORMAT_VERSION` -- no ``run_manifest.json``, a different ``format_version``,
    or a CSV whose header does not match the v2 column layout.

    There is deliberately no converter and no escape hatch (decision 6, 2026-09-17):
    pre-v2 directories are refused rather than guessed at.
    """


def samples_columns(no_parameters: int) -> list[str]:
    """Header of ``sampling_output/samples/<stage>/rank%04d.csv`` (format v2)."""
    return ["multiplicity"] + [f"par_{i}" for i in range(no_parameters)] + ["log_posterior"]


def raw_data_columns(no_parameters: int, no_observations: int) -> list[str]:
    """
    Header of ``sampling_output/raw_data/<stage>/rank%04d.csv`` (format v2).

    Rectangular and identical for every stage type: ``obs_*`` is the EXACT model block
    (all-NaN for ``prerejected`` rows, whose exact model was never called) and
    ``obs_approx_*`` the surrogate block (all-NaN where no surrogate value exists, e.g.
    in a plain MH stage).
    """
    return (["state_type"]
            + [f"par_{i}" for i in range(no_parameters)]
            + ["solver_tag"]
            + [f"obs_{i}" for i in range(no_observations)]
            + [f"obs_approx_{i}" for i in range(no_observations)]
            + ["log_likelihood", "log_prior"])

_PACKAGE_DISTRIBUTION_NAMES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "mpi4py": "mpi4py",
    "torch": "torch",
    "sklearn": "scikit-learn",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    """Best-effort JSON-safe conversion, used for configuration/stage fields.

    Scalars pass through; arrays become shape+dtype (plus values if small); anything
    else (distributions, proposals, solvers, ...) becomes its class name.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        info: dict[str, Any] = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if value.size <= 16:
            info["values"] = value.tolist()
        return info
    if isinstance(value, slice):
        return {"start": value.start, "stop": value.stop, "step": value.step}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # proposal specs (surrDAMH.proposals, 2026-09-21): type name plus every field
        return {"type": type(value).__name__,
                **{f.name: _json_safe(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    return type(value).__name__


def _summarize_public_attrs(obj: Any, include_values: bool = True) -> dict[str, Any]:
    """Public scalar/array attributes of ``obj`` (bound methods, lists of objects, etc. skipped)."""
    result: dict[str, Any] = {}
    for key, value in vars(obj).items():
        if key.startswith("_"):
            continue
        if isinstance(value, (bool, int, float, str)):
            result[key] = value
        elif isinstance(value, np.generic):
            result[key] = value.item()
        elif isinstance(value, np.ndarray):
            info: dict[str, Any] = {"shape": list(value.shape), "dtype": str(value.dtype)}
            if include_values and value.size <= 16:
                info["values"] = value.tolist()
            result[key] = info
    return result


def _summarize_distribution(dist: Any) -> dict[str, Any] | None:
    if dist is None:
        return None
    physical = getattr(dist, "physical", None)
    if physical is not None and type(dist).__name__ == "StandardizedNormal":
        # a Normal prior standardized by the framework (2026-09-22): record the user's Normal
        # and the fact that the chain ran in the standardized internal space
        return {"class": type(physical).__name__, "standardized": True,
                "attributes": _summarize_public_attrs(physical)}
    return {"class": type(dist).__name__, "attributes": _summarize_public_attrs(dist)}


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for key, distribution_name in _PACKAGE_DISTRIBUTION_NAMES.items():
        try:
            versions[key] = importlib.metadata.version(distribution_name)
        except Exception:
            versions[key] = None
    return versions


def _git_info(cwd: str) -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "dirty": None, "branch": None}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                                text=True, timeout=5)
        if commit.returncode == 0:
            info["commit"] = commit.stdout.strip()
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd,
                                capture_output=True, text=True, timeout=5)
        if branch.returncode == 0:
            info["branch"] = branch.stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True,
                                text=True, timeout=5)
        if status.returncode == 0:
            info["dirty"] = bool(status.stdout.strip())
    except Exception:
        pass
    return info


def _surrdamh_version() -> str | None:
    try:
        return importlib.metadata.version("surrDAMH")
    except Exception:
        return None


def _configuration_dict(conf: Any, use_surrogate_gradients_requested: bool | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for f in dataclasses.fields(conf):
        result[f.name] = _json_safe(getattr(conf, f.name))
    effective = getattr(conf, "use_surrogate_gradients")
    result["use_surrogate_gradients"] = effective
    if use_surrogate_gradients_requested is not None and use_surrogate_gradients_requested != effective:
        result["use_surrogate_gradients_requested"] = use_surrogate_gradients_requested
    # __post_init__-computed fields that also affect the posterior/reproducibility:
    result["continued_samples"] = _json_safe(getattr(conf, "continued_samples", None))
    return result


def _stage_dict(stage: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for f in dataclasses.fields(stage):
        result[f.name] = _json_safe(getattr(stage, f.name))
    return result


def _surrogate_dict(updater: Any, evaluator: Any) -> dict[str, Any] | None:
    if updater is None and evaluator is None:
        return None
    result: dict[str, Any] = {
        "updater_class": type(updater).__name__ if updater is not None else None,
        "evaluator_class": type(evaluator).__name__ if evaluator is not None else None,
        "updater_parameters": _summarize_public_attrs(updater, include_values=False) if updater is not None else {},
    }
    if updater is not None:
        # WS6: the two settings that change what the surrogate is actually fitted to
        result["weighting"] = getattr(updater, "weighting", None)
        result["supports_sample_weights"] = getattr(updater, "supports_sample_weights", None)
        result["output_normalization"] = getattr(updater, "output_normalization", None)
        # what the statistics in effect really are ("identity" when a requested
        # "likelihood" normalization could not be resolved), None for updaters that
        # do not normalize their targets:
        result["output_normalization_provenance"] = getattr(
            updater, "output_normalization_provenance", None)
    return result


def _solver_dict(solver_spec: Any, solver_instance: Any) -> dict[str, Any] | None:
    if solver_spec is not None:
        return {"kind": "solver_spec", **dataclasses.asdict(solver_spec)}
    if solver_instance is not None:
        return {"kind": "solver_instance", "class": type(solver_instance).__name__}
    return None


def _seeds_dict(conf: Any, stages: list) -> dict[str, Any]:
    initial_sample_type = conf.initial_sample_type
    per_rank = []
    no_stages = len(stages)
    # a continued run (SamplingRun.continue_sampling) numbers its stages after the earlier runs
    # of its lineage: global stage index offset + i, no_stages = the lineage's stage count
    offset = int(getattr(conf, "stage_index_offset", 0) or 0)
    no_stages_seed = seed_no_stages(getattr(conf, "no_stages_lineage", None), no_stages)
    generation_offset = conf_seed_offset(conf)
    for rank in range(conf.no_samplers):
        for i in range(no_stages):
            seed0 = stage_seed0(no_stages_seed, rank, offset + i) + generation_offset
            per_rank.append({
                "rank": rank,
                "stage_index": offset + i,  # global (lineage) index, = i for a plain run
                "seed0": seed0,
                "proposal_seed": seed0 + PROPOSAL_SEED_OFFSET,
                "algorithm_seed": seed0 + ALGORITHM_SEED_OFFSET,
                # S2 (2026-10-09): drawn from only by a DAMH stage with exact_step_probability > 0
                # or audit_prerejected > 0; listed for every stage so the formula is visible
                "exact_step_seed": seed0 + EXACT_STEP_SEED_OFFSET,
                "exact_proposal_seed": seed0 + EXACT_PROPOSAL_SEED_OFFSET,
                # 2026-10-23 (paper §6.5): drawn from only by a stage with a RandomisedInstallation
                "installation_seed": seed0 + INSTALLATION_SEED_OFFSET,
                # per-CHAIN, not per-stage (the initial sample is drawn once, before the
                # stage loop), hence the same value in every stage entry of a rank:
                "initial_sample_seed": initial_sample_seed(no_stages_seed, rank) + generation_offset,
            })
    # G4 (2026-09-17): "prior" and "user_specified" draw their initial sample from
    # np.random.default_rng(initial_sample_seed(no_stages, rank)), so every
    # initial_sample_type is now reproducible -- as long as a user-supplied
    # initial_samples_distribution.rvs() honours the 'generator' argument (the
    # Distribution subclasses shipped here do).
    reproducible = True
    seeds: dict[str, Any] = {
        "formula": SEED_FORMULA,
        "lhs_seed": generation_offset if initial_sample_type == "lhs" else None,
        # study 29 (2026-10-12): Configuration.seed_offset, included in every seed listed here
        "seed_offset": int(getattr(conf, "seed_offset", 0) or 0),
        "initial_sample_type": initial_sample_type,
        "initial_sample_reproducible": reproducible,
        "per_rank": per_rank,
    }
    return seeds


def _continued_from(conf: Any) -> dict[str, Any] | None:
    if conf.initial_sample_type != "continued":
        return None
    source_dir = conf.continued_from_dir
    source_manifest = None
    manifest_path = os.path.join(source_dir, "sampling_output", "run_manifest.json") if source_dir else None
    if manifest_path and os.path.isfile(manifest_path):
        try:
            with open(manifest_path) as f:
                source_manifest = json.load(f)
        except Exception:
            source_manifest = None
    return {"dir": source_dir, "source_manifest": source_manifest}


def lineage_entry(conf: Any, stages: list, *, continued_from: str | None = None,
                  previous_dirs: list[str] | None = None, generation: int = 0,
                  same_problem: bool = True, same_problem_lineage: bool = True,
                  chains: str | None = None, initial_sample_is_carried_over: bool = False) -> dict[str, Any]:
    """
    The manifest's ``"lineage"`` entry (2026-10-08): where this run sits in a chain of runs
    continued with ``SamplingRun.continue_sampling``. Written for continued runs only; a plain
    run's manifest has no ``"lineage"`` key and counts as generation 0 of its own lineage
    (``continued_from=None``, ``dirs=[<this run>]``, see ``core._lineage_of``).

    Keys: ``continued_from`` (absolute dir of the previous run or ``None``), ``generation``
    (0, 1, 2, ...), ``stage_index_offset``/``no_stages_lineage`` (as used for the stage names and
    seeds), ``same_problem`` (this run sampled the previous run's ``Problem``),
    ``same_problem_lineage`` (``same_problem`` held for every continuation of the lineage),
    ``chains`` (``"continue"``/``"prior"``/``"lhs"``, ``None`` for a plain run),
    ``initial_sample_is_carried_over`` (A30 flag of the first stage), ``dirs`` (absolute output
    dirs of the whole lineage, oldest first, this run last).
    """
    offset = int(getattr(conf, "stage_index_offset", 0) or 0)
    return {
        "continued_from": os.path.abspath(continued_from) if continued_from is not None else None,
        "generation": int(generation),
        "stage_index_offset": offset,
        "no_stages_lineage": seed_no_stages(getattr(conf, "no_stages_lineage", None), len(stages)),
        "same_problem": bool(same_problem),
        "same_problem_lineage": bool(same_problem_lineage),
        "chains": chains,
        "initial_sample_is_carried_over": bool(initial_sample_is_carried_over),
        "dirs": [os.path.abspath(d) for d in (previous_dirs or [])] + [os.path.abspath(conf.output_dir)],
    }


def _unverified_options(conf: Any, use_surrogate_gradients_requested: bool | None) -> list[str]:
    options = []
    if (use_surrogate_gradients_requested and not conf.use_surrogate_gradients):
        options.append("use_surrogate_gradients was disabled by Problem.run_sampling")
    return options


def build_run_manifest(conf, stages, prior, likelihood, *, runner: str,
                       solver_spec=None, solver_instance=None,
                       surrogate_updater=None, surrogate_evaluator=None,
                       mpi_layout: dict | None = None,
                       use_surrogate_gradients_requested: bool | None = None) -> dict:
    """Build the JSON-serialisable run manifest (does not write anything to disk)."""
    package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../surrDAMH

    torch_num_threads = None
    if "torch" in sys.modules:
        try:
            import torch
            torch_num_threads = torch.get_num_threads()
        except Exception:
            torch_num_threads = None

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "format_version": FORMAT_VERSION,
        "surrdamh_version": _surrdamh_version(),
        "runner": runner,
        "created_at": _now_iso(),
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "package_versions": _package_versions(),
        "git": _git_info(package_dir),
        "configuration": _configuration_dict(conf, use_surrogate_gradients_requested),
        "stages": [_stage_dict(stage) for stage in stages],
        "prior": _summarize_distribution(prior),
        "likelihood": _summarize_distribution(likelihood),
        "surrogate": _surrogate_dict(surrogate_updater, surrogate_evaluator),
        "solver": _solver_dict(solver_spec, solver_instance),
        "seeds": _seeds_dict(conf, stages),
        "mpi": dict(mpi_layout) if mpi_layout is not None else None,
        "environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "torch_num_threads": torch_num_threads,
        },
        "unverified_options": _unverified_options(conf, use_surrogate_gradients_requested),
        "continued_from": _continued_from(conf),
    }
    return manifest


def _reference_cov_specs(spec: Any):
    """Yield ``(spec, path)`` for every ``PCN`` spec with a ``reference_cov`` in ``spec``: the proposal
    itself (``path == []``) or a ``Mixture`` component ``k`` (``path == [k]``)."""
    if getattr(spec, "reference_cov", None) is not None:
        yield spec, []
    for k, component in enumerate(getattr(spec, "proposals", None) or []):
        if type(spec).__name__ == "Mixture" and getattr(component, "reference_cov", None) is not None:
            yield component, [k]


def write_reference_covs(output_dir: str, stages: list, manifest: dict) -> list[str]:
    """
    Generalized pCN (2026-11-24): save every ``reference_cov`` matrix of the stages' proposals
    (a ``PCN`` or a ``Mixture`` component) once as ``<output_dir>/sampling_output/reference_cov_<hex>.npy``
    (``<hex>`` = the 13-hex-digit fingerprint, so equal matrices of several stages share a file) and
    add ``"file"`` (relative to ``sampling_output``) and ``"fingerprint"`` (hex) to the matrix's
    entry in ``manifest["stages"]``. Call on the process that writes the manifest, before
    :func:`write_run_manifest`. A run without such a matrix writes nothing and changes nothing.
    Returns the written paths.
    """
    from surrDAMH.modules.proposals import fingerprint_hex, reference_cov_fingerprint
    written: list[str] = []
    for stage, stage_entry in zip(stages, manifest.get("stages") or []):
        spec = getattr(stage, "proposal", None)
        proposal_entry = stage_entry.get("proposal")
        if spec is None or not isinstance(proposal_entry, dict):
            continue
        for found, path in _reference_cov_specs(spec):
            entry = proposal_entry if not path else proposal_entry["proposals"][path[0]]
            matrix = np.ascontiguousarray(np.asarray(found.reference_cov, dtype=np.float64))
            digest = fingerprint_hex(reference_cov_fingerprint(matrix))
            relative = f"reference_cov_{digest}.npy"
            target = os.path.join(output_dir, "sampling_output", relative)
            if target not in written:
                ensure_dir(os.path.join(output_dir, "sampling_output"))
                np.save(target, matrix)
                written.append(target)
            entry["reference_cov"]["file"] = relative
            entry["reference_cov"]["fingerprint"] = digest
    return written


def _manifest_path(output_dir: str) -> str:
    return os.path.join(output_dir, "sampling_output", "run_manifest.json")


def write_run_manifest(output_dir: str, manifest: dict) -> str:
    """Write ``manifest`` to ``<output_dir>/sampling_output/run_manifest.json``; return its path."""
    ensure_dir(os.path.join(output_dir, "sampling_output"))
    path = _manifest_path(output_dir)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, default=str)
    return path


def finalize_run_manifest(output_dir: str, extra: dict | None = None) -> None:
    """Re-read the manifest, add ``finished_at`` and whatever ``extra`` holds, write it back."""
    path = _manifest_path(output_dir)
    with open(path) as f:
        manifest = json.load(f)
    manifest["finished_at"] = _now_iso()
    if extra:
        manifest.update(extra)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, default=str)


__all__ = ["build_run_manifest", "write_run_manifest", "write_reference_covs", "finalize_run_manifest", "lineage_entry",
          "MANIFEST_VERSION", "FORMAT_VERSION", "RunFormatError",
          "samples_columns", "raw_data_columns"]
