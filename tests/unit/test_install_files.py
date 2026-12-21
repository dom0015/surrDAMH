"""Installation files agree with each other: setup.py, requirements.txt, requirements-minimal.txt, .devcontainer/."""

import ast
import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _install_requires() -> list[str]:
    tree = ast.parse((ROOT / "setup.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "install_requires":
            return [ast.literal_eval(element) for element in node.value.elts]
    raise AssertionError("install_requires not found in setup.py")


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~ \[]", requirement, maxsplit=1)[0].lower()


def _jsonc(path: Path) -> dict:
    return json.loads(re.sub(r"^\s*//.*$", "", path.read_text(), flags=re.M))


def test_minimal_requirements_are_setup_requirements_without_torch_and_mpi4py():
    lines = [line.strip() for line in (ROOT / "requirements-minimal.txt").read_text().splitlines()]
    minimal = sorted(line for line in lines if line and not line.startswith("#"))
    expected = sorted(r for r in _install_requires() if _name(r) not in ("torch", "mpi4py"))
    assert minimal == expected


def test_requirements_txt_names_the_setup_requirements():
    lines = [line.strip() for line in (ROOT / "requirements.txt").read_text().splitlines()]
    listed = sorted(_name(line) for line in lines if line and not line.startswith("#"))
    assert listed == sorted(_name(r) for r in _install_requires())


def test_pyproject_declares_the_setuptools_build_backend():
    """Without it, ``pip install -e .`` takes the deprecated ``setup.py develop`` path (pip < 25.3)."""
    import tomllib
    build_system = tomllib.loads((ROOT / "pyproject.toml").read_text())["build-system"]
    assert build_system["build-backend"] == "setuptools.build_meta"
    assert any(requirement.startswith("setuptools") for requirement in build_system["requires"])


def test_default_devcontainer_uses_gpu_when_available():
    config = _jsonc(ROOT / ".devcontainer" / "devcontainer.json")
    assert config["hostRequirements"]["gpu"] == "optional"
    assert "args" not in config["build"]  # Dockerfile default: TORCH=gpu
    assert config["postCreateCommand"] == "pip install -e ."


def test_cpu_devcontainer_builds_the_cpu_only_image():
    config = _jsonc(ROOT / ".devcontainer" / "cpu" / "devcontainer.json")
    assert config["build"]["args"] == {"TORCH": "cpu"}
    assert (ROOT / ".devcontainer" / "cpu" / config["build"]["dockerfile"]).resolve() == \
        (ROOT / ".devcontainer" / "Dockerfile").resolve()
    assert "hostRequirements" not in config
    assert config["postCreateCommand"] == "pip install -e ."


def test_dockerfile_installs_the_setup_requirements():
    dockerfile = (ROOT / ".devcontainer" / "Dockerfile").read_text()
    assert "ARG TORCH=gpu" in dockerfile
    assert "download.pytorch.org/whl/cpu" in dockerfile
    installed = set(re.findall(r"[A-Za-z0-9_.\-]+", dockerfile.split("pip install emcee", 1)[1])) | {"emcee"}
    for requirement in _install_requires():
        name = _name(requirement)
        if name in ("torch", "numpy", "scipy", "matplotlib", "mpi4py"):  # torch above; the rest in the dolfinx image
            continue
        assert name in installed, f"{name} (setup.py) is not installed by the Dockerfile"
