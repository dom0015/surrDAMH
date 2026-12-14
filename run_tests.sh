#!/usr/bin/env bash
# Test entry point (library_notes/09_improvement_plan.md WS1).
#
#   ./run_tests.sh             fast gate: unit tests only (~10 s)
#   ./run_tests.sh validation  statistical validation on the Gaussian toy (~2 min)
#   ./run_tests.sh mpi         mpiexec-driven integration/deadlock tests (~1.5 min, needs mpiexec)
#   ./run_tests.sh pinned      tests pinned to stored output hashes; valid only in the reference environment (tests/README.md)
#   ./run_tests.sh all         everything except pinned (~5 min)
#
# unit, validation, mpi and all exclude tests marked `pinned`.
#
# PYTHON overrides the interpreter (default: /dolfinx-env/bin/python3 if present, else python3).
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x /dolfinx-env/bin/python3 ]]; then PYTHON=/dolfinx-env/bin/python3; else PYTHON=python3; fi
fi

case "${1:-unit}" in
    unit)        exec "$PYTHON" -m pytest tests -q -m "unit and not pinned" ;;
    validation)  exec "$PYTHON" -m pytest tests -q -m "validation and not pinned" ;;
    mpi)         exec "$PYTHON" -m pytest tests/mpi -q -m "mpi and not pinned" -rxX ;;
    pinned)      exec "$PYTHON" -m pytest tests -q -m pinned -rxX ;;
    all)         "$PYTHON" -m pytest tests -q -m "not mpi and not pinned" && exec "$PYTHON" -m pytest tests/mpi -q -m "mpi and not pinned" -rxX ;;
    *)           echo "usage: $0 [unit|validation|mpi|pinned|all]" >&2; exit 2 ;;
esac
