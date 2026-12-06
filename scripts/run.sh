#!/usr/bin/env bash
# Run a Python entry point with the RaiSim runtime environment: scripts/run.sh scripts/train.py ...
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export LD_LIBRARY_PATH="$ROOT/raisim2Lib/raisim/lib:${LD_LIBRARY_PATH:-}"
export OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
PY="${PYTHON:-$ROOT/env/bin/python}"   # override with PYTHON=/path/to/python
exec "$PY" "$@"
