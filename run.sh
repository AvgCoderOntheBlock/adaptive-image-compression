#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; else py=python3; fi
exec "$py" src/server.py "$@"
