#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
exec python run_job.py "$@"
