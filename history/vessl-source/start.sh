#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU required"; print(torch.__version__, torch.cuda.get_device_name())'
python -c 'import numpy, einops; assert numpy.__version__=="2.2.6" and einops.__version__=="0.8.1"' 2>/dev/null || python -m pip install --disable-pip-version-check --no-cache-dir 'numpy==2.2.6' 'einops==0.8.1'
exec python run_job.py "$@"
