#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python_bin="${SIM_PYTHON:-/root/miniconda3/envs/yolo/bin/python}"
"$python_bin" -m scripts.studio_samples
bash scripts/fixed_batch.sh studio
"$python_bin" -m scripts.compare_renderers --source outputs/online/source --output outputs/online --count 2
