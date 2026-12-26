#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export ROBOT_GPU_WORKERS="${ROBOT_GPU_WORKERS:-2}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONPATH=.
mkdir -p tmp/robot32
exec /root/miniconda3/envs/yolo/bin/python -u -m scripts.batch32 >>tmp/robot32/job.log 2>&1
