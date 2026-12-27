#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export SIM_ROOMS=/mnt/data/yuheng/sample_dataset/simulation_assets/environments/replica_glb
export SIM_REPLICA_BATCH=1 ROBOT_GPU_WORKERS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONPATH=.
mkdir -p tmp/replica32
exec /root/miniconda3/envs/yolo/bin/python -u -m scripts.batch32 >>tmp/replica32/job.log 2>&1
