#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=/tmp/sim_bpy45:.
export BLENDER_PYTHON=/root/miniconda3/envs/nn-visual-geometry/bin/python3.11
if [[ "$1" == probe ]];then
  "$BLENDER_PYTHON" -m scripts.cycles --device OPTIX --lighting fixed --scene room_714 --scale 25 --samples 6 --work outputs/probe45 >outputs/probe45.log 2>&1 || { tail -25 outputs/probe45.log; exit 1; }
  tail -8 outputs/probe45.log
else
  bash scripts/fixed_batch.sh "$1"
fi
