#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
blender_python="${BLENDER_PYTHON:-/root/miniconda3/envs/gripper_blender53/bin/python}"
python_bin="${SIM_PYTHON:-/root/miniconda3/envs/yolo/bin/python}"
for id in 000000 000001 000002; do
 for scene in room_714 floor25_160834 shanghai_2105 floor25_160430; do
    folder="outputs/realism/raw/$scene/$id"
    if [[ -s "$folder/ids.npy" && -s "$folder/rgb.png" ]]; then continue; fi
    echo "$(date -Is) $scene $id"
    "$blender_python" -m scripts.cycles --scene "$scene" --id "$id"
 done
done
"$python_bin" -m scripts.compare_renderers
