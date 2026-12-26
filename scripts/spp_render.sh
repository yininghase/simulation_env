#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=/tmp/sim_bpy45:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=/root/miniconda3/envs/nn-visual-geometry/bin/python3.11
work=tmp/spp_compare
for scene in floor25_160430 floor25_160834 room_714 shanghai_2105; do
 for n in 32 64; do
    folder="$work/$n/raw"
    mkdir -p "$folder"
    echo "$scene $n"
    "$py" -m scripts.cycles --source "$work/source" --scene "$scene" --id 000000 --lighting fixed --work "$folder" --device OPTIX --samples "$n" >"$folder/$scene.log" 2>&1 || { tail -c 600 "$folder/$scene.log"; exit 1; }
 done
done
