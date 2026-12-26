#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=${BLENDER_PYTHON:-/root/miniconda3/envs/gripper_blender53/bin/python}
case "$1" in
 test) modes="fixed day sky indoor"; ids="000000"; scale=25; samples=8; source=outputs/poses/robot; work=outputs/fixed_test ;;
 matched) modes=fixed; ids="000000 000001 000002"; scale=100; samples=64; source=outputs/poses/robot; work=outputs/fixed ;;
 studio) modes=fixed; ids="000000 000001"; scale=100; samples=64; source=outputs/online/source; work=outputs/online ;;
 *) exit 2;;
esac
for mode in $modes; do
 for id in $ids; do
  for scene in floor25_160430 floor25_160834 room_714 shanghai_2105; do
   echo "$mode $scene $id"
   target="$work/$mode/raw"
   if [[ "$1" != test ]]; then target="$work/${RAW_DIR:-raw}"; fi
   mkdir -p "$target"
   "$py" -m scripts.cycles --source "$source" --device "${CYCLES_DEVICE:-OPTIX}" --lighting "$mode" --scene "$scene" --id "$id" --scale "$scale" --samples "${SAMPLES:-$samples}" --work "$target" >"$target/$scene-$id.log" 2>&1 || { tail -20 "$target/$scene-$id.log"; exit 1; }
  done
 done
done
