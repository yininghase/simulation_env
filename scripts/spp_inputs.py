"""Matched inputs for the full-resolution sampling comparison."""

import json
from PIL import Image
from scripts.generate import frame, scene_data, camera_data, ROOT, SCENES
from simulation.models import MODELS

WORK = ROOT / "tmp/spp_compare"
GROUPS = [(1, 0), (6, 2, 4), (7, 3, 5, 8), (9, 6, 1)]


def make(i, group, idx, folder, seed=42):
    name = list(SCENES)[i]
    lineup = [MODELS[k] for k in group]
    rgb, ids, meta = frame(
        name, idx, seed, *scene_data(name), *camera_data(), lineup=lineup
    )
    meta.update(sample_index=idx, id="000000")
    for part in ["images", "masks"]:
        (folder / name / part).mkdir(parents=True, exist_ok=True)
    (folder / "metadata").mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(folder / name / "images/000000.jpg", quality=95)
    Image.fromarray(ids).save(folder / name / "masks/000000.png")
    (folder / "metadata" / (name + ".jsonl")).write_text(json.dumps(meta) + "\n")
    print(name, lineup, [r["visible_pixels"] for r in meta["robots"]], flush=True)


if __name__ == "__main__":
    for i, g in enumerate(GROUPS):
        make(i, g, [0, 1, 2, 3][i], WORK / "source")
    for j, k in enumerate([2, 3, 4, 5, 8]):
        make(j % 4, [k, 9 if j != 4 else 7], j, WORK / "ego_checks" / MODELS[k])
