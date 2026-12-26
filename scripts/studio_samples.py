"""Render one platform preset and one track sample per scene."""

import json

from PIL import Image

from scripts.generate import ROOT, SCENES, camera_data, frame, scene_data

if __name__ == "__main__":
    folder = ROOT / "outputs/online/source"
    (folder / "metadata").mkdir(exist_ok=True, parents=True)
    for name in SCENES:
        for sub in ("images", "masks"):
            (folder / name / sub).mkdir(parents=True, exist_ok=True)
        records = []
        for idx in range(2):
            rgb, ids, meta = frame(
                name, idx, 51, *scene_data(name), *camera_data(), studio=True
            )
            key = meta["id"]
            Image.fromarray(rgb).save(
                folder / name / f"images/{key}.jpg", quality=95, subsampling=0
            )
            Image.fromarray(ids).save(folder / name / f"masks/{key}.png")
            records.append(meta)
            print(name, meta["studio_template"], flush=True)
        (folder / "metadata" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
