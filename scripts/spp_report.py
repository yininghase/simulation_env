"""Compare paired OptiX renders without modifying the published data."""

import json
import re
import numpy as np
from PIL import Image, ImageDraw
from scripts.spp_inputs import WORK, SCENES
from scripts.compare_renderers import compare
from simulation.models import MODELS


def report():
    audit = json.loads((WORK / "mesh_audit.json").read_text())
    assert len(audit) == 9 and not any(audit.values())
    for n in ["32", "64"]:
        compare(WORK / "source", WORK / n, 1)
    metrics = {}
    models = set()
    for stage in ("raw", "robot"):
        sheet = Image.new("RGB", (1600, 4 * 534), "#111c2a")
        detail = Image.new("RGB", (1600, 4 * 374), "#111c2a")
        for i, name in enumerate(SCENES):
            images = []
            masks = []
            times = []
            profiles = []
            ious = []
            for j, n in enumerate(["32", "64"]):
                root = WORK / n
                raw = root / "raw" / name / "000000"
                row = json.loads(
                    (root / "robot/metadata" / (name + ".jsonl")).read_text()
                )
                models.update(r["model"] for r in row["robots"])
                ious.extend(row["alignment"]["instance_iou"])
                light = row["cycles_lighting"]
                assert light["samples"] == int(n) and light["device"] == "GPU"
                profiles.append(light["profile"])
                log = (root / "raw" / (name + ".log")).read_text()
                minutes, sec = re.findall(r"^Time: (\d+):([\d.]+)", log, re.M)[-1]
                times.append(int(minutes) * 60 + float(sec))
                im = Image.open(
                    raw / "rgb.png"
                    if stage == "raw"
                    else root / "robot" / name / "images/000000.jpg"
                ).convert("RGB")
                assert im.size == (1920, 1200)
                images.append(im)
                masks.append(
                    np.asarray(Image.open(root / "robot" / name / "masks/000000.png"))
                )
                x, y = j * 800, i * 534
                ImageDraw.Draw(sheet).text(
                    (x + 10, y + 9),
                    f"{name}    /    {n} spp    /    {times[-1]:.2f} s    /    {stage}",
                    fill="white",
                )
                sheet.paste(
                    im.resize((800, 500), Image.Resampling.LANCZOS), (x, y + 30)
                )
            assert profiles[0] == profiles[1]
            mask = masks[1]
            yy, xx = np.where(mask == 2)
            x = int(np.clip(np.median(xx) - 200, 0, 1520))
            y = int(np.clip(np.percentile(yy, 25) - 170, 0, 860))
            ey, ex = np.where(mask == 1)
            a = int(np.clip(np.median(ex) - 200, 0, 1520))
            b = int(np.clip(np.percentile(ey, 10) - 170, 0, 860))
            for j, im in enumerate(images):
                top = i * 374
                ImageDraw.Draw(detail).text(
                    (j * 800 + 10, top + 9),
                    f"{name}   /   {32 * (j + 1)} spp   /   1:1    Other + Ego   /   {stage}",
                    fill="white",
                )
                for k, (left, t) in enumerate([(x, y), (a, b)]):
                    detail.paste(
                        im.crop((left, t, left + 400, t + 340)),
                        (j * 800 + k * 400, top + 30),
                    )
            m = metrics.setdefault(
                name,
                dict(
                    seconds_32_64=times,
                    mask_differences=int(np.count_nonzero(masks[0] != mask)),
                    min_iou=min(ious),
                ),
            )
            diff = np.abs(np.asarray(images[0], dtype=float) - np.asarray(images[1]))
            m[stage + "_mae"] = round(float(diff.mean()), 3)
        sheet.save(WORK / (stage + "_overview.jpg"), quality=96)
        detail.save(WORK / (stage + "_crops.png"))
    assert models == set(MODELS)
    (WORK / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)
    html = (WORK.parents[1] / "scripts/spp_view.html").read_text()
    (WORK / "index.html").write_text(
        html.replace("SCENE_LIST", json.dumps(list(SCENES)))
    )


if __name__ == "__main__":
    report()
