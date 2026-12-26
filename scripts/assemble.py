"""Create an aligned 5-frame-per-scene pilot, keeping the two sources separate on disk."""

import json
import shutil

import numpy as np
from PIL import Image, ImageDraw

from scripts.verify import ROOT
from simulation.paths import room_configs

OUT = ROOT / "outputs"
SCENES = list(room_configs())


def light_sheet():
    sheet = Image.new("RGB", (1440, 1000), "#121b26")
    draw = ImageDraw.Draw(sheet)
    measurements = {}
    for i, scene in enumerate(SCENES):
        measurements[scene] = {}
        for j, mode in enumerate(["sky", "day", "indoor", "fixed"]):
            folder = OUT / "fixed_test" / mode / "raw" / scene / "000000"
            img = Image.open(folder / "rgb.png")
            lum = np.asarray(img.convert("L"))
            median, p95 = np.percentile(lum, [50, 95])
            measurements[scene][mode] = [median, p95]
            x, y = j * 360, i * 250
            draw.text(
                (x + 7, y + 5),
                f"{scene}   {mode}  |  median {median:.0f}   P95 {p95:.0f}",
            )
            sheet.paste(img.resize((360, 225)), (x, y + 24))
    sheet.save(OUT / "fixed_test/lighting.jpg", quality=96)
    (OUT / "fixed_test/luma.json").write_text(json.dumps(measurements, indent=2))


def assemble():
    target = OUT / "optimized/robot"
    (target / "metadata").mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1440, 1000), "#121b26")
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(SCENES):
        combined = []
        fixture = None
        for group, count, audit in [("fixed", 3, "realism"), ("online", 2, "online")]:
            folder = OUT / group / "robot"
            issues = json.loads((OUT / audit / "mesh_audit.json").read_text())
            rows = list(
                map(
                    json.loads,
                    (folder / "metadata" / f"{name}.jsonl").read_text().splitlines(),
                )
            )
            if len(rows) != count:
                raise ValueError(name)
            for row in rows:
                key = row["id"]
                if issues[name + "/" + key]:
                    raise ValueError(f"Mesh overlap {name} {key}")
                profile = row["cycles_lighting"]["profile"]
                if fixture is not None and profile != fixture:
                    raise ValueError(f"Lights moved: {name}")
                fixture = profile
                row.update(source_group=group, source_id=key, id=f"{len(combined):06}")
                combined.append(row)
                for sub, ext in [("images", ".jpg"), ("masks", ".png")]:
                    d = target / name / sub
                    d.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(
                        folder / name / sub / (key + ext), d / (row["id"] + ext)
                    )
        (target / "metadata" / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined)
        )
        key = f"{i % 3:06}.jpg"
        for j, (title, path) in enumerate(
            [
                ("Previous", OUT / "realism/cycles" / name / "images" / key),
                ("Fixed lights", OUT / "fixed/cycles" / name / "images" / key),
                ("ISP", target / name / "images" / key),
                ("Studio V2.0", target / name / "images/000004.jpg"),
            ]
        ):
            x, y = j * 360, i * 250
            draw.text((x + 8, y + 6), f"{name}   |   {title}")
            sheet.paste(Image.open(path).resize((360, 225)), (x, y + 24))
    sheet.save(target.parent / "comparison.jpg", quality=95)


if __name__ == "__main__":
    light_sheet()
    assemble()
