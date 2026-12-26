"""Compare two controlled 25% scale renders of the same camera."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from simulation.paths import room_configs

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    folder = ROOT / "outputs/light_test"
    scenes = room_configs()
    sheet = Image.new("RGB", (960, len(scenes) * 330), (21, 28, 36))
    draw = ImageDraw.Draw(sheet)
    records = []
    for i, scene in enumerate(scenes):
        for j, mode in enumerate(["world", "areas"]):
            p = folder / mode / scene / "000000"
            meta = json.loads((p / "light.json").read_text())
            im = Image.open(p / "rgb.png")
            y = np.asarray(im.convert("L"))
            median, p95 = np.percentile(y, [50, 95])
            x, top = j * 480, i * 330
            draw.text(
                (x + 10, top + 7),
                f"{scene}  |  {mode} only   |   median {median:.0f}, P95 {p95:.0f}",
                fill="white",
            )
            sheet.paste(im, (x, top + 28))
            lights = []
            if mode == "areas":
                cx, cy = meta["center_xy"]
                for dx, dy, z, power, size, color in meta["profile"]["lights"]:
                    lights.append(
                        dict(
                            xyz_m=[cx + dx, cy + dy, z],
                            power_w=power,
                            size_m=size,
                            color=color,
                        )
                    )
            records.append(
                dict(
                    scene=scene,
                    mode=mode,
                    world_rgb=meta["world_rgb"],
                    area_lights=lights,
                    median=median,
                    p95=p95,
                )
            )
    sheet.save(folder / "comparison.jpg", quality=94)
    (folder / "measurements.json").write_text(json.dumps(records, indent=2))
