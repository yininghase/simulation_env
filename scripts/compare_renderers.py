"""Validate independent visibility passes and publish matched image triplets."""

import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.verify import PALETTE, ROOT
from simulation.isp import process
from simulation.paths import CALIBRATION, room_configs
from simulation.renderer import rays


def compare(source, root, count):
    valid, _ = rays(json.loads((CALIBRATION / "camera.json").read_text()))
    reference = json.loads((CALIBRATION / "isp_reference.json").read_text())
    scenes = room_configs()
    summary = Image.new("RGB", (1440, len(scenes) * 254), (16, 24, 34))
    report = []
    for i, name in enumerate(scenes):
        sheet = Image.new("RGB", (1440, count * 254), (16, 24, 34))
        draw = ImageDraw.Draw(sheet)
        rows = list(
            map(
                json.loads,
                (source / "metadata" / f"{name}.jsonl").read_text().splitlines(),
            )
        )
        output = []
        for j in range(count):
            row = copy.deepcopy(rows[j])
            key = row["id"]
            raw = root / "raw" / name / key
            light = json.loads((raw / "light.json").read_text())
            light.setdefault("device", "CPU")
            rgb = np.array(Image.open(raw / "rgb.png").convert("RGB"))
            labels = np.load(raw / "ids.npy")
            old = np.asarray(Image.open(source / name / "masks" / f"{key}.png"))
            if (
                not (rgb.shape[:2] == labels.shape == old.shape == valid.shape)
                or labels.dtype != np.uint8
            ):
                raise ValueError("Frame shape/type mismatch")
            rgb[~valid] = 0
            labels[~valid] = 0
            expected = list(range(len(row["robots"]) + 1))
            if np.unique(labels).tolist() != expected:
                raise ValueError(f"{name}/{key} missing instance")
            ious = []
            for r in row["robots"]:
                a, b = labels == r["label"], old == r["label"]
                ious.append(float((a & b).sum() / (a | b).sum()))
                r["visible_pixels"] = int(a.sum())
            if min(ious) < 0.99:
                raise ValueError((name, key, ious))
            isp, params = process(rgb, valid, reference, 1000 * i + j + 42)
            stats = dict(
                scene=name,
                id=key,
                instance_iou=ious,
                different_pixels=int(np.count_nonzero(old != labels)),
            )
            report.append(stats)
            print(name, key, stats["different_pixels"], min(ious), flush=True)
            row.update(cycles_lighting=light, isp=params, alignment=stats)
            row["open3d_light"] = {
                k: row.pop(k) for k in ("ev_delta", "light_rgb", "light_xyz_m")
            }
            output.append(row)
            panels = []
            for variant, frame, quality in [
                ("open3d", None, 95),
                ("cycles", rgb, 97),
                ("robot", isp, params["jpeg_quality"]),
            ]:
                folder = root / variant / name
                for d in ["images", "masks"]:
                    (folder / d).mkdir(parents=True, exist_ok=True)
                jpg = folder / "images" / f"{key}.jpg"
                png = folder / "masks" / f"{key}.png"
                if frame is None:
                    shutil.copyfile(source / name / "images" / jpg.name, jpg)
                    shutil.copyfile(source / name / "masks" / png.name, png)
                else:
                    Image.fromarray(frame).save(
                        jpg,
                        quality=quality,
                        subsampling=0 if variant == "cycles" else 2,
                    )
                    Image.fromarray(labels).save(png)
                with Image.open(jpg) as image:
                    panels.append(image.resize((360, 225)))
            panels.append(
                Image.fromarray(PALETTE[labels]).resize(
                    (360, 225), Image.Resampling.NEAREST
                )
            )
            for col, (panel, title) in enumerate(
                zip(
                    panels,
                    [
                        "Open3D",
                        "Cycles  /  " + light["profile"]["name"],
                        "Cycles + ISP",
                        "Instance labels",
                    ],
                )
            ):
                x, y = col * 360, j * 254
                draw.text((x + 8, y + 6), f"{name}  {key}   |   {title}", fill="white")
                sheet.paste(panel, (x, y + 26))
        for variant in ["robot", "cycles", "open3d"]:
            md = root / variant / "metadata"
            md.mkdir(exist_ok=True)
            records = rows[:count] if variant == "open3d" else copy.deepcopy(output)
            if variant == "cycles":
                for record in records:
                    record.pop("isp")
            (md / f"{name}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records)
            )
        preview = root / "preview"
        preview.mkdir(exist_ok=True)
        sheet.save(preview / f"{name}.jpg", quality=95)
        y = (i % count) * 254
        summary.paste(sheet.crop((0, y, 1440, y + 254)), (0, 254 * i))
    summary.save(preview / "summary.jpg", quality=95)
    (root / "alignment.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/poses/robot")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/realism")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    compare(args.source, args.output, args.count)
