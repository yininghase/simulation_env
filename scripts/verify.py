"""Audit paired frames and build an RGB / overlay / label contact sheet."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from simulation.paths import CALIBRATION, room_configs

ROOT = Path(__file__).resolve().parents[1]
PALETTE = np.array(
    [[10, 15, 25], [20, 220, 190], [255, 152, 38], [85, 141, 255], [245, 81, 153]],
    np.uint8,
)


def check_scene(root, name, count, valid):
    base = root / name
    rows = list(
        map(json.loads, (root / "metadata" / f"{name}.jsonl").read_text().splitlines())
    )
    expected = [f"{i:06}" for i in range(count)]
    if [r["id"] for r in rows] != expected:
        raise ValueError(f"{name} incomplete metadata")
    for folder, ext in [("images", ".jpg"), ("masks", ".png")]:
        if sorted(p.name for p in (base / folder).iterdir()) != [
            k + ext for k in expected
        ]:
            raise ValueError(f"{name}/{folder} mismatched file list")
    dist = Counter()
    sheet = Image.new("RGB", (960, 226 * min(count, 24)), (10, 15, 25))
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        key = row["id"]
        if "action" in row["robots"][0]:
            actions = [robot["action"] for robot in row["robots"]]
            if len(set(actions)) != len(actions):
                raise ValueError(f"{name}/{key} duplicate actions")
        if "light_seed" in row:
            for r in row["robots"]:
                check = r["floor_check"]
                if (
                    check["support"] != "floor"
                    or check["max_gap_m"] > 0.002
                    or not check["geometry"]
                ):
                    raise ValueError(f"{name}/{key} ground contact")
        base_pose = np.asarray(row["robots"][0]["T_W_base"])
        if not np.allclose(base_pose @ row["T_base_C"], row["T_W_C"], atol=1e-7):
            raise ValueError(f"{name}/{key} camera pose mismatch")
        with (
            Image.open(base / "images" / f"{key}.jpg") as im,
            Image.open(base / "masks" / f"{key}.png") as m,
        ):
            if (
                (im.format, im.mode, m.format, m.mode) != ("JPEG", "RGB", "PNG", "L")
                or im.size != m.size
                or im.size != valid.shape[::-1]
            ):
                raise ValueError(f"{name}/{key} format")
            ids = np.asarray(m)
            rgb = im.resize((320, 200))
            small = np.asarray(m.resize(rgb.size, Image.Resampling.NEAREST))
        n = len(row["robots"]) - 1
        counts = np.bincount(ids.ravel())
        if (
            row["scene"] != name
            or n != (1 if "studio_template" in row else 1 + i % 3)
            or len(counts) != n + 2
            or counts.min() < 4000
            or ids[~valid].any()
            or any(
                r["label"] != j or r["visible_pixels"] != counts[j]
                for j, r in enumerate(row["robots"], 1)
            )
        ):
            raise ValueError(f"{name}/{key} labels")
        dist[n] += 1
        if i >= 24:
            continue
        y = 226 * i
        draw.text(
            (6, y + 5),
            f"{name}   /   {key}     ego + {n}     |     RGB                                      overlay                                    instance IDs",
        )
        seg = Image.fromarray(PALETTE[small])
        overlay = Image.composite(
            Image.blend(rgb, seg, 0.55),
            rgb,
            Image.fromarray((small > 0).astype("uint8") * 255),
        )
        for j, im in enumerate([rgb, overlay, seg]):
            sheet.paste(im, (320 * j, y + 24))
    print(name, dict(dist))
    return sheet


if __name__ == "__main__":
    from simulation.renderer import rays

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/poses/robot")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--preview", type=Path, default=ROOT / "outputs/poses/preview")
    args = parser.parse_args()
    args.preview.mkdir(parents=True, exist_ok=True)
    valid, _ = rays(json.loads((CALIBRATION / "camera.json").read_text()))
    scenes = room_configs()
    views = Image.new("RGB", (960, len(scenes) * 226), (10, 15, 25))
    draw = ImageDraw.Draw(views)
    summary = Image.new("RGB", (960, 226 * len(scenes)))
    for i, name in enumerate(scenes):
        sheet = check_scene(args.output, name, args.count, valid)
        rows = list(
            map(
                json.loads,
                (args.output / "metadata" / f"{name}.jsonl").read_text().splitlines(),
            )
        )
        if all("head_view" in r for r in rows):
            angles = np.array(
                [[r["head_view"][k] for k in ("yaw_deg", "pitch_deg")] for r in rows]
            )
            print(
                name,
                "yaw/pitch min, max",
                angles.min(0).round(1),
                angles.max(0).round(1),
            )
            if len(rows) >= 12 and (np.ptp(angles, axis=0) < [35, 20]).any():
                raise ValueError(f"{name} insufficient head motion")
            # Compare left, center and right views using a single Ego model per row.
            model = rows[i % min(2, len(rows))]["robots"][0]["model"]
            subset = np.array(
                [
                    k
                    for k, row in enumerate(rows[:24])
                    if row["robots"][0]["model"] == model
                ]
            )
            if len(subset):
                order = subset[np.argsort(angles[subset, 0])]
                for col, k in enumerate(
                    [order[-1], order[np.argmin(abs(angles[order, 0]))], order[0]]
                ):
                    x, y = col * 320, i * 226
                    views.paste(
                        sheet.crop((0, k * 226 + 24, 320, k * 226 + 224)), (x, y + 24)
                    )
                    draw.text(
                        (x + 4, y + 5),
                        f"{name} / {k:02}   yaw {angles[k, 0]:+.0f}   pitch {angles[k, 1]:+.0f}",
                    )
        sheet.save(args.preview / f"{name}.jpg", quality=94)
        y = min(args.count - 1, 2) * 226
        summary.paste(sheet.crop((0, y, 960, y + 226)), (0, i * 226))
    summary.save(args.preview / "summary.jpg", quality=94)
    if views.getextrema()[0][1] > 10:
        views.save(args.preview / "head_views.jpg", quality=94)
