"""Verify bounded pilots and write per-scene previews and acceptance metrics."""

import argparse
import json
from collections import Counter

import numpy as np
from PIL import Image

from scripts import batch32 as b
from scripts.intrinsics import REF, TOPIC, verify_schema
from scripts.replica import write
from scripts.verify import check_scene
from simulation.paths import ROOMS, INTERNAL, PILOT

PILOTS = ("replica_office_1", "replica_hotel_0", "replica_room_1")


def baseline(name, row, valid, dirs):
    """Sample the diffuse scan with Open3D, without any artificial illumination."""
    _, _, probe = b.scene_data(name)
    pose = np.asarray(row["T_W_C"])
    indices = np.full(valid.shape, -1, dtype=int)
    indices[valid] = np.arange(len(dirs))
    idx = indices[1::3, 1::3]
    directions = dirs[idx[idx >= 0]] @ pose[:3, :3].T
    hit = probe.trace(np.broadcast_to(pose[:3, 3], directions.shape), directions)
    out = np.zeros((*idx.shape, 3), "u1")
    pixels = np.zeros((len(directions), 3), "u1")
    for j, (_, triangles, _, tex, uv) in enumerate(probe.materials):
        take = hit["geomID"] == j
        if not take.any():
            continue
        corners = uv[triangles[hit["primID"][take]]]
        u, v = hit["u"][take, None], hit["v"][take, None]
        coords = (1 - u - v) * corners[:, 0] + u * corners[:, 1] + v * corners[:, 2]
        x, y = (coords * tex.shape[1::-1]).astype(int).T
        pixels[take] = tex[y, x]
    out[idx >= 0] = pixels
    image = Image.new("RGB", (out.shape[1] * 2, out.shape[0]))
    image.paste(Image.fromarray(out))
    with Image.open(b.DEST / name / "images" / (row["id"] + ".jpg")) as im:
        image.paste(im.resize(out.shape[1::-1]), (out.shape[1], 0))
    return image


def check(name, preview, compare):
    count = 6 if name in PILOTS else 3
    valid, dirs = b.camera_data()
    sheet = check_scene(b.DEST, name, count, valid)
    rows = list(
        map(
            json.loads, (b.DEST / "metadata" / f"{name}.jsonl").read_text().splitlines()
        )
    )
    cal = json.loads((b.DEST / name / "calibration/intrinsic.json").read_text())
    ref = json.loads(REF.read_text())
    ref["channels"] = {TOPIC: ref["channels"][TOPIC]}
    verify_schema(cal, ref)
    if cal != b.intrinsic(name, b.CAM):
        raise ValueError("intrinsics")
    floor = json.loads((ROOMS / name / "floor.json").read_text())
    instances = []
    ious = []
    trials = Counter()
    gaps = []
    _, _, probe = (
        b.scene_data(name) if compare else b.scene_data(name, geometry_only=True)
    )
    for row in rows:
        if row["mesh_audit"] or row["camera"] != b.CAM:
            raise ValueError("invalid audit")
        camera = np.array(row["T_W_C"], "f")
        directions = dirs[::79] @ camera[:3, :3].T
        hits = probe.trace(np.broadcast_to(camera[:3, 3], directions.shape), directions)
        gaps.append(float(np.mean(hits["geomID"] < 0)))
        if gaps[-1] > b.SCENES[name]["max_missing_fraction"]:
            raise ValueError((name, row["id"], gaps[-1]))
        instances.extend(row["robots"])
        attempts = (row["seed"] - 20261226) * 30 + row["attempt"] + 1
        trials[len(row["robots"]) - 1] += attempts
        with Image.open(b.DEST / name / "masks" / (row["id"] + ".png")) as im:
            mask = np.array(im)
        other = np.load(b.WORK / name / (row["id"] + ".npy"))
        for robot in row["robots"]:
            if not set(robot["floor_check"]["geometry"]) <= set(floor["geometry"]):
                raise ValueError("floor")
            a, c = mask == robot["label"], other == robot["label"]
            ious.append(float((a & c).sum() / (a | c).sum()))
    if min(ious) < 0.99:
        raise ValueError(ious)
    sheet.save(preview / f"{name}.jpg", quality=94)
    if compare:
        baseline(name, rows[0], valid, dirs).save(
            preview / f"{name}_scan.jpg", quality=94
        )
    usage = b.WORK / name / "usage.txt"
    samples = (
        [line.split() for line in usage.read_text().splitlines()]
        if usage.exists()
        else []
    )
    return dict(
        frames=count,
        missing_fraction=gaps,
        instances=len(instances),
        min_iou=min(ious),
        min_pixels=min(r["visible_pixels"] for r in instances),
        max_gap_m=max(r["floor_check"]["max_gap_m"] for r in instances),
        other_counts=dict(Counter(len(r["robots"]) - 1 for r in rows)),
        layout_attempts=dict(trials),
        render_seconds=[round(r["render_s"], 2) for r in rows],
        worker_hwm_kib=max((int(s[1]) for s in samples if len(s) >= 2), default=None),
        gpu_sample_mib=max((int(s[2]) for s in samples if len(s) == 3), default=None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if ROOMS == INTERNAL:
        raise ValueError("select Replica using SIM_ROOMS")
    preview = PILOT / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    for name in args.names or b.SCENES:
        result = check(name, preview, args.compare)
        write(preview / f"{name}.json", result)
