import argparse
import fcntl
import json
import multiprocessing as mp
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from simulation.actions import ACTIONS, arm_pose
from simulation.models import FIXED, BIPED, BIPED_HEAD, EGO, MODELS, bound, sample_lift
from simulation.paths import CALIBRATION, ROOMS, room_configs
from simulation.renderer import A, Asset, B, C, World, rays, transform
from simulation.sampling import sample_layout

ROOT = Path(__file__).resolve().parents[1]
SCENES = room_configs()
CAM = json.loads((CALIBRATION / "camera.json").read_text())


def head_pose(model, idx, rng):
    # GLB head axes are +Z for yaw and -Y for pitch. Positive pitch looks up.
    yaw_center = (-25, 25, 0, -18, 18, 0)[(idx + idx // 6) % 6]
    pitch_center = (13, -24, 3, -12)[(idx // 3 + 2 * (idx % 3)) % 4]
    if model == FIXED:
        return {}, dict(yaw_deg=0, pitch_deg=0)
    if model.startswith("MZ26"):
        yaw_center *= 1.85
    else:
        yaw_center *= 1.15
    yaw = float(rng.uniform(yaw_center - 7, yaw_center + 7))
    pitch = float(rng.uniform(pitch_center - 4, pitch_center + 3))
    keys = (
        ("Head2_Joint", "Head1_Joint")
        if not model.startswith("MZ26")
        else ("Head1_Joint", "Head2_Joint")
    )
    if model == BIPED:
        keys = BIPED_HEAD
    sign = -1 if model == "MZ2501_V1.0" else 1
    q = {k: bound(model, k, v) for k, v in zip(keys, np.deg2rad([yaw, sign * pitch]))}
    return q, dict(
        yaw_deg=float(np.rad2deg(q[keys[0]])),
        pitch_deg=float(sign * np.rad2deg(q[keys[1]])),
    )


def frame(
    name,
    idx,
    seed,
    room,
    scene_pose,
    probe,
    valid,
    dirs,
    studio=False,
    *,
    lineup=None,
    all_models=False,
    ids_only=False,
    platform=False,
):
    rng = np.random.default_rng([seed, list(SCENES).index(name), idx])
    spec = SCENES[name]
    retry_stride = spec.get("coverage_retry_stride", 0) if idx % 3 else 0
    variant = 0 if studio else idx % 2
    count = 1 if studio else idx % 3 + 1
    if all_models:
        offset = list(SCENES).index(name)
        chooser = np.random.default_rng([seed, offset, idx, 912])
        lineup = [
            EGO[(idx + offset) % len(EGO)],
            *chooser.choice(MODELS, count, replace=False),
        ]
    if lineup is not None:
        if (
            studio
            or lineup[0] not in EGO
            or not 2 <= len(lineup) <= 4
            or not set(lineup) <= set(MODELS)
        ):
            raise ValueError(lineup)
        count = len(lineup) - 1
    for attempt in range(30):
        if studio:
            from simulation.studio import studio_setup

            try:
                robots, poses, actions, template = studio_setup(name, idx, probe, rng)
            except ValueError:
                continue
            view = dict(yaw_deg=0, pitch_deg=0)
        else:
            models = (
                lineup
                if lineup is not None
                else [[A, C][variant], *rng.choice([A, B, C], count)]
            )
            head, view = head_pose(
                models[0],
                idx + (3 if retry_stride and attempt % 2 else 0),
                np.random.default_rng(
                    [seed, list(SCENES).index(name), idx, attempt, 17]
                ),
            )
            ego_action = list(ACTIONS)[
                (idx + 3 * list(SCENES).index(name) + attempt // 4) % len(ACTIONS)
            ]
            actions = [
                ego_action,
                *rng.choice(
                    [a for a in ACTIONS if a != ego_action], count, replace=False
                ),
            ]
            robots = []
            for i, m in enumerate(models):
                neck = head if i == 0 else head_pose(m, int(rng.integers(12)), rng)[0]
                if platform and i == 1:
                    from simulation.presets import solve_preset

                    actions[i] = str(
                        rng.choice(
                            ["arms_forward", "arms_down", "a_pose", "t_pose", "y_pose"]
                        )
                    )
                    q, _ = solve_preset(m, actions[i])
                else:
                    q = arm_pose(m, actions[i], rng)
                lift_rng = np.random.default_rng(
                    [seed, list(SCENES).index(name), idx, i, 731]
                )
                lift = sample_lift(m, lift_rng) if all_models else 0.0
                robots.append(Asset(m, q | neck, lift_m=lift))
            try:
                points = spec["floor_xy_m"]
                anchor_idx = idx + retry_stride * attempt
                if count == 3 and spec.get("four_robot_groups"):
                    groups = spec["four_robot_groups"]
                    group = groups[(idx // 3 + attempt + (seed % 10) * 7) % len(groups)]
                    points = np.asarray(points)[group]
                    anchor_idx = -(attempt // 2)
                poses = sample_layout(
                    probe,
                    points,
                    robots,
                    rng,
                    anchor_idx,
                    attempt,
                    view["yaw_deg"],
                )
            except ValueError:
                print(name, idx, "retry placement", attempt, flush=True)
                continue
        mount = np.array(spec["ego"]["T_base_C"])
        ego = robots[0].name
        if ego.startswith("MZ26"):
            mount[:3, 3] = [0.102, 0, 0.735 if ego == C else 0.705]

        mount = robots[0].head_delta @ mount
        camera = poses[0] @ mount
        origin = camera[:3, 3].astype("f")
        if "max_missing_fraction" in spec:
            # Reject poses looking out through missing scan geometry. Trace the
            # empty room so other robots cannot hide a hole during validation.
            sample = dirs[::79] @ camera[:3, :3].astype("f").T
            hits = probe.trace(np.broadcast_to(origin, sample.shape), sample)
            if np.mean(hits["geomID"] < 0) > spec["max_missing_fraction"]:
                print(name, idx, "retry scan coverage", attempt, flush=True)
                continue
        world = World()
        world.add(room, scene_pose, 0)
        for label, (robot, pose) in enumerate(zip(robots, poses), 1):
            world.add(robot, pose, label)
        directions = dirs @ camera[:3, :3].astype("f").T
        subset = directions[::59]
        ids = world.trace(np.broadcast_to(origin, subset.shape), subset)["geomID"]
        lookup = np.array([m[0] for m in world.materials] + [0])
        if np.bincount(lookup[ids], minlength=count + 2)[1:].min() < 90:
            print(name, idx, "retry visibility", attempt, flush=True)
            continue
        gain = rng.uniform(*spec["lighting"]["ev_delta"])
        tint = np.array([[1.12, 0.92, 0.72], [0.95, 1, 1.08]][rng.integers(2)])
        light = np.array([*poses[0][:2, 3], 2.12]) + [rng.uniform(-0.45, 0.45), 0.65, 0]
        rgb = np.zeros((*valid.shape, 3), np.uint8)
        mask = np.zeros(valid.shape, np.uint8)
        pixels = np.flatnonzero(valid)
        for start in range(0, len(pixels), 200000):
            sl = slice(start, start + 200000)
            if ids_only:
                chunk = directions[sl]
                hit = world.trace(np.broadcast_to(origin, chunk.shape), chunk)
                labels = lookup[hit["geomID"]]
            else:
                colors, labels = world.shade(origin, directions[sl], light, tint, gain)
                rgb.reshape(-1, 3)[pixels[sl]] = colors
            mask.flat[pixels[sl]] = labels
        counts = np.bincount(mask.ravel(), minlength=count + 2)
        if (
            counts[1:].min() < 4000
            or (rgb[360:920, 520:1400].mean(axis=2) > 250).mean() > 0.05
        ):
            continue
        instances = [
            dict(
                label=i,
                model=a.name,
                floor_check=a.support,
                action=actions[i - 1],
                joints_rad=a.joints,
                waist_lift_m=a.lift_m,
                T_W_base=p.tolist(),
                visible_pixels=int(counts[i]),
            )
            for i, (a, p) in enumerate(zip(robots, poses), 1)
        ]
        meta = dict(
            scene=name,
            id=f"{idx:06}",
            seed=seed,
            attempt=attempt,
            head_view=view,
            camera_mount="candidate" if ego == A else "virtual",
            camera=CAM,
            T_W_C=camera.tolist(),
            T_W_scene=scene_pose.tolist(),
            T_base_C=mount.tolist(),
            robots=instances,
            light_xyz_m=light.tolist(),
            light_rgb=tint.tolist(),
            ev_delta=gain,
        )
        if studio:
            meta["studio_template"] = template
        return rgb, mask, meta
    raise RuntimeError(f"{name}/{idx} exceeded retry limit")


@lru_cache(maxsize=1)
def scene_data(name, *, geometry_only=False):
    spec = SCENES[name]
    scene_pose = transform(spec["scene_xyz_m"], spec["scene_yaw_deg"])
    room = Asset(name, decode=(lambda data: None) if geometry_only else None)
    probe = World()
    probe.add(room, scene_pose, 0)
    probe.floor = json.loads((ROOMS / name / "floor.json").read_text())
    probe.geometry = [part[0] for part in room.parts]
    probe.floor_ids = [
        i for i, g in enumerate(probe.geometry) if g in probe.floor["geometry"]
    ]
    if not probe.floor_ids:
        raise ValueError(f"No approved floor in {name}")
    return room, scene_pose, probe


@lru_cache(maxsize=1)
def camera_data():
    return rays(CAM)


def render_task(task):
    name, idx, seed, jpg, png, all_models = task
    rgb, mask, meta = frame(
        name, idx, seed, *scene_data(name), *camera_data(), all_models=all_models
    )
    meta["all_models"] = all_models
    Image.fromarray(rgb).save(jpg, quality=95, subsampling=0)
    Image.fromarray(mask).save(png)
    return meta


def generate(name, args, run):
    # Lock the scene directory so two writers cannot replace the same manifest.
    base = args.output / name
    base.mkdir(parents=True, exist_ok=True)
    fd = os.open(base, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate_scene(name, args, run)
    finally:
        os.close(fd)


def generate_scene(name, args, run):
    base = args.output / name
    for folder in [base / "images", base / "masks", args.output / "metadata"]:
        folder.mkdir(parents=True, exist_ok=True)
    log = args.output / "metadata" / f"{name}.jsonl"
    records = (
        {r["id"]: r for r in map(json.loads, log.read_text().splitlines())}
        if log.exists()
        else {}
    )
    tasks = []
    for idx in range(args.count):
        key = f"{idx:06}"
        jpg, png = base / "images" / f"{key}.jpg", base / "masks" / f"{key}.png"
        if key in records and jpg.exists() and png.exists():
            if (
                records[key]["seed"] != args.seed
                or records[key].get("all_models", False) != args.all_models
                or "action" not in records[key]["robots"][0]
            ):
                raise ValueError(
                    "Use a separate output for another seed or fixed-head data"
                )
            continue
        tasks.append((name, idx, args.seed, jpg, png, args.all_models))
    for meta in run(render_task, tasks):
        key = meta["id"]
        records[key] = meta
        tmp = log.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(records[k]) + "\n" for k in sorted(records)))
        tmp.replace(log)
        print(name, key, [r["visible_pixels"] for r in meta["robots"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/poses/robot")
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Rotate 9 Ego models and sample all 10 as Other",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.count, args.workers) < 1:
        parser.error("count and workers must be positive")
    scenes = [args.scene] if args.scene else SCENES
    if args.workers == 1:
        for name in scenes:
            generate(name, args, map)
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for name in scenes:
                generate(name, args, pool.imap_unordered)
