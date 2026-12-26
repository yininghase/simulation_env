"""Use cached Sim Studio candidate ranges; presets are solved from the platform arm directions."""

import numpy as np

from simulation.paths import room_configs, room_index

from .presets import demo_pose, solve_preset
from .renderer import A, Asset, B, place
from .sampling import clear

CONFIG = {**room_index()["studio"], "scenes": room_configs("studio")}


def studio_setup(name, idx, probe, rng):
    s = CONFIG["scenes"][name]
    e, t = s["ego"], s["target"]
    ref = t["reference"]
    preset = ref["preset"] if idx % 2 == 0 else t["presets"][0]
    actions = ["zero", preset]
    if ref["model"] != B:
        raise ValueError("Template requires a different target model")
    if idx % 2:
        other, details = demo_pose(name)
        preset = actions[1] = "demo-v5-arms"
    else:
        q, error = solve_preset(B, preset)
        other = Asset(B, q)
        details = dict(max_error_deg=error)
    robots = [Asset(A), other]
    for trial in range(24):
        fallback = trial >= 12 and s["fallback_xy_yaw"] is not None
        if fallback:
            x, y, yaw = s["fallback_xy_yaw"]
            ego = [x, y] + rng.uniform(-0.05, 0.05, 2)
        else:
            ego = [rng.uniform(*e[k]) for k in ("x_m", "y_m")]
            yaw = rng.uniform(*e["yaw_deg"])
        offset = t["jitter_xy_m"]
        anchor = t["anchors_xy_m"][trial % len(t["anchors_xy_m"])]
        target = anchor + rng.uniform(-np.array(offset), offset)
        if np.linalg.norm(target - ego) < 0.90:
            continue
        try:
            poses = [
                place(probe, robots[0], ego, yaw),
                place(probe, robots[1], target, rng.uniform(*t["yaw_deg"])),
            ]
        except ValueError:
            continue
        if clear(probe, robots, poses):
            info = dict(
                source=CONFIG["source"],
                session=s["session"],
                preset=preset,
                pose_details=details,
                fallback_ego=fallback,
                anchor=anchor,
            )
            return robots, poses, actions, info
    raise ValueError("No supported template layout")
