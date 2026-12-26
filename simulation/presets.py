"""Sim Studio arm directions in base coordinates (+X forward, +Y left, +Z up)."""

import json
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from simulation.models import arm_keys
from simulation.paths import DEMO

from .assets import Y_UP_TO_Z, Asset, rotation


@lru_cache(maxsize=4)
def neutral_joints(model):
    asset = Asset(model)
    joints = {}

    def visit(i, parent):
        n = asset.data["nodes"][i]
        t = parent @ np.array(n.get("matrix", np.eye(4))).reshape(4, 4).T
        j = n.get("extras", {}).get("simJoint")
        if j:
            joints[j["name"]] = (t[:3, 3], t[:3, :3] @ j["axis"], j["lo"], j["hi"])
        for child in n.get("children", []):
            visit(child, t)

    for i in asset.data["scenes"][0]["nodes"]:
        visit(i, Y_UP_TO_Z)
    return joints


@lru_cache(maxsize=32)
def solve_preset(model, preset):
    if preset == "rest":
        return {}, 0.0
    joints = neutral_joints(model)
    result = {}
    errors = []
    for side, sign in [("L", 1), ("R", -1)]:
        target = np.array(
            {
                "arms_down": [0, 0, -1],
                "arms_forward": [1, 0, 0],
                "t_pose": [0, sign, 0],
                "a_pose": [0, sign, -1],
                "y_pose": [0, sign, 1],
            }[preset],
            float,
        )
        target /= np.linalg.norm(target)
        keys = arm_keys(model, side)
        _, axis1, lo1, hi1 = joints[keys[0]]
        shoulder, axis2, lo2, hi2 = joints[keys[1]]
        wrist = joints[keys[5]][0]
        vec = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)

        def residual(q):
            actual = rotation(axis1, q[0]) @ rotation(axis2, q[1]) @ vec
            return np.r_[actual - target, 0.003 * q]

        bounds = ([lo1, lo2], [hi1, hi2])
        sols = [
            least_squares(residual, np.clip(q, *bounds), bounds=bounds)
            for q in [[0, 0], [1.5, 1.5], [-1.5, 1.5], [1.5, -1.5], [-1.5, -1.5]]
        ]
        sol = min(sols, key=lambda r: r.cost)
        q = np.r_[sol.x, np.zeros(5)]
        error = np.linalg.norm(sol.fun[:3])
        # For lateral reaches the wrist offset can exceed the shoulder's range.
        if error > 0.015:

            def reach(angles):
                point = wrist.copy()
                for key, angle in reversed(list(zip(keys[:4], angles))):
                    pivot, axis, _, _ = joints[key]
                    point = pivot + rotation(axis, angle) @ (point - pivot)
                v = point - shoulder
                return np.r_[v / np.linalg.norm(v) - target, 0.003 * angles]

            limits = np.array([joints[k][2:] for k in keys[:4]]).T
            starts = [
                q[:4],
                *[np.clip([*q[:2], twist, -0.8], *limits) for twist in [-2, 2]],
            ]
            refined = min(
                (least_squares(reach, start, bounds=limits) for start in starts),
                key=lambda r: r.cost,
            )
            q[:4] = refined.x
            error = np.linalg.norm(refined.fun[:3])
        errors.append(float(np.degrees(2 * np.arcsin(min(error / 2, 1)))))
        result.update(dict(zip(keys, q)))
    return result, max(errors)


def demo_pose(name):
    clip = json.loads(DEMO.read_text())
    idx = {
        "floor25_160430": 0,
        "floor25_160834": 29,
        "room_714": 59,
        "shanghai_2105": 89,
    }[name]
    frame = clip["frames"][idx]
    model = clip["target"]
    if len(frame) != 27 or model != "MZ2501_V2.0":
        raise ValueError("Unexpected demo format")
    q = {
        f"{side}arm{i + 1}_Joint": frame[start + i]
        for side, start in [("L", 3), ("R", 15)]
        for i in range(7)
    }
    return Asset(model, q), dict(
        frame=idx, fps=clip["fps"], source=clip["action"], asset=clip["asset"]
    )
