"""Independent shoulder, elbow and wrist targets, in radians."""

from .models import FIXED, arm_keys, bound

# Shoulder elevation, abduction, elbow flexion. Left and right are independent.
REST = (0.02, 0.05, 0.15)
REACH = (1.15, 0.1, 0.32)
WAVE = (0.63, 0.34, 1.92)
SIDE = (0.35, 0.89, 0.47)
BEND = (0.12, 0.08, 1.45)
ACTIONS = {
    "left_reach": (REACH, REST),
    "right_reach": (REST, REACH),
    "both_bent": (BEND, BEND),
    "left_wave": (WAVE, REST),
    "right_wave": (REST, WAVE),
    "both_reach": (REACH, REACH),
    "left_side": (SIDE, BEND),
    "right_side": (BEND, SIDE),
    "relaxed": (REST, REST),
    "asymmetric": (WAVE, REACH),
}


def arm_pose(model, action, rng):
    result = {}
    for side, sign, (lift, spread, bend) in zip("LR", (1, -1), ACTIONS[action]):
        angles = [
            -sign * (lift + rng.uniform(-0.12, 0.12)),
            sign * (spread + rng.uniform(-0.05, 0.09)),
            rng.uniform(-0.22, 0.22),
            (1 if (model == FIXED or model.startswith("MZ26")) and side == "R" else -1)
            * (bend + rng.uniform(-0.11, 0.11)),
            rng.uniform(-0.55, 0.55),
            rng.uniform(-0.25, 0.25),
            rng.uniform(-0.4, 0.4),
        ]
        result.update(
            {key: bound(model, key, v) for key, v in zip(arm_keys(model, side), angles)}
        )
    return result
