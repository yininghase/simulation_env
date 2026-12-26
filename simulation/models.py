"""Joint naming and camera conventions for the ten base Atlas exports."""

from functools import lru_cache
import json
from .paths import model_path

FIXED = "MZ2501_V0.5"
BIPED = "MZ2602_V1.0"
MODELS = tuple("MZ2501_V" + v for v in ("0.5", "1.0", "1.1", "1.2", "1.3", "2.0")) + (
    BIPED,
    "MZ2603_V1.0",
    "MZ2603_V1.0.1",
    "MZ2603_V1.0.2",
)
EGO = MODELS[1:]
BIPED_HEAD = ("head0_center_yaw_joint", "head1_center_pitch_joint")


@lru_cache(maxsize=10)
def limits(model):
    with model_path(model).open("rb") as f:
        size = int.from_bytes(f.read(20)[12:16], "little")
        nodes = json.loads(f.read(size))["nodes"]
    return {
        j["name"]: (j["lo"], j["hi"])
        for n in nodes
        if (j := n.get("extras", {}).get("simJoint"))
    }


def bound(model, key, v):
    lo, hi = limits(model)[key]
    return min(hi, max(lo, float(v)))


def arm_keys(model, side):
    if model == BIPED:
        token = "left" if side == "L" else "right"
        return [
            f"{joint}_{token}_{axis}_joint"
            for joint, axis in zip(
                (
                    "shoulder0",
                    "shoulder1",
                    "shoulder2",
                    "elbow0",
                    "wrist0",
                    "wrist1",
                    "wrist2",
                ),
                ("pitch", "roll", "yaw", "pitch", "yaw", "roll", "pitch"),
            )
        ]
    return [f"{side}arm{i}_Joint" for i in range(1, 8)]


LIFT_MODELS = frozenset(m for m in MODELS if m.startswith("MZ2501_"))
LIFT_JOINT = "Waist1_Joint"


def sample_lift(model, rng):
    if model not in LIFT_MODELS:
        return 0.0
    edges = (0.0, 0.05, 0.15, 0.25, 0.30)
    i = rng.choice(4, p=[0.25, 0.30, 0.30, 0.15])
    return float(rng.uniform(edges[i], edges[i + 1]))
