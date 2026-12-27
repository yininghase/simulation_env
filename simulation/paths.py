"""Shared paths for the simulation library, independent of the working directory."""

import json
import os
import re
from pathlib import Path

ASSETS = (
    Path(
        os.environ.get(
            "SIM_ASSETS", "/mnt/data/yuheng/sample_dataset/simulation_assets"
        )
    )
    .expanduser()
    .resolve()
)
INTERNAL = ASSETS / "environments" / "internal_env"
ROOMS = Path(os.environ.get("SIM_ROOMS", INTERNAL)).expanduser().resolve()
REPLICA_BATCH = os.environ.get("SIM_REPLICA_BATCH") == "1"
if REPLICA_BATCH and ROOMS != ASSETS / "environments/replica_glb":
    raise ValueError("Replica production requires the published replica_glb library")
PILOT = Path(__file__).resolve().parents[1] / "tmp/replica_pilot"
ROBOTS = ASSETS / "robots"
CALIBRATION = ROBOTS / "MZ2501_V1.2" / "ego_calibration"
DEMO = ROBOTS / "MZ2501_V2.0" / "demo-v5-arms.json"


def model_path(name):
    if name.startswith("MZ"):
        return robot_path(name)
    return ROOMS / name / (name + ".glb")


def room_index():
    return json.loads((ROOMS / "index.json").read_text())


def room_configs(key="scene"):
    """Keep the original scene order for reproducible random seeds."""
    return {
        name: json.loads((ROOMS / name / (key + ".json")).read_text())
        for name in room_index()["names"]
    }


def robot_path(model, configuration=None):
    """Atlas base model or a configuration-specific export."""
    for key in (model, configuration):
        if key is not None and not re.fullmatch(r"MZ[0-9A-Za-z_.@-]+", key):
            raise ValueError(key)
    base = ROBOTS / model
    if configuration is None:
        return base / (model + ".glb")
    return base / "configurations" / configuration / (configuration + ".glb")
