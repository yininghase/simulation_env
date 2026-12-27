"""Export the actual simulated head channel using the hotel_730 schema."""

import json
import math
from pathlib import Path
from simulation.paths import (
    CALIBRATION,
    room_index,
    ROOMS,
    INTERNAL,
    PILOT,
    REPLICA_BATCH,
)

DATA = Path("/mnt/data/yuheng/sample_dataset")
DEST = (
    DATA / "synthetic_data/robot"
    if ROOMS == INTERNAL or REPLICA_BATCH
    else PILOT / "robot"
)
REF = DATA / "gt_data/hotel_730/2082852839355863042/calibration/intrinsic.json"
TOPIC = "/head/camera4/encoded"


def intrinsic(name, cam):
    p = cam["intrinsic"]["parameters"]
    k = [[p["fx"], 0.0, p["cx"]], [0.0, p["fy"], p["cy"]], [0.0, 0.0, 1.0]]
    f = 540 / math.tan(math.radians(50))
    cal = dict(
        device_id="sim_head_camera4",
        mount=cam["sensor_id"],
        sensor="RGB",
        distortion_model="omni-radtan6",
        k=k,
        d=cam["distortion"]["coeffs"],
        r=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        p=[row + [0.0] for row in k],
        omni_xi=p["xi"],
    )
    undist = dict(
        model="omni_radtan6_square_equal_fov",
        fov=100.0,
        square=1080,
        new_k=[[f, 0.0, 539.5], [0.0, f, 539.5], [0.0, 0.0, 1.0]],
    )
    channel = dict(
        source_topic=TOPIC,
        undistorted_topic=TOPIC + "_undistorted",
        source_dir_name="images",
        dir_name="images_undistorted",
        calibration=cal,
        undistortion=undist,
    )
    return dict(
        source=dict(
            asset_id=name,
            mcap_id="",
            asset_type_name="synthetic",
            data_uri=(DEST / name).as_uri(),
        ),
        channels={TOPIC: channel},
    )


def verify_schema(d, ref):
    if isinstance(ref, dict):
        assert d.keys() == ref.keys()
        for k in ref:
            verify_schema(d[k], ref[k])
    elif isinstance(ref, list):
        assert len(d) == len(ref)
        for v, w in zip(d, ref):
            verify_schema(v, w)
    else:
        assert type(d) is type(ref)


def publish():
    cam = json.loads((CALIBRATION / "camera.json").read_text())
    ref = json.loads(REF.read_text())
    ref["channels"] = {TOPIC: ref["channels"][TOPIC]}
    for name in room_index()["names"]:
        for line in (DEST / "metadata" / (name + ".jsonl")).read_text().splitlines():
            if json.loads(line)["camera"] != cam:
                raise ValueError(name)
        d = intrinsic(name, cam)
        verify_schema(d, ref)
        path = DEST / name / "calibration/intrinsic.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(d, f, indent=2)
        if json.loads(path.read_text()) != d:
            raise FileExistsError(path)
        print(path)


if __name__ == "__main__":
    publish()
