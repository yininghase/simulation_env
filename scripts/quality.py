"""Compare saved JPEGs to head_camera4 statistics and report label agreement."""

import json

import numpy as np

from scripts.assemble import OUT, SCENES
from scripts.profile_camera import measure
from simulation.paths import CALIBRATION


def report():
    ref = json.loads((CALIBRATION / "isp_reference.json").read_text())
    folder = OUT / "optimized"
    result = {"reference": ref}
    ious = []
    for stage in ["cycles", "robot"]:
        values = []
        for name in SCENES:
            meta = folder / "robot/metadata" / (name + ".jsonl")
            for row in map(json.loads, meta.read_text().splitlines()):
                image = (
                    OUT
                    / row["source_group"]
                    / stage
                    / name
                    / "images"
                    / (row["source_id"] + ".jpg")
                )
                if stage == "robot":
                    image = folder / "robot" / name / "images" / (row["id"] + ".jpg")
                    ious.extend(row["alignment"]["instance_iou"])
                values.append(measure(image))
        result[stage] = dict(
            frames=len(values),
            values=np.quantile(values, ref["quantiles"], axis=0).round(3).tolist(),
        )
    result.update(instances=len(ious), min_iou=min(ious), mean_iou=float(np.mean(ious)))
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    report()
