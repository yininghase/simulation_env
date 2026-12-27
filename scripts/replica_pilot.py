"""Bounded Replica previews, independent of the production batch."""

import argparse
import json
import time
import tempfile
from pathlib import Path
import numpy as np
from scripts import batch32 as b
from simulation.paths import ROOMS, INTERNAL, REPLICA_BATCH


def pilot(name, mode, count):
    if (
        REPLICA_BATCH
        or ROOMS == INTERNAL
        or not name.startswith("replica_")
        or name not in b.SCENES
    ):
        raise ValueError(name)
    folder = b.WORK / name
    folder.mkdir(exist_ok=True, parents=True)
    engine = b.Worker("fast0" if mode == "render" else "audit", folder)
    try:
        for idx in range(count):
            src = folder / f"{idx:06}.json"
            ref = src.with_suffix(".npy")
            start = time.monotonic()
            if mode == "prepare":
                if src.exists():
                    continue
                row, mask = b.prepare(engine, name, idx, 0)
                row["prepare_s"] = time.monotonic() - start
                np.save(ref, mask)
                b.local(src, json.dumps(row).encode())
                b.event("prepared", name, idx, row["prepare_s"])
            else:
                if (b.WORK / "records" / name / src.name).exists():
                    continue
                row = json.loads(src.read_text())
                for p in [
                    b.DEST / "metadata",
                    *(b.DEST / name / x for x in ("images", "masks", "calibration")),
                ]:
                    p.mkdir(exist_ok=True, parents=True)
                b.put(
                    b.DEST / name / "calibration/intrinsic.json",
                    json.dumps(b.intrinsic(name, b.CAM), indent=2).encode(),
                )
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    engine.call(row, tmp)
                    row["render_s"] = time.monotonic() - start
                    iou = b.export(row, np.load(ref), Path(tmp))
                b.manifest(name)
                b.event("verified", name, idx, iou, row["render_s"])
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "render"])
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--count", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    for scene in args.scenes:
        pilot(scene, args.mode, args.count)
