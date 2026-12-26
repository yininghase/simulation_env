"""Replay production poses without touching the dataset or progress."""

import io
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.batch32 import ISP, WORK, Worker
from scripts.generate import camera_data
from simulation.index_pass import read_ids
from simulation.isp import process

OUT = WORK / "speed"
NAME = "floor25_160430"


def replay(worker, i, folder):
    key = f"{i:06}"
    row = json.loads((WORK / "records" / NAME / (key + ".json")).read_text())
    start = time.monotonic()
    worker.call(row, folder)
    elapsed = time.monotonic() - start
    print(worker.mode, key, round(elapsed, 3), flush=True)
    return elapsed


def check(i, folder, valid):
    key = f"{i:06}"
    row = json.loads((WORK / "records" / NAME / (key + ".json")).read_text())
    ids = read_ids(folder / "pass.exr")
    ids[~valid] = 0
    root = WORK / "verified" / NAME
    old = np.asarray(Image.open(root / "masks" / (key + ".png")))
    rgb = np.array(Image.open(folder / "rgb.png").convert("RGB"))
    rgb[~valid] = 0
    img, params = process(rgb, valid, ISP, row["light_seed"])
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=params["jpeg_quality"])
    ref = np.asarray(Image.open(root / "images" / (key + ".jpg")), dtype=float)
    diff = abs(ref - np.asarray(Image.open(io.BytesIO(buf.getvalue()))))
    iou = min(
        float(
            np.count_nonzero((old == k) & (ids == k))
            / np.count_nonzero((old == k) | (ids == k))
        )
        for k in range(1, len(row["robots"]) + 1)
    )
    return dict(
        id=i,
        mask_pixels=int(np.sum(ids != old)),
        min_iou=iou,
        jpeg_mae=float(diff.mean()),
        jpeg_p99=float(np.percentile(diff, 99)),
    )


def bench():
    OUT.mkdir(exist_ok=True)
    workers = [Worker("fast" + str(k), OUT) for k in range(2)]
    times = {}
    checks = []
    inputs = [1, 2, 10, 11]
    valid = camera_data()[0]
    try:
        with (
            tempfile.TemporaryDirectory(dir="/dev/shm") as t,
            ThreadPoolExecutor(2) as pool,
        ):
            root = Path(t)
            # Two warmups per worker. Include duplicate models and both Ego and Other roles.
            for i in [1, 2]:
                runs = [pool.submit(replay, w, i, root / w.mode) for w in workers]
                for f in runs:
                    f.result()
            for n in (1, 2):
                start = time.monotonic()
                runs = []
                for j in range(0, len(inputs), n):
                    batch = [
                        pool.submit(
                            replay, workers[k], inputs[j + k], root / str(j + k)
                        )
                        for k in range(n)
                    ]
                    runs.extend(f.result() for f in batch)
                duration = time.monotonic() - start
                times[n] = dict(
                    total=duration, per_frame=duration / len(inputs), tasks=runs
                )
                print("timing", times[n], flush=True)
                for j, i in enumerate(inputs):
                    item = check(i, root / str(j), valid)
                    checks.append(item)
                    print("check", item, flush=True)
                (OUT / "results.json").write_text(
                    json.dumps(dict(timings=times, checks=checks), indent=2)
                )
    finally:
        for w in workers:
            w.close()


if __name__ == "__main__":
    bench()
