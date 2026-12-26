"""Summarize local hotel camera samples, retaining no source pixels."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def measure(path):
    with Image.open(path) as im:
        if im.size != (1920, 1200):
            raise ValueError(im.size)
        y = np.asarray(im.convert("L"), float)
    center = y[330:870, 530:1390]
    # Robust high-frequency residual in low-texture 16 x 16 patches.
    blocks = (
        center[:528, :848]
        .reshape(33, 16, 53, 16)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 16, 16)
    )
    patches = blocks[(blocks.std((1, 2)) < 6) & (blocks.mean((1, 2)) > 30)]
    if len(patches):
        residual = np.diff(patches, axis=2).std((1, 2)) / np.sqrt(2)
        return [np.median(center), np.percentile(center, 95), np.median(residual)]
    raise ValueError(f"No flat patches in {path}")


def profile(folder):
    stats = []
    for session in sorted(folder.glob("*/image/head_camera4")):
        files = sorted(session.glob("*.jpeg"))
        if not files:
            continue
        for i in np.linspace(0, len(files) - 1, 6, dtype=int):
            stats.append(measure(files[i]))
    if not stats:
        raise ValueError("No matching camera samples")
    print(
        json.dumps(
            dict(
                source=folder.name + "/head_camera4",
                frames=len(stats),
                fields=["central_median", "central_p95", "flat_residual"],
                quantiles=[0.1, 0.5, 0.9],
                values=np.quantile(stats, [0.1, 0.5, 0.9], axis=0).round(3).tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import sys

    profile(Path(sys.argv[1]))
