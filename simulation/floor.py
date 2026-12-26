"""Only a first hit on the mapped floor is valid robot support."""

import numpy as np


def ground_hits(world, xy):
    cfg = world.floor
    a, b, c = cfg["world_z_ax_by_c"]
    expected = xy[:, 0] * a + xy[:, 1] * b + c
    origins = np.column_stack([xy, expected + 1.8])
    hit = world.trace(origins, np.tile([0, 0, -1], (len(xy), 1)))
    heights = origins[:, 2] - hit["tfar"]
    if (
        not np.isfinite(heights).all()
        or not np.isin(hit["geomID"], world.floor_ids).all()
    ):
        raise ValueError("Non-floor surface above support point")
    if np.any(abs(heights - expected) > cfg["tolerance_m"]):
        raise ValueError("Support height differs from mapped floor")
    return (
        heights,
        expected,
        np.array([-a, -b, 1.0]) / np.sqrt(1 + a * a + b * b),
        hit["geomID"],
    )


def contacts(asset):
    if not hasattr(asset, "_footprint"):
        parts = []
        for _, v, *_ in asset.parts:
            # Include every wheel/foot, sampling the near-contact patch on a 1 cm grid.
            if v[:, 2].min() > asset.low + 0.002:
                continue
            patch = v[v[:, 2] <= asset.low + 0.002, :2]
            _, indices = np.unique(np.round(patch * 100), axis=0, return_index=True)
            parts.append(patch[indices])
        asset._footprint = np.vstack(parts)
    return asset._footprint


def floor_check(world, asset, pose):
    bottom = pose[:3, 3] + asset.low * pose[:3, 2]
    local = np.array([(x, y) for x in (-0.21, 0, 0.21) for y in (-0.21, 0, 0.21)])
    points = np.vstack([local, contacts(asset)]) @ pose[:3, :2].T + bottom
    heights, expected, normal, ids = ground_hits(world, points[:, :2])
    gap = float(np.max(abs(points[:, 2] - heights)))
    if gap > world.floor["tolerance_m"] or np.dot(normal, pose[:3, 2]) < 0.99999:
        raise ValueError("Robot is not flush with the floor")
    return dict(
        support="floor",
        geometry=sorted({world.geometry[i] for i in ids}),
        samples=len(ids),
        max_gap_m=gap,
        ground_z_m=float(bottom[2]),
    )
