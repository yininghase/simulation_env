import numpy as np
from scipy.spatial import cKDTree

from .renderer import place


def sample_layout(probe, points, robots, rng, idx, attempt, head_yaw):
    # Select a group spanning a visible sector, then turn the base so that
    # the optical axis faces the group even when Ego looks over a shoulder.
    points = np.asarray(points)
    n = len(robots)
    for trial in range(20):
        anchor = (idx + attempt // 2 + trial // 6) % len(points)
        xy = points + rng.uniform(-0.085, 0.085, points.shape)
        ego = xy[anchor]
        delta = xy - ego
        distances = np.linalg.norm(delta, axis=1)
        pool = np.flatnonzero((distances > 0.84) & (distances < 3.15))
        if len(pool) < n - 1:
            continue
        choices = rng.choice(pool, (180, n - 1))
        angles = np.arctan2(delta[:, 1], delta[:, 0])[choices]
        center = np.angle(np.exp(1j * angles).sum(1))
        relative = np.angle(np.exp(1j * (angles - center[:, None])))
        score = rng.uniform(0, 1, len(center))
        valid = np.max(abs(relative), axis=1) < 1.28
        for i in range(n - 1):
            for j in range(i):
                valid &= (
                    np.linalg.norm(xy[choices[:, i]] - xy[choices[:, j]], axis=1) > 0.80
                )
                score += np.minimum(abs(relative[:, i] - relative[:, j]), 0.72)
        if not valid.any():
            continue
        best = np.argmax(np.where(valid, score, -1))
        yaw = np.degrees(center[best]) - head_yaw + rng.uniform(-12, 12)
        try:
            poses = [place(probe, robots[0], ego, yaw)]
            for asset, k in zip(robots[1:], choices[best]):
                heading = np.degrees(np.arctan2(-delta[k, 1], -delta[k, 0]))
                poses.append(
                    place(probe, asset, xy[k], heading + rng.uniform(-105, 105))
                )
        except ValueError:
            continue
        if np.ptp([p[2, 3] + a.low for p, a in zip(poses, robots)]) > 0.09:
            continue
        if clear(probe, robots, poses):
            return poses
    raise ValueError("No clear layout")


def clear(probe, robots, poses):
    # Sample mesh surfaces above the wheels, excluding floor contact.
    trees = []
    for asset, pose in zip(robots, poses):
        vertices = np.vstack([v[::60] for _, v, *_ in asset.parts])
        points = (
            vertices[vertices[:, 2] > asset.low + 0.09] @ pose[:3, :3].T + pose[:3, 3]
        )
        if any(
            tree.query(points, distance_upper_bound=0.05)[0].min() < 0.05
            for tree in trees
        ):
            return False
        # Reject obvious intersections before checking all sampled points.
        for batch in (points[::32], points):
            distance = probe.scene.compute_distance(batch.astype("f"), nthreads=3)
            if distance.numpy().min() < 0.018:
                return False
        trees.append(cKDTree(points))
    return True
