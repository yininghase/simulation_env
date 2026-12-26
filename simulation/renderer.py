"""Open3D CPU rendering with calibrated rays."""

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from .assets import A as A
from .assets import Asset as Asset
from .assets import B as B
from .assets import C as C


def transform(xyz, yaw):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def rays(camera):
    # Invert the six-coefficient radial/tangential model on its monotonic branch.
    w, h = camera["resolution"]
    p = camera["intrinsic"]["parameters"]
    a, b, c, d, u, v = camera["distortion"]["coeffs"]
    yy, xx = np.mgrid[:h, :w]
    x0 = (xx - p["cx"]) / p["fx"]
    y0 = (yy - p["cy"]) / p["fy"]
    x, y = x0.copy(), y0.copy()
    valid = np.ones(x.shape, bool)
    for _ in range(15):
        r = x * x + y * y
        g = 1 + r * (a + r * (b + r * (c + r * d)))
        dg = 2 * (a + r * (2 * b + r * (3 * c + 4 * d * r)))
        dx = x * g + 2 * u * x * y + v * (r + 2 * x * x) - x0
        dy = y * g + 2 * v * x * y + u * (r + 2 * y * y) - y0
        j11 = g + dg * x * x + 2 * u * y + 6 * v * x
        j22 = g + dg * y * y + 2 * v * x + 6 * u * y
        j12 = dg * x * y + 2 * u * x + 2 * v * y
        det = j11 * j22 - j12 * j12
        valid &= (j11 > 0) & (det > 1e-12)
        active = valid & (dx * dx + dy * dy >= 1e-18)
        if not active.any():
            break
        x[active] -= (j22 * dx - j12 * dy)[active] / det[active]
        y[active] -= (j11 * dy - j12 * dx)[active] / det[active]
        x[~valid] = y[~valid] = 0
    xi = p["xi"]
    disc = 1 + (1 - xi * xi) * r
    valid &= (disc > 0) & ~active
    scale = (xi + np.sqrt(np.maximum(disc, 0))) / (1 + r)
    directions = np.stack((x * scale, y * scale, scale - xi), axis=-1)
    return valid, directions[valid].astype("f")


class World:
    def __init__(self):
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=3)
        self.materials = []

    def add(self, asset, pose, label):
        for name, verts, faces, color, tex, uv in asset.parts:
            # Only the observing robot's head shell is excluded. Keep the neck.
            if (
                label == 1
                and name.startswith("part_link_5_")
                and asset.head_shell(name)
            ):
                continue
            points = (verts @ pose[:3, :3].T + pose[:3, 3]).astype("f")
            self.scene.add_triangles(points, faces.astype(np.uint32))
            self.materials.append((label, faces, color, tex, uv))

    def trace(self, origins, directions):
        rays = np.column_stack((origins, directions)).astype("f", copy=False)
        hit = self.scene.cast_rays(rays, nthreads=3)
        uv = hit["primitive_uvs"].numpy()
        return dict(
            geomID=hit["geometry_ids"].numpy().view("i"),
            primID=hit["primitive_ids"].numpy(),
            u=uv[:, 0],
            v=uv[:, 1],
            Ng=hit["primitive_normals"].numpy(),
            tfar=hit["t_hit"].numpy(),
        )

    def shade(self, origin, dirs, light, tint, ev):
        hit = self.trace(np.broadcast_to(origin, dirs.shape), dirs)
        ids = hit["geomID"]
        labels = np.zeros(len(ids), np.uint8)
        rgb = np.zeros_like(dirs)
        order = np.argsort(ids, kind="stable")
        keys, starts = np.unique(ids[order], return_index=True)
        for key, group in zip(keys, np.split(order, starts[1:])):
            if key < 0:
                continue
            label, faces, color, tex, uv = self.materials[key]
            labels[group] = label
            rgb[group] = color
            if tex is not None:
                tri = uv[faces[hit["primID"][group]]]
                u, v = hit["u"][group, None], hit["v"][group, None]
                coord = tri[:, 0] * (1 - u - v) + tri[:, 1] * u + tri[:, 2] * v
                h, w = tex.shape[:2]
                x, y = ((coord % 1) * [w, h]).astype(int).T
                rgb[group] *= (tex[y % h, x % w] / 255) ** 2.2
        keep = ids >= 0
        n = unit(hit["Ng"][keep])
        n[(n * dirs[keep]).sum(1) > 0] *= -1
        pts = origin + dirs[keep] * hit["tfar"][keep, None] + 0.001 * n
        delta = light - pts
        distance = np.linalg.norm(delta, axis=1)
        to_light = unit(delta)
        visible = self.trace(pts, to_light)["tfar"] >= distance
        lambert = np.maximum(0, (n * to_light).sum(1))
        direct = visible * lambert * 4 / (1 + distance**2)
        ambient = 0.44 + 0.14 * n[:, 2:3]
        value = rgb[keep] * (ambient + direct[:, None] * tint) * 2**ev
        rgb[keep] = (value / (1 + 0.28 * value)) ** (1 / 2.2)
        return (255 * np.clip(rgb, 0, 1)).astype("uint8"), labels


def place(world, asset, xy, yaw):
    from .floor import floor_check

    a, b, c = world.floor["world_z_ax_by_c"]
    normal = unit(np.array([-a, -b, 1.0]))
    pose = transform([*xy, a * xy[0] + b * xy[1] + c], yaw)
    side = unit(np.cross(normal, pose[:3, 0]))
    pose[:3, :3] = np.column_stack((np.cross(side, normal), side, normal))
    pose[:3, 3] -= asset.low * normal
    asset.support = floor_check(world, asset, pose)
    return pose
