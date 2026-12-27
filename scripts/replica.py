"""Convert local Replica quad meshes and raw RGB16F PTex to simulation GLBs."""

import argparse
import json
import struct
import math
from pathlib import Path
import numpy as np
import cv2
from simulation.paths import ASSETS

SOURCE = ASSETS / "environments/Replica"
cv2.setNumThreads(1)


def mesh(path, semantic=False):
    with path.open("rb") as f:
        header = f.read(1024).split(b"end_header\n")[0]

    def count(key):
        return int(header.split(b"element " + key + b" ")[1].splitlines()[0])

    if (
        not header.startswith(b"ply\n")
        or b"format binary_little_endian 1.0" not in header
    ):
        raise ValueError(path)
    offset = len(header) + len(b"end_header\n")
    v = np.memmap(
        path,
        [("p", "3<f4"), ("n", "3<f4"), ("c", "3u1")],
        "r",
        offset,
        count(b"vertex"),
    )
    dtype = [("size", "u1"), ("q", "4<u4")] + ([("id", "<u2")] if semantic else [])
    faces = np.memmap(path, dtype, "r", offset + v.nbytes, count(b"face"))
    if (
        not (faces["size"] == 4).all()
        or path.stat().st_size != offset + v.nbytes + faces.nbytes
    ):
        raise ValueError(path)
    return v, faces


def blocks(path):
    data = path.read_bytes()
    off = 8
    for _ in range(struct.unpack_from("<Q", data)[0]):
        n = struct.unpack_from("<Q", data, off)[0]
        yield np.frombuffer(data, "<u4", n, off + 8)
        off += 8 + 4 * n
    if off != len(data):
        raise ValueError("Unexpected PTex index length")


TRI = [0, 1, 2, 0, 2, 3]


def navigation(path, T):
    data = path.read_bytes()
    if struct.unpack_from("<II", data) != (0x4D534554, 1):
        raise ValueError(path)
    off = 40
    for _ in range(struct.unpack_from("<I", data, 8)[0]):
        size = struct.unpack_from("<I", data, off + 4)[0]
        off += 8
        if data[off : off + 4] != b"VAND":
            raise ValueError("Unknown navigation tile")
        n, m = struct.unpack_from("<2I", data, off + 24)
        p = np.frombuffer(data, "<f4", 3 * m, off + 100).reshape(-1, 3)
        p = p[:, [0, 2, 1]] * [1, -1, 1] @ T[:3, :3].T + T[:3, 3]
        for j in range(n):
            a = off + 100 + m * 12 + 32 * j
            if data[a + 31] >> 6 == 0:
                yield p[np.frombuffer(data, "<u2", data[a + 30], a + 4)]
        off += size


def covered_groups(probe, p):
    """Rank four-robot groups by angular separation in well-scanned sectors."""
    from scipy.spatial.transform import Rotation
    from simulation.paths import CALIBRATION, INTERNAL
    from simulation.renderer import rays

    camera = json.loads((CALIBRATION / "camera.json").read_text())
    mount = json.loads((INTERNAL / "room_714/scene.json").read_text())["ego"][
        "T_base_C"
    ]
    dirs = rays(camera)[1][::3900] @ np.array(mount)[:3, :3].T
    rng = np.random.default_rng(3)
    solutions = []
    for yaw in range(0, 360, 20):
        mat = Rotation.from_euler("ZY", [yaw, -10], degrees=True).as_matrix()
        sample = dirs @ mat.T
        origins = np.c_[p, np.full(len(p), 1.45)]
        miss = (
            probe.trace(
                np.repeat(origins, len(sample), axis=0), np.tile(sample, (len(p), 1))
            )["geomID"]
            < 0
        )
        a = miss.reshape(len(p), -1).mean(1)
        for i in np.where(a < 0.006)[0]:
            delta = p - p[i]
            dist = np.linalg.norm(delta, axis=1)
            angles = np.angle(
                (delta[:, 0] + delta[:, 1] * 1j) * np.exp(-1j * np.radians(yaw))
            )
            options = (abs(angles) < 1.1) & (dist > 1) & (dist < 2.8)
            if options.sum() < 3:
                continue
            r = np.c_[delta[options], np.full(options.sum(), -0.55)]
            rlen = np.linalg.norm(r, axis=1)
            clear = (
                probe.trace(np.broadcast_to(origins[i], r.shape), r / rlen[:, None])[
                    "tfar"
                ]
                > rlen
            )
            visible = np.where(options)[0][clear]
            if len(visible) < 3:
                continue
            take = rng.choice(visible, (150, 3))
            good = (
                np.min(
                    np.linalg.norm(p[take] - p[np.roll(take, 1, axis=1)], axis=2),
                    axis=1,
                )
                > 1
            )
            good &= abs(angles[take].mean(1)) < 0.16
            score = np.min(np.diff(np.sort(angles[take], axis=1), axis=1), axis=1)
            if good.any():
                k = (score * good).argmax()
                solutions.append((score[k], i, *take[k]))
    groups = np.array([x[1:] for x in sorted(solutions, reverse=True)[:90]])
    if not len(groups):
        raise ValueError("No covered four-robot positions")
    return groups.tolist()


def ground(v, q, labels, info, h, report):
    from scipy.spatial.transform import Rotation
    from simulation.renderer import World

    up = -np.array(info["gravity_dir"])
    floor = np.where(labels == 40)[0]
    p = v["p"][q[floor]].mean(1).astype(float)
    z = p @ up
    peak = (
        np.bincount(np.round((z - z.min()) / 0.04).astype(int)).argmax() * 0.04
        + z.min()
    )
    keep = abs(z - peak) < 0.055
    for threshold in [0.035, 0.025, 0.02]:
        center = p[keep].mean(0)
        up = np.linalg.eigh(np.cov(p[keep].T))[1][:, 0]
        up *= np.sign(up[2])
        keep = abs((p - center) @ up) < threshold
    if np.dot(up, -np.array(info["gravity_dir"])) < 0.995:
        raise ValueError(up)
    T = np.eye(4)
    T[:3, :3] = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up])[0].as_matrix()
    T[2, 3] = -center @ up
    xyz = (v["p"] @ T[:3, :3].T + T[:3, 3]).astype("f")
    # office_0 has a raised rug covering nearly the entire walkable room.
    # Fit its separate support level, keeping bare floor out of the whitelist.
    if report["source"] == "office_0":
        rug = np.where(labels == 98)[0]
        height = float(np.median(xyz[q[rug], 2]))
        if not 0 < height < 0.035:
            raise ValueError("unexpected rug height")
        floor = rug
        xyz[:, 2] -= height
        T[2, 3] -= height
        report.update(support="ground rug", rug_above_floor_m=height)
    corners = xyz[q[floor]]
    norm = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    good = (np.max(abs(corners[:, :, 2]), axis=1) < 0.022) & (
        norm[:, 2] > 0.96 * np.linalg.norm(norm, axis=1)
    )
    if report.get("support") == "ground rug":
        # Individual faces resolve carpet pile. Estimate the normal on
        # the nearest 48 quads and keep the same 22 mm scan residual limit.
        from scipy.spatial import cKDTree

        centers = corners.mean(axis=1)
        _, near = cKDTree(centers).query(centers, k=48)
        smooth = norm[near].sum(axis=1)
        good = (
            (np.max(abs(corners[:, :, 2]), axis=1) < 0.022)
            & (smooth[:, 2] > 0.96 * np.linalg.norm(smooth, axis=1))
            & (norm[:, 2] > 0)
        )
    approved = floor[good]
    report.update(
        transform=T.tolist(),
        inverse=np.linalg.inv(T).tolist(),
        floor_quads=len(floor),
        approved=len(approved),
    )
    print(report["source"], "approved floor quads", len(approved), flush=True)
    affected = np.unique(q[approved])
    report["max_snap_m"] = float(np.max(abs(xyz[affected, 2])))
    xyz[affected, 2] = 0
    labels[approved] = 1000
    low = xyz.min(0)[:2]
    canvas = np.zeros(
        tuple(np.ceil((xyz.max(0)[:2] - low)[::-1] * 100).astype(int) + 1), np.uint8
    )
    for poly in navigation(h / "mesh_semantic.navmesh", T):
        if abs(np.median(poly[:, 2]) - 0.2) < 0.15:
            cv2.fillConvexPoly(
                canvas, np.rint((poly[:, :2] - low) * 100).astype("i"), 1
            )
    probe = World()
    world = probe.scene
    world.add_triangles(xyz, q[:, TRI].reshape(-1, 3).copy())

    def test(step):
        xy = np.argwhere(canvas[::step, ::step])[:, ::-1] * step / 100 + low
        points = (
            xy[:, None]
            + np.array([(x, y) for x in [-0.24, 0, 0.24] for y in [-0.24, 0, 0.24]])
        ).reshape(-1, 2)
        rays = np.zeros((len(points), 6), "f")
        rays[:, :2] = points
        rays[:, 2] = 1.8
        rays[:, 5] = -1
        hit = world.cast_rays(rays, nthreads=3)
        idx = hit["primitive_ids"].numpy() // 2
        ok = (labels[np.minimum(idx, len(labels) - 1)] == 1000) & (
            abs(hit["t_hit"].numpy() - 1.8) < 0.002
        )
        return xy[ok.reshape(-1, 9).all(1)]

    stations = test(25)
    if len(stations) < 30:
        stations = test(12)
    print("stations", len(stations), flush=True)
    if not len(stations):
        raise ValueError("no safe station")
    np.random.default_rng(42).shuffle(stations)
    if report["source"] == "apartment_2":
        report["four_robot_groups"] = covered_groups(probe, stations)
    return xyz, stations


def load(name, cache):
    h = SOURCE / name / "habitat"
    d = cache / name
    info = json.loads((h / "info_semantic.json").read_text())
    v, f = mesh(d / "mesh.ply")
    vs, fs = mesh(d / "habitat/mesh_semantic.ply", True)
    q = f["q"].copy()
    if not np.array_equal(v["p"], vs["p"]) or not np.array_equal(q, fs["q"]):
        raise ValueError("semantic mismatch")
    ids = fs["id"].copy()
    lut = np.full(65536, -1, "i")
    lut[: len(info["id_to_label"])] = info["id_to_label"]
    labels = lut[ids]
    report = dict(
        source=name,
        quads=len(q),
        bounds=[v["p"].min(0).tolist(), v["p"].max(0).tolist()],
    )
    xyz, stations = ground(v, q, labels, info, h, report)
    return xyz, q, labels, ids, stations, report


class GLB:
    def __init__(self):
        self.bin = bytearray()
        self.doc = dict(
            asset={"version": "2.0"},
            scene=0,
            scenes=[dict(nodes=[])],
            nodes=[],
            meshes=[],
            accessors=[],
            bufferViews=[],
            materials=[],
            textures=[],
            images=[],
        )

    def push(self, key, value):
        a = self.doc[key]
        a.append(value)
        return len(a) - 1

    def view(self, data):
        offset = len(self.bin)
        self.bin.extend(data)
        self.bin.extend(bytes(-len(data) % 4))
        return self.push(
            "bufferViews", dict(buffer=0, byteOffset=offset, byteLength=len(data))
        )

    def accessor(self, a, kind):
        acc = dict(
            bufferView=self.view(a.tobytes()),
            componentType=5125 if kind == "SCALAR" else 5126,
            count=len(a),
            type=kind,
        )
        if kind == "VEC3":
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        return self.push("accessors", acc)

    def texture(self, rgb):
        ok, data = cv2.imencode(
            ".jpg",
            rgb[:, :, ::-1],
            [
                cv2.IMWRITE_JPEG_QUALITY,
                96,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
            ],
        )
        if not ok:
            raise ValueError("jpeg")
        i = self.push(
            "images", dict(bufferView=self.view(data.tobytes()), mimeType="image/jpeg")
        )
        self.push("textures", dict(source=i))
        return self.push(
            "materials",
            dict(
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=i),
                    metallicFactor=0,
                    roughnessFactor=0.85,
                ),
            ),
        )

    def part(self, xyz, uv, mat, extras):
        faces = (
            np.arange(len(uv), dtype="uint32")[:, None] * 4 + np.array(TRI, "uint32")
        ).ravel()
        attrs = dict(
            POSITION=self.accessor(xyz.reshape(-1, 3), "VEC3"),
            TEXCOORD_0=self.accessor(uv.reshape(-1, 2), "VEC2"),
        )
        prim = dict(
            attributes=attrs, indices=self.accessor(faces, "SCALAR"), material=mat
        )
        i = self.push("meshes", dict(primitives=[prim]))
        name = f"geometry_{i}"
        self.push("nodes", dict(name=name, mesh=i, extras=extras))
        self.doc["scenes"][0]["nodes"].append(i)
        return name

    def save(self, path):
        self.doc["buffers"] = [dict(byteLength=len(self.bin))]
        js = json.dumps(self.doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with path.open("wb") as f:
            f.write(
                struct.pack(
                    "<4I4s",
                    0x46546C67,
                    2,
                    len(js) + len(self.bin) + 28,
                    len(js),
                    b"JSON",
                )
            )
            f.write(js)
            f.write(struct.pack("<I4s", len(self.bin), b"BIN\0"))
            f.write(self.bin)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def convert(name, cache, root):
    key = "replica_" + name
    if not name.isidentifier() or root.resolve() in (
        SOURCE,
        ASSETS / "environments/internal_env",
        ASSETS / "environments/replica_glb",
    ):
        raise ValueError("Use a staging directory and a Replica scene name")
    dest = root / key
    dest.mkdir(parents=True, exist_ok=True)
    xyz, q, labels, ids, stations, report = load(name, cache)
    chunks = list(blocks(SOURCE / name / "habitat/sorted_faces.bin"))
    if not np.array_equal(np.sort(np.concatenate(chunks)), np.arange(len(q))):
        raise ValueError("face permutation")
    textures = cache / name / "textures"

    def raw(i):
        w = math.ceil(math.sqrt(len(chunks[i]))) * 16
        return np.memmap(textures / f"{i}-color-ptex.hdr", "<u2", "r").reshape(w, w, 3)

    values = (
        np.concatenate([raw(i)[::35, ::35].ravel() for i in range(len(chunks))])
        .view("<f2")
        .astype("f")
    )
    median = float(np.median(values[np.isfinite(values) & (values > 0)]))
    x = np.nan_to_num(
        np.arange(65536, dtype="<u2").view("<f2").astype("f"), posinf=65504
    ).clip(0, 65504)
    lut = np.round(255 * (x / (x + 1.8 * median)) ** (1 / 2.2)).astype("u1")
    report.update(
        hdr_median=median, atlases=len(chunks), tile_px=16, stations=len(stations)
    )
    glb = GLB()
    floor = []
    groups = {}
    source = []
    start = 0
    pos = (xyz[:, [0, 2, 1]] * np.array([1, 1, -1], "f")).astype("f")
    types = {
        40: "floor_excluded",
        1000: "floor",
        93: "wall",
        97: "window",
        7: "bed",
        80: "table",
        -1: "other",
    }
    labels[~np.isin(labels, list(types))] = -1
    for i, idx in enumerate(chunks):
        img = raw(i)
        rgb = lut[img]
        # This scan has a strong magenta cast even on nominally neutral walls.
        if name == "office_1":
            report["chroma_scale"] = 0.28
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            cv2.addWeighted(
                rgb, 0.28, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), 0.72, 0, dst=rgb
            )
        mat = glb.texture(rgb)
        width = len(img) // 16
        for code, kind in types.items():
            tile = np.flatnonzero(labels[idx] == code)
            if not len(tile):
                continue
            original = idx[tile]
            source.append(original)
            base = np.column_stack([tile % width, tile // width]) * 16
            uv = (
                base[:, None]
                + np.array([[0.5, 0.5], [15.5, 0.5], [15.5, 15.5], [0.5, 15.5]])
            ) / len(img)
            desc = dict(category=kind, atlas=i, quad_offset=start, quads=len(tile))
            part = glb.part(pos[q[original]], uv.astype("f"), mat, desc)
            groups[part] = desc
            if code == 1000:
                floor.append(part)
            start += len(tile)
    if name.startswith("frl_apartment_"):
        # A separate ceiling behind the scanned walls. No original face IDs.
        z = float(xyz[:, 2].max()) + 0.02
        x0, y0 = xyz[:, :2].min(0) - 16
        x1, y1 = xyz[:, :2].max(0) + 16
        top = np.array([[x0, z, -y0], [x0, z, -y1], [x1, z, -y1], [x1, z, -y0]], "f")
        mat = glb.texture(np.full((16, 16, 3), 188, np.uint8))
        desc = dict(category="synthetic_ceiling", quads=1, height_m=z)
        part = glb.part(
            top, np.array([[[0, 0], [0, 1], [1, 1], [1, 0]]], "f"), mat, desc
        )
        groups[part] = desc
        report["synthetic_ceiling"] = part
    glb.save(dest / (key + ".glb"))
    src = np.concatenate(source)
    np.savez_compressed(dest / "faces.npz", source_quad=src, object_id=ids[src])
    write(
        dest / (key + ".json"),
        dict(name=key, geometry=groups, source="Replica/" + name),
    )
    write(
        dest / "floor.json",
        dict(geometry=floor, world_z_ax_by_c=[0, 0, 0], tolerance_m=0.002),
    )
    lights = []
    for x, y in stations:
        if all(math.hypot(x - a, y - b) > 2.25 for a, b, *_ in lights):
            lights.append([x, y, 2.16, 72, 1.45])
    window = None
    if (labels == 97).any():
        c = np.median(xyz[q[labels == 97, 0]], axis=0)
        target = stations[np.argmin(np.linalg.norm(stations - c[:2], axis=1))]
        loc = c * 0.8 + np.r_[target, 1.5] * 0.2
        window = [loc.tolist(), [*target, 1.0], 45, 1.2, 1.2]
    write(
        dest / "fixed_lights.json",
        dict(
            ceiling=lights,
            bedside=[],
            window=window,
            glass=[],
            aperture=[],
            diffuser=[],
            emit=[],
            exposure=0,
            scan_fill=0.45,
            sun_direction=[0.4, 0.5, -1],
        ),
    )
    mount = json.loads(
        (ASSETS / "environments/internal_env/room_714/scene.json").read_text()
    )["ego"]["T_base_C"]
    write(
        dest / "scene.json",
        dict(
            four_robot_groups=report.pop("four_robot_groups", []),
            coverage_retry_stride=17 if name == "apartment_2" else 0,
            max_missing_fraction=0.01 if name.startswith("apartment_") else 0.035,
            scene_xyz_m=[0, 0, 0],
            scene_yaw_deg=0,
            floor_xy_m=stations.tolist(),
            ego=dict(T_base_C=mount),
            lighting=dict(ev_delta=[-0.15, 0.15]),
        ),
    )
    write(
        dest / "sampling_ranges.json",
        dict(
            stations=stations.tolist(),
            source="navmesh + semantic floor + nine downward rays",
        ),
    )
    write(dest / "conversion.json", report)
    print("converted", key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--cache", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name in args.names:
        convert(name, args.cache, args.out)
