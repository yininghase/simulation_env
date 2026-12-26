"""Offline triangle overlap audit on the posed meshes, including Ego's head."""

from simulation.paths import room_configs
import json
from itertools import combinations
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree

from simulation.assets import Asset

ROOT = Path(__file__).resolve().parents[1]


class Part:
    def __init__(self, name, v, f, pose):
        self.name = name
        self.v = (v @ pose[:3, :3].T + pose[:3, 3]).astype("f")
        self.f = f
        self.lo = self.v.min(0)
        self.hi = self.v.max(0)
        self.tree = None

    def bvh(self):
        if self.tree is None:
            mesh = bpy.data.meshes.new("audit")
            mesh.vertices.add(len(self.v))
            mesh.vertices.foreach_set("co", self.v.ravel())
            mesh.loops.add(self.f.size)
            mesh.loops.foreach_set("vertex_index", self.f.ravel())
            mesh.polygons.add(len(self.f))
            mesh.polygons.foreach_set(
                "loop_start", np.arange(0, self.f.size, 3, dtype="i")
            )
            mesh.update()
            bm = bmesh.new()
            bm.from_mesh(mesh)
            self.tree = BVHTree.FromBMesh(bm)
            bm.free()
            bpy.data.meshes.remove(mesh)
        return self.tree

    def intersects(self, other):
        return (
            np.all(self.hi >= other.lo)
            and np.all(other.hi >= self.lo)
            and bool(self.bvh().overlap(other.bvh()))
        )


def parts(asset, pose):
    return [Part(name, v, f, np.asarray(pose)) for name, v, f, *_ in asset.parts]


def arm_sides(asset):
    sides = {}

    def walk(i, side=None):
        node = asset.data["nodes"][i]
        joint = node.get("extras", {}).get("simJoint", {}).get("name", "")
        if joint.startswith(("Larm", "Rarm")):
            side = joint[0]
        elif joint.startswith("shoulder0_"):
            side = "L" if "_left_" in joint else "R"
        if "mesh" in node:
            sides[node["name"]] = side
        for child in node.get("children", []):
            walk(child, side)

    for i in asset.data["scenes"][0]["nodes"]:
        walk(i)
    return sides


def audit(room, row):
    issues = []
    robots = []
    for r in row["robots"]:
        asset = Asset.from_record(r)
        body = parts(asset, r["T_W_base"])
        sides = arm_sides(asset)
        pose = np.asarray(r["T_W_base"])
        for a in body:
            for wall in room:
                if a.intersects(wall):
                    # Allow tread contact with the support plane in base coordinates.
                    hits = [j for _, j in a.bvh().overlap(wall.bvh())]
                    local_z = (wall.v[wall.f[hits]] - pose[:3, 3]) @ pose[:3, 2]
                    if np.max(local_z - asset.low) <= 0.0005:
                        continue
                    issues.append([r["label"], a.name, "room", wall.name])
            for i, other in enumerate(robots, 1):
                for b in other:
                    if a.intersects(b):
                        issues.append([r["label"], a.name, i, b.name])
        for a, b in combinations(body, 2):
            if {sides[a.name], sides[b.name]} == {"L", "R"} and a.intersects(b):
                issues.append([r["label"], a.name, r["label"], b.name])
        robots.append(body)
    return issues


if __name__ == "__main__":
    reports = {"realism": {}, "studio": {}, "online": {}}
    for name in room_configs():
        room = None
        for group, source, count in [
            ("realism", "poses/robot", 3),
            ("studio", "studio/source", 1),
            ("online", "online/source", 2),
        ]:
            path = ROOT / "outputs" / source / "metadata" / f"{name}.jsonl"
            if not path.exists():
                continue
            for row in list(map(json.loads, path.read_text().splitlines()))[:count]:
                if room is None:
                    room = parts(
                        Asset(name, decode=lambda data: None), row["T_W_scene"]
                    )
                key = name + "/" + row["id"]
                issues = audit(room, row)
                print(group, key, len(issues), issues[:3], flush=True)
                reports[group][key] = issues
    for group, report in reports.items():
        if not report:
            continue
        (ROOT / "outputs" / group).mkdir(exist_ok=True, parents=True)
        (ROOT / "outputs" / group / "mesh_audit.json").write_text(
            json.dumps(report, indent=2)
        )
