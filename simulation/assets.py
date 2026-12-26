"""Shared GLB geometry and joint transforms for Open3D and Blender."""

import io
from functools import lru_cache
import json

import numpy as np

from simulation.models import BIPED_HEAD, FIXED, LIFT_MODELS, LIFT_JOINT
from simulation.paths import model_path, robot_path

Y_UP_TO_Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
A, B, C = "MZ2501_V1.2", "MZ2501_V1.1", "MZ2603_V1.0.2"


def rotation(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def decode_rgb(data):
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@lru_cache(maxsize=12)
def cached_glb(path, mtime):
    return path.read_bytes()


class Asset:
    @classmethod
    def from_record(cls, r):
        return cls(r["model"], r["joints_rad"], lift_m=r.get("waist_lift_m", 0.0))

    def __init__(
        self, name, joints=None, decode=None, *, lift_m=0.0, configuration=None
    ):
        self.name = name
        self.decode = decode or decode_rgb
        self.joints = joints or {}
        self.lift_m = float(lift_m)
        if self.lift_m and name not in LIFT_MODELS:
            raise ValueError(f"No waist lift on {name}")
        self.lift_applied = False
        self.configuration = configuration
        path = (
            model_path(name)
            if configuration is None
            else robot_path(name, configuration)
        )
        raw = cached_glb(path, path.stat().st_mtime_ns)
        end = 20 + int.from_bytes(raw[12:16], "little")
        self.data = json.loads(raw[20:end])
        self.buffer = memoryview(raw)[end + 8 :]
        self.textures = {}
        self.parts = []
        self.head_delta = np.eye(4)
        for node in self.data["scenes"][0]["nodes"]:
            self.walk(node, Y_UP_TO_Z)
        if self.lift_m and not self.lift_applied:
            raise ValueError("Waist translation missing")
        self.low = min(part[1][:, 2].min() for part in self.parts)

    def head_shell(self, name):
        return self.name != FIXED and name.startswith("part_link_5_")

    def view(self, index):
        view = self.data["bufferViews"][index]
        start = view.get("byteOffset", 0)
        assert "byteStride" not in view
        return self.buffer[start : start + view["byteLength"]]

    def read(self, index):
        acc = self.data["accessors"][index]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[
            acc["componentType"]
        ]
        size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        return np.frombuffer(
            self.view(acc["bufferView"]),
            dtype,
            acc["count"] * size,
            acc.get("byteOffset", 0),
        ).reshape(-1, size)

    def walk(self, index, parent):
        node = self.data["nodes"][index]
        pose = parent @ np.array(node.get("matrix", np.eye(4))).reshape(4, 4).T
        joint = node.get("extras", {}).get("simJoint")
        if joint and joint["name"] == LIFT_JOINT and self.name in LIFT_MODELS:
            if (
                joint["kind"] != "prismatic"
                or not joint["lo"] <= self.lift_m <= joint["hi"]
                or LIFT_JOINT in self.joints
            ):
                raise ValueError(
                    "Expected waist translation in metres, within GLB limits"
                )
            # Translate the waist subtree and the camera pivot in base coordinates.
            offset = (pose[:3, :3] @ joint["axis"]) * self.lift_m
            pose[:3, 3] += offset
            self.head_delta[:3, 3] += offset
            self.lift_applied = True
        elif joint and joint["name"] in self.joints:
            angle = self.joints[joint["name"]]
            assert joint["lo"] <= angle <= joint["hi"] and joint["kind"] == "revolute"
            if joint["name"] in ("Head1_Joint", "Head2_Joint", *BIPED_HEAD):
                # The parent pose already includes upstream joint motion.
                pivot = pose.copy()
                spin = np.eye(4)
                spin[:3, :3] = rotation(joint["axis"], angle)
                self.head_delta = pivot @ spin @ np.linalg.inv(pivot) @ self.head_delta
            pose[:3, :3] = pose[:3, :3] @ rotation(joint["axis"], angle)
        if "mesh" in node:
            for prim in self.data["meshes"][node["mesh"]]["primitives"]:
                attrs = prim["attributes"]
                verts = self.read(attrs["POSITION"]) @ pose[:3, :3].T + pose[:3, 3]
                faces = self.read(prim["indices"]).reshape(-1, 3).astype("i")
                tex = uv = None
                if "COLOR_0" in attrs:
                    colors = self.read(attrs["COLOR_0"])[:, :3]
                    color = colors[0].astype("f") / 255
                else:
                    mat = self.data["materials"][prim["material"]][
                        "pbrMetallicRoughness"
                    ]
                    color = np.array(mat.get("baseColorFactor", [1] * 4)[:3], dtype="f")
                    if "baseColorTexture" in mat and "TEXCOORD_0" in attrs:
                        src = self.data["textures"][mat["baseColorTexture"]["index"]][
                            "source"
                        ]
                        if src not in self.textures:
                            image = self.view(self.data["images"][src]["bufferView"])
                            self.textures[src] = self.decode(image)
                        tex = self.textures[src]
                        uv = self.read(attrs["TEXCOORD_0"])
                self.parts.append(
                    (node["name"], verts.astype("f"), faces, color, tex, uv)
                )
        for child in node.get("children", []):
            self.walk(child, pose)
