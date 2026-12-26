"""Persistent Cycles worker, one room per process, with optional paired timing."""

import json
import sys
import time
import os
import traceback
from pathlib import Path
from types import SimpleNamespace

from scripts.cycles import (
    bpy,
    np,
    Matrix,
    Asset,
    add_robots,
    render,
    save_frame,
    vary_lights,
)

ARGS = SimpleNamespace(
    device="OPTIX", samples=32, scale=100, threads=14, lighting="fixed", persistent=True
)


class Room:
    scene = None

    def __init__(self, fast=False):
        self.args = SimpleNamespace(**vars(ARGS))
        self.args.mesh_cache = {} if fast else None
        self.args.defer_index = fast

    def run(self, row, path):
        if self.scene is None:
            self.scene, self.profile = render(row, self.args, path)
            self.key = (row["scene"], row["camera"], row["T_W_scene"])
            return
        assert self.key == (row["scene"], row["camera"], row["T_W_scene"])
        scene = self.scene
        objects = [o for o in scene.objects if o.pass_index > 0]
        if self.args.mesh_cache is not None:
            for obj in objects:
                scene.collection.objects.unlink(obj)
        else:
            meshes = [o.data for o in objects]
            mats = {m for mesh in meshes for m in mesh.materials}
            bpy.data.batch_remove(objects + meshes + list(mats))
        scene.camera.matrix_world = Matrix(
            np.array(row["T_W_C"]) @ np.diag([1, -1, -1, 1])
        )
        add_robots(scene, row, "fixed", self.args.mesh_cache)
        profile = vary_lights(scene, row, self.profile)
        save_frame(scene, path, self.args, profile)


def bench():
    src = Path("tmp/spp_compare/source/metadata/floor25_160430.jsonl")
    a = json.loads(src.read_text())
    b = json.loads(
        Path(
            "tmp/spp_compare/ego_checks/MZ2501_V1.1/metadata/floor25_160430.jsonl"
        ).read_text()
    )
    out = Path("tmp/robot32/bench")
    room = Room()
    for i, row in enumerate([a, b, a]):
        start = time.monotonic()
        room.run(row, out / str(i))
        print("Measured", i, round(time.monotonic() - start, 3), flush=True)


def serve(mode, fd):
    from scripts.check_meshes import audit, parts

    room = Room(fast=mode.startswith("fast"))
    walls = None
    with os.fdopen(fd, "w", buffering=1) as out:
        for line in sys.stdin:
            try:
                row, path = json.loads(line)
                issues = []
                if mode == "audit":
                    if walls is None:
                        walls = parts(
                            Asset(row["scene"], decode=lambda data: None),
                            row["T_W_scene"],
                        )
                    issues = audit(walls, row)
                else:
                    room.run(row, Path(path))
                print(json.dumps(issues), file=out)
            except Exception:
                traceback.print_exc()
                print("null", file=out)
                break


if __name__ == "__main__":
    if len(sys.argv) == 1:
        bench()
    else:
        serve(sys.argv[1], int(sys.argv[2]))
