"""32 spp production with bounded CPU/GPU pipelining and verified checkpoints."""

import fcntl
import io
import json
import os
import select
import shutil
import subprocess
import tempfile
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.generate import CAM, ROOT, SCENES, camera_data, frame, scene_data
from scripts.intrinsics import DEST, intrinsic
from simulation.isp import process
from simulation.paths import CALIBRATION, ROOMS, INTERNAL, PILOT, REPLICA_BATCH

WORK = ROOT / "tmp/robot32" if ROOMS == INTERNAL else PILOT / "work"
if REPLICA_BATCH:
    WORK = ROOT / "tmp/replica32"
BLENDER = "/root/miniconda3/envs/nn-visual-geometry/bin/python3.11"
ISP = json.loads((CALIBRATION / "isp_reference.json").read_text())
COUNT = 1000
START = time.time()


def event(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def local(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial")
    temp.write_bytes(data)
    temp.replace(path)


def put(path, data):
    for i in range(4):
        try:
            path.write_bytes(data)
            if path.read_bytes() != data:
                raise OSError(path)
            return
        except OSError:
            if i == 3:
                raise
            time.sleep(2**i)


class Worker:
    def __init__(self, mode, logdir=WORK):
        self.logdir = logdir
        self.mode = mode
        self.proc = None
        self.count = 0

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.reply.close()
            self.proc = None

    def call(self, row, path=""):
        if self.count >= 80 or (self.proc and self.proc.poll() is not None):
            self.close()
        if not self.proc:
            rd, wr = os.pipe()
            self.reply = os.fdopen(rd)
            with (self.logdir / (self.mode + ".log")).open("w") as log:
                self.proc = subprocess.Popen(
                    [BLENDER, "-u", "-m", "scripts.worker32", self.mode, str(wr)],
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    pass_fds=(wr,),
                    env=dict(os.environ, PYTHONPATH="/tmp/sim_bpy45:."),
                )
            os.close(wr)
            self.count = 0
        self.count += 1
        try:
            print(json.dumps([row, str(path)]), file=self.proc.stdin, flush=True)
            if not select.select([self.reply], [], [], 420)[0]:
                raise TimeoutError(self.mode)
            issues = json.loads(self.reply.readline())
            if issues is None:
                raise RuntimeError(self.mode)
            return issues
        except Exception:
            self.close()
            raise


def prepare(audit, name, idx, trial):
    for k in range(10):
        seed = 20261226 + trial * 100 + k
        # Vary the anchor and camera on difficult scans, preserving the requested
        # number of robots. Keep the output key independent of the sampling index.
        sample_idx = idx + 3 * (trial * 10 + k) * 37 if REPLICA_BATCH else idx
        try:
            _, mask, row = frame(
                name,
                sample_idx,
                seed,
                *scene_data(name, geometry_only=ROOMS != INTERNAL),
                *camera_data(),
                all_models=True,
                ids_only=True,
                platform=idx % 5 == 4,
            )
        except RuntimeError:
            event("resample", name, idx, k)
            continue
        if REPLICA_BATCH:
            row.update(id=f"{idx:06}", sample_idx=sample_idx)
        row.update(
            light_seed=seed * 10000 + list(SCENES).index(name) * 1000 + idx,
            all_models=True,
        )
        issues = audit.call(row)
        if not issues:
            return row, mask
        event("collision", name, idx, issues[:2])
    raise RuntimeError("No collision-free sample")


def export(row, ref, raw):
    name, key = row["scene"], row["id"]
    valid = camera_data()[0]
    with Image.open(raw / "rgb.png") as image:
        rgb = np.array(image.convert("RGB"))
    from simulation.index_pass import read_ids

    ids = (
        read_ids(raw / "pass.exr")
        if (raw / "pass.exr").exists()
        else np.load(raw / "ids.npy")
    )
    if (
        ids.shape != valid.shape
        or rgb.shape != (*valid.shape, 3)
        or ids.dtype != np.uint8
    ):
        raise ValueError("shape")
    ids[~valid] = 0
    rgb[~valid] = 0
    light = json.loads((raw / "light.json").read_text())
    if (
        light["samples"] != 32
        or light["device"] != "GPU"
        or light["profile"]["room"] != name
    ):
        raise ValueError("settings")
    if not 12 < rgb[valid].mean() < 240:
        raise ValueError("exposure")
    if np.unique(ids).tolist() != list(range(len(row["robots"]) + 1)):
        raise ValueError("labels")
    ious = []
    for r in row["robots"]:
        ground = r["floor_check"]
        if (
            ground["support"] != "floor"
            or ground["max_gap_m"] > 0.002
            or not ground["geometry"]
        ):
            raise ValueError("Invalid ground contact")
        a, b = ids == r["label"], ref == r["label"]
        r["visible_pixels"] = int(a.sum())
        ious.append(float((a & b).sum() / (a | b).sum()))
        if r["visible_pixels"] < 4000 or ious[-1] < 0.99:
            raise ValueError(("visibility", ious))
    img, params = process(rgb, valid, ISP, row["light_seed"])
    row.update(
        isp=params,
        cycles_lighting=light,
        mesh_audit=[],
        alignment=dict(
            scene=name,
            id=key,
            instance_iou=ious,
            different_pixels=int(np.count_nonzero(ids != ref)),
        ),
    )
    for k in ["light_rgb", "light_xyz_m", "ev_delta"]:
        row.pop(k)
    pair = []
    for sub, ext, pixels in [("images", "jpg", img), ("masks", "png", ids)]:
        path = Path(name) / sub / (key + "." + ext)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(
            buf,
            format="JPEG" if ext == "jpg" else "PNG",
            quality=params["jpeg_quality"],
        )
        data = buf.getvalue()
        with Image.open(io.BytesIO(data)) as check:
            check.load()
            if check.size != (1920, 1200) or (
                ext == "png" and not np.array_equal(check, ids)
            ):
                raise ValueError(path)
        if not REPLICA_BATCH:
            local(WORK / "verified" / path, data)
        pair.append((DEST / path, data))
    for path, data in pair:
        put(path, data)
    local(WORK / "records" / name / (key + ".json"), json.dumps(row).encode())
    return min(ious)


def progress(done, name, status):
    d = dict(
        status=status,
        scene=name,
        completed=sum(done.values()),
        total=COUNT * len(SCENES),
        by_scene=done,
        updated=time.strftime("%F %T"),
        elapsed_seconds=round(time.time() - START),
        pid=os.getpid(),
    )
    local(WORK / "progress.json", json.dumps(d, indent=2).encode())


def manifest(name):
    paths = sorted((WORK / "records" / name).glob("*.json"))
    if paths:
        data = b"".join(p.read_bytes() + b"\n" for p in paths)
        put(DEST / "metadata" / (name + ".jsonl"), data)


def run_scene(name, done):
    if json.loads(
        (DEST / name / "calibration/intrinsic.json").read_text()
    ) != intrinsic(name, CAM):
        raise ValueError("calibration mismatch")
    records = WORK / "records" / name
    pending = [i for i in range(COUNT) if not (records / f"{i:06}.json").exists()]
    done[name] = COUNT - len(pending)
    progress(done, name, "running")
    if done[name]:
        manifest(name)
    if not pending:
        return
    event("scene", name, "pending", len(pending))
    workers = int(os.environ.get("ROBOT_GPU_WORKERS", "1"))
    if workers not in (1, 2):
        raise ValueError("Use 1 or 2 GPU workers")
    shared = Path("/dev/shm")
    if not shared.is_dir() or shutil.disk_usage(shared).free < 2**30:
        shared = WORK
    with ExitStack() as stack:
        temp = Path(
            stack.enter_context(
                tempfile.TemporaryDirectory(dir=shared, prefix="robot32-")
            )
        )
        audit = Worker("audit")
        stack.callback(audit.close)
        engines = [Worker("fast" + str(i)) for i in range(workers)]
        for engine in engines:
            stack.callback(engine.close)
        cpu = stack.enter_context(ThreadPoolExecutor(1))
        gpu = stack.enter_context(ThreadPoolExecutor(workers))
        post = stack.enter_context(ThreadPoolExecutor(1))
        free = deque(engines)
        queue = deque((i, 0) for i in pending)
        ready = deque()
        jobs = {}
        last = time.monotonic()
        event("pipeline", workers, "gpu workers", shared)
        # At most two waiting frames beyond the active renderers, plus one export.
        while jobs or ready or queue:
            while ready and free:
                idx, trial, row, mask = ready.popleft()
                engine = free.popleft()
                folder = temp / f"{idx:06}-{trial}"
                t = time.monotonic()
                jobs[gpu.submit(engine.call, row, folder)] = (
                    "render",
                    idx,
                    trial,
                    (engine, folder, row, mask, t),
                )
            while queue and len(jobs) + len(ready) < workers + 3:
                idx, trial = queue.popleft()
                jobs[cpu.submit(prepare, audit, name, idx, trial)] = (
                    "prepare",
                    idx,
                    trial,
                    None,
                )
            completed, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for task in completed:
                stage, idx, trial, ctx = jobs.pop(task)
                if stage == "render":
                    engine, folder, row, mask, t = ctx
                    free.append(engine)
                elif stage == "export":
                    folder, render_time = ctx
                try:
                    result = task.result()
                except Exception:
                    event("retry", stage, name, idx, trial)
                    traceback.print_exc()
                    if stage != "prepare":
                        shutil.rmtree(folder, ignore_errors=True)
                    if trial >= 4:
                        raise
                    queue.appendleft((idx, trial + 1))
                    continue
                if stage == "prepare":
                    ready.append((idx, trial, *result))
                elif stage == "render":
                    duration = time.monotonic() - t
                    jobs[post.submit(export, row, mask, folder)] = (
                        "export",
                        idx,
                        trial,
                        (folder, duration),
                    )
                else:
                    shutil.rmtree(folder)
                    done[name] += 1
                    now = time.monotonic()
                    event(
                        "verified",
                        name,
                        idx,
                        "iou",
                        round(result, 6),
                        "render_s",
                        round(render_time, 2),
                        "seconds",
                        round(now - last, 2),
                    )
                    last = now
                    if done[name] <= 5 or done[name] % 20 == 0:
                        manifest(name)
                    progress(done, name, "running")
        manifest(name)


def initialize_replica():
    accepted = json.loads((ROOMS / "accepted.json").read_text())
    if len(SCENES) != 18 or list(SCENES) != accepted["names"]:
        raise ValueError("Replica library differs from acceptance report")
    (DEST / "metadata").mkdir(parents=True, exist_ok=True)
    for name in SCENES:
        if not name.startswith("replica_") or name not in accepted["results"]:
            raise ValueError(name)
        for sub in ("images", "masks", "calibration"):
            (DEST / name / sub).mkdir(parents=True, exist_ok=True)
        path = DEST / name / "calibration/intrinsic.json"
        spec = intrinsic(name, CAM)
        if not path.exists():
            put(path, json.dumps(spec, indent=2).encode())
        elif json.loads(path.read_text()) != spec:
            raise ValueError(f"Calibration mismatch: {name}")


def main():
    if ROOMS != INTERNAL and not REPLICA_BATCH:
        raise ValueError("Use scripts.replica_pilot for preview libraries")
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "job.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = {n: len(list((WORK / "records" / n).glob("*.json"))) for n in SCENES}
        if REPLICA_BATCH:
            progress(done, None, "initializing")
            initialize_replica()
        for name in SCENES:
            try:
                run_scene(name, done)
            except KeyboardInterrupt:
                progress(done, name, "paused")
                raise
            except Exception:
                progress(done, name, "failed")
                raise
        progress(done, None, "complete")
        event("complete", done)


if __name__ == "__main__":
    main()
