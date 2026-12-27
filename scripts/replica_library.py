"""Build an ordered Replica index or publish a verified preview library."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from simulation.paths import ASSETS, PILOT
from scripts.replica import SOURCE, write

ORDER = [
    "office_1",
    "hotel_0",
    "room_1",
    "apartment_0",
    "office_0",
    "office_2",
    "office_3",
    "office_4",
    "room_0",
    "room_2",
    "apartment_1",
    "apartment_2",
    *[f"frl_apartment_{i}" for i in range(6)],
]
TARGET = ASSETS / "environments/replica_glb"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with src.open("rb") as inp, dest.open("xb") as out:
            shutil.copyfileobj(inp, out, length=8 << 20)
    if sha(src) != sha(dest):
        raise IOError(f"Different content at {dest}")
    print("verified", dest, flush=True)


def index(root):
    names = [
        "replica_" + n
        for n in ORDER
        if (root / ("replica_" + n) / "conversion.json").exists()
    ]
    if not names:
        raise ValueError("no successful conversions")
    write(root / "index.json", dict(names=names, source="Replica"))
    return names


def validate(folder, preview):
    name = folder.name
    report = json.loads((folder / "conversion.json").read_text())
    audit = json.loads((preview / (name + ".json")).read_text())
    expected = 6 if report["source"] in ORDER[:3] else 3
    if (
        len(audit["missing_fraction"]) != expected
        or max(audit["missing_fraction"])
        > json.loads((folder / "scene.json").read_text())["max_missing_fraction"]
        or audit["frames"] != expected
        or audit["other_counts"] != {str(i): expected // 3 for i in (1, 2, 3)}
        or audit["min_iou"] < 0.99
        or audit["min_pixels"] < 4000
        or audit["max_gap_m"] > 0.002
    ):
        raise ValueError(name)
    desc = json.loads((folder / (name + ".json")).read_text())
    floor = json.loads((folder / "floor.json").read_text())
    groups = desc["geometry"]
    if set(floor["geometry"]) != {
        k for k, v in groups.items() if v["category"] == "floor"
    }:
        raise ValueError("whitelist")
    with np.load(folder / "faces.npz") as data:
        if not np.array_equal(np.sort(data["source_quad"]), np.arange(report["quads"])):
            raise ValueError("face map")
        semantic = json.loads(
            (SOURCE / report["source"] / "habitat/info_semantic.json").read_text()
        )
        ids = data["object_id"]
        for key in floor["geometry"]:
            off = groups[key]["quad_offset"]
            for i in np.unique(ids[off : off + groups[key]["quads"]]):
                if semantic["id_to_label"][i] != (
                    98 if report.get("support") == "ground rug" else 40
                ):
                    raise ValueError("non-floor semantic")
    write(folder / "acceptance.json", audit)
    shutil.copyfile(preview / (name + ".jpg"), folder / "preview.jpg")
    return dict(
        **audit,
        stations=report["stations"],
        support=report.get("support", "floor"),
        window=bool(json.loads((folder / "fixed_lights.json").read_text())["window"]),
    )


def finalize(root, publish=False):
    preview = PILOT / "preview"
    names = index(root)
    if len(names) != len(ORDER):
        raise ValueError("incomplete conversions")
    results = {}
    sheet = Image.new("RGB", (960, 226 * len(names)))
    for i, name in enumerate(names):
        results[name] = validate(root / name, preview)
        with Image.open(root / name / "preview.jpg") as im:
            sheet.paste(im.crop((0, 452, 960, 678)), (0, i * 226))
    sheet.save(preview / "overview.jpg", quality=95)
    write(PILOT / "summary.json", results)
    write(root / "accepted.json", dict(names=list(results), results=results))
    if publish:
        for name in names:
            for filename in (
                name + ".glb",
                name + ".json",
                "conversion.json",
                "faces.npz",
                "fixed_lights.json",
                "floor.json",
                "sampling_ranges.json",
                "scene.json",
                "acceptance.json",
                "preview.jpg",
            ):
                path = root / name / filename
                if path.is_symlink():
                    raise ValueError(path)
                copy(path, TARGET / name / filename)
        for key in ("accepted.json", "index.json"):
            copy(root / key, TARGET / key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("index", "verify", "publish"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.root.resolve() in [SOURCE, TARGET, ASSETS / "environments/internal_env"]:
        parser.error("Use a local staging directory")
    if args.action == "index":
        index(args.root)
    else:
        finalize(args.root, args.action == "publish")
