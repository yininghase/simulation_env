"""Archive missing Atlas robots only. Preserve existing files and exclude wearables."""

import json
import struct
from urllib.parse import quote

import requests

from scripts.sync_studio import URL
from simulation.paths import robot_path


def check_glb(data):
    if struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Invalid GLB header")
    size = struct.unpack_from("<I", data, 12)[0]
    if not json.loads(data[20 : 20 + size]).get("meshes"):
        raise ValueError("Empty mesh")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as out:
            out.write(data)
    if path.read_bytes() != data:
        raise FileExistsError(path)


def sync():
    with requests.Session() as s:

        def api(route, data=None):
            response = s.request(
                "GET" if data is None else "POST", URL + route, json=data, timeout=180
            )
            response.raise_for_status()
            return response

        sid = api("sessions", {}).json()["sid"]
        s.headers["X-Sim-Session"] = sid
        try:
            catalog = api("atlas/catalog").json()
            if catalog["offline"]:
                raise RuntimeError("Atlas offline")
            rows = [
                r
                for r in catalog["rows"]
                if r["source"] == "shared"
                and not r.get("wearable")
                and r["modelId"].startswith("MZ")
            ]
            errors = []
            for row in sorted(rows, key=lambda r: bool(r["configurationId"])):
                path = robot_path(row["modelId"], row["configurationId"])
                desc = path.with_suffix(".json")
                try:
                    meta = (
                        json.loads(desc.read_text())
                        if desc.exists()
                        else api("atlas/import", row).json()["meta"]
                    )
                    for key in (
                        "modelId",
                        "configurationId",
                        "version",
                        "snapshotSHA256",
                        "referenceOnly",
                        "meshProfile",
                        "urdfPath",
                    ):
                        if meta.get(key) != row.get(key):
                            raise ValueError((key, meta.get(key), row.get(key)))
                    if not meta["file"].startswith("atlas/models/"):
                        raise ValueError(meta["file"])
                    if path.exists() and desc.exists():
                        check_glb(path.read_bytes())
                        print("verified", path.stem, flush=True)
                        continue
                    data = api("models/" + quote(meta["file"], safe="")).content
                    check_glb(data)
                    save(path, data)
                    if not desc.exists():
                        save(
                            desc,
                            json.dumps(meta, ensure_ascii=False, indent=2).encode(),
                        )
                    print("added", path.stem, len(data), flush=True)
                except Exception as exc:
                    print("failed", path.stem, str(exc)[:220], flush=True)
                    errors.append(path.stem)
            if errors:
                raise RuntimeError(errors)
            print("Verified", len(rows), "entries")
        finally:
            s.delete(URL + "sessions/" + sid, timeout=20).raise_for_status()


if __name__ == "__main__":
    sync()
