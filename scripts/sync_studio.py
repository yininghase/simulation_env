"""Fetch published Sim Studio templates in an isolated, short-lived session."""

import json
from urllib.parse import quote

import requests

from simulation.paths import DEMO, model_path, room_configs

URL = "http://10.1.64.78:8792/api/sim/v1/"


def sync():
    DEMO.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:

        def api(route, data=None):
            r = s.request(
                "GET" if data is None else "POST", URL + route, json=data, timeout=90
            )
            r.raise_for_status()
            return r

        sid = api("sessions", {}).json()["sid"]
        s.headers["X-Sim-Session"] = sid
        try:

            def get(item):
                ref = {
                    k: item[k]
                    for k in ("kind", "release_id", "revision_id", "manifest_sha256")
                }
                return api("exchange/materialize", ref).json()

            scenes = room_configs()
            found = set()
            for item in api("exchange/library?kind=scene").json()["items"]:
                name = item["asset_id"]
                if name not in scenes:
                    continue
                (obj,) = get(item)["scene"]["objects"]
                ref = model_path(name).with_suffix(".json")
                if obj != json.loads(ref.read_text()):
                    raise ValueError("Scene has changed: " + name)
                found.add(name)
            if missing := scenes.keys() - found:
                raise ValueError(f"Missing scenes {missing}")
            tracks = api("exchange/library?kind=trajectory").json()["items"]
            clip = get(next(t for t in tracks if t["asset_id"] == "demo-v5-arms"))[
                "clips"
            ][0]["clip"]
            if (
                clip["target"] != "MZ2501_V2.0"
                or clip["format"] != "sim-studio.v5.arms/1"
            ):
                raise ValueError("unexpected recording")
            model = next(
                r
                for r in api("atlas/catalog").json()["rows"]
                if r["modelId"] == clip["target"]
                and not r["configurationId"]
                and r["source"] == "shared"
            )
            meta = api("atlas/import", model).json()["meta"]
            if meta["file"] != "atlas/models/" + clip["asset"] + "/robot.urdf":
                raise ValueError("Track and model revision differ")
            glb = api("models/" + quote(meta["file"], safe="")).content
            if glb[:4] != b"glTF":
                raise ValueError("Invalid model")
            model_path(clip["target"]).write_bytes(glb)
            model_path(clip["target"]).with_suffix(".json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2)
            )
            DEMO.write_text(json.dumps(clip, ensure_ascii=False))
            print(len(glb), len(clip["frames"]), meta["modelId"], clip["action"])
        finally:
            s.delete(URL + "sessions/" + sid, timeout=15).raise_for_status()


if __name__ == "__main__":
    sync()
