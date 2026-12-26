from scripts.check_meshes import audit, parts, Asset
from simulation.paths import room_configs
from pathlib import Path
import json

root = Path("tmp/spp_compare")
result = {}
for name in room_configs():
    room = None
    for path in sorted(root.glob("**/metadata/" + name + ".jsonl")):
        if path.relative_to(root).parts[0] not in ("source", "ego_checks"):
            continue
        row = json.loads(path.read_text())
        if room is None:
            room = parts(Asset(name, decode=lambda data: None), row["T_W_scene"])
        key = str(path.relative_to(root))
        result[key] = audit(room, row)
        print(key, len(result[key]), result[key][:2], flush=True)
(root / "mesh_audit.json").write_text(json.dumps(result, indent=2))
if len(result) != 9 or any(result.values()):
    raise ValueError("Incomplete or intersecting samples")
