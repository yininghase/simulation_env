"""Runs inside a Python environment with Blender 4.5 or 5.3 bpy."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from simulation import lighting
from simulation.assets import Asset
from simulation.paths import INTERNAL

ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads((INTERNAL / "lighting.json").read_text())
OFFSETS = {"room_714": 0, "floor25_160430": 3, "floor25_160834": 1, "shanghai_2105": 4}


def camera(scene, row):
    from cycles.osl import update_internal_script

    c = bpy.data.cameras.new("OMNI")
    c.type = "CUSTOM"
    c.custom_mode = "INTERNAL"
    text = bpy.data.texts.new("omni.osl")
    cal = row["camera"]
    params = {k.upper(): v for k, v in cal["intrinsic"]["parameters"].items()}
    params.update(
        zip(["K1", "K2", "K3", "K4", "P1", "P2"], cal["distortion"]["coeffs"])
    )
    params.update(zip(["WIDTH", "HEIGHT"], cal["resolution"]))
    code = (ROOT / "simulation/omni.osl").read_text()
    for k, v in params.items():
        code = re.sub(r"\b" + k + r"\b", "(" + str(float(v)) + ")", code)
    text.write(code)
    ok, oso, bytecode, digest = update_internal_script(print, text)
    if not ok:
        raise RuntimeError("OSL compilation failed")
    c.custom_bytecode = bytecode
    c.custom_bytecode_hash = digest
    Path(oso).unlink()
    obj = bpy.data.objects.new("camera", c)
    scene.collection.objects.link(obj)
    obj.matrix_world = Matrix(np.array(row["T_W_C"]) @ np.diag([1, -1, -1, 1]))
    scene.camera = obj


def material(color, texture, robot):
    m = bpy.data.materials.new("surface")
    m.use_nodes = True
    nodes = m.node_tree.nodes
    bs = nodes.get("Principled BSDF")
    rgb = color.astype(float)
    rough, metal = 0.74, 0
    if robot:
        rgb = np.power(rgb, 2.2) * 0.76
        if color[0] - color[2] > 0.4:
            rgb = np.array([0.8, 0.48, 0.007])
        rough = 0.34
        if rgb.max() < 0.12:
            rough, metal = 0.55, 0.18
        elif rgb.max() < 0.55:
            rough, metal = 0.37, 0.55
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if texture:
        node = nodes.new("ShaderNodeTexImage")
        node.image = texture
        m.node_tree.links.new(node.outputs["Color"], bs.inputs["Base Color"])
    if robot:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 440
        noise.inputs["Detail"].default_value = 2
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.11
        bump.inputs["Distance"].default_value = 0.00012
        m.node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        m.node_tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return m


def add(scene, asset, pose, label, mode, cache=None, slot=0):
    materials = {}
    for part, (name, v, f, color, tex, uv) in enumerate(asset.parts):
        if label == 1 and asset.head_shell(name):
            continue
        if cache is not None:
            cache_key = (asset.name, slot, part)
            if cache_key in cache:
                obj, indices = cache[cache_key]
                # Keep the same vertex coordinate system for procedural textures.
                obj.data.vertices.foreach_set("co", v[indices].ravel())
                obj.data.update()
                obj.matrix_world = Matrix(pose)
                obj.pass_index = label
                scene.collection.objects.link(obj)
                continue
        mesh = bpy.data.meshes.new(name)
        if label:
            # Weld identical positions to smooth machined surfaces without altering geometry.
            _, indices, inverse = np.unique(
                v.view("V12").ravel(), return_index=True, return_inverse=True
            )
            v = v[indices]
            f = inverse[f].astype("i")
        mesh.vertices.add(len(v))
        mesh.vertices.foreach_set("co", np.ascontiguousarray(v).ravel())
        mesh.loops.add(f.size)
        mesh.loops.foreach_set("vertex_index", f.ravel())
        mesh.polygons.add(len(f))
        mesh.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i"))
        mesh.update()
        if label:
            mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
            mesh.set_sharp_from_angle(angle=0.53)
        if uv is not None:
            coords = uv[f.ravel()].copy()
            coords[:, 1] = 1 - coords[:, 1]
            mesh.uv_layers.new().data.foreach_set("uv", coords.ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.matrix_world = Matrix(pose)
        obj.pass_index = label
        room = lighting.PROFILES.get(asset.name)
        kind = None
        if room and mode in ("fixed", "indoor", "sky", "day"):
            index = int(name.split("_")[-1])
            kind = next(
                (
                    k
                    for k in ("glass", "diffuser", "aperture", "emit")
                    if index in room[k]
                ),
                None,
            )
            if kind == "emit" and mode in ("sky", "day"):
                kind = None
        key = (tuple(color), tex, kind)
        if key not in materials:
            materials[key] = material(color, tex, label)
            if kind:
                lighting.window_material(materials[key], kind, room)
            elif room and tex and "scan_fill" in room:
                tree = materials[key].node_tree
                texture = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
                bs = tree.nodes["Principled BSDF"]
                tree.links.new(texture.outputs["Color"], bs.inputs["Emission Color"])
                bs.inputs["Emission Strength"].default_value = room["scan_fill"]
                bs.inputs["Specular IOR Level"].default_value = 0.12
            elif room and tex and mode in ("fixed", "indoor", "sky", "day"):
                tree = materials[key].node_tree
                texture = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
                bump = tree.nodes.new("ShaderNodeBump")
                bump.inputs["Strength"].default_value = 0.18
                bump.inputs["Distance"].default_value = 0.0018
                tree.links.new(texture.outputs["Color"], bump.inputs["Height"])
                tree.links.new(
                    bump.outputs["Normal"],
                    tree.nodes["Principled BSDF"].inputs["Normal"],
                )
        mesh.materials.append(materials[key])
        if cache is not None:
            cache[cache_key] = (obj, indices)


def area(scene, location, target, power, size, color):
    data = bpy.data.lights.new("area", "AREA")
    data.energy = power
    data.size = size
    data.color = color
    obj = bpy.data.objects.new("area", data)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (
        (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    )


def add_robots(scene, row, mode, cache):
    slots = {}
    for r in row["robots"]:
        model = r["model"]
        slot = slots.get(model, 0)
        slots[model] = slot + 1
        add(scene, Asset.from_record(r), r["T_W_base"], r["label"], mode, cache, slot)


def vary_lights(scene, row, base):
    import copy

    profile = copy.deepcopy(base)
    if "light_seed" in row:
        rng = np.random.default_rng(row["light_seed"])
        gain = rng.uniform(0.84, 1.16)
        warmth = rng.uniform(-0.07, 0.07)
        for lamp in profile["lights"]:
            obj = scene.objects[lamp["name"]].data
            obj.energy = lamp["power"] * gain * rng.uniform(0.93, 1.07)
            obj.color = np.clip(
                np.array(lamp["color"]) * [1 + warmth, 1, 1 - warmth], 0, 1
            )
            lamp.update(power=obj.energy, color=list(obj.color))
    return profile


def render(row, args, path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    if args.device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        devices = prefs.get_devices_for_type("OPTIX")
        if any(
            d.type == "OPTIX" and getattr(d, "meets_driver_requirement", True)
            for d in devices
        ):
            prefs.compute_device_type = "OPTIX"
            for dev in prefs.devices:
                dev.use = dev.type == "OPTIX"
            scene.cycles.device = "GPU"
            import _cycles

            if not _cycles.set_device_override("OPTIX"):
                raise RuntimeError("OptiX device override failed")
        elif args.device == "OPTIX":
            raise RuntimeError("No usable OptiX device exposed to Blender")
    print("Cycles device:", scene.cycles.device, flush=True)
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.14
    scene.cycles.adaptive_min_samples = 5
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = False
    scene.cycles.sample_clamp_indirect = 4
    scene.render.threads_mode = "FIXED"
    scene.render.threads = args.threads
    scene.render.resolution_x, scene.render.resolution_y = row["camera"]["resolution"]
    scene.render.resolution_percentage = args.scale
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.dither_intensity = 0
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("sky")
    scene.world.color = (0.32, 0.38, 0.47) if args.lighting != "areas" else (0, 0, 0)
    camera(scene, row)
    path.mkdir(parents=True, exist_ok=True)
    scene.view_layers[0].use_pass_object_index = True
    scene.view_settings.exposure = -1.85
    with tempfile.TemporaryDirectory() as tmp:

        def decode(raw):
            p = Path(tmp) / f"{len(bpy.data.images)}.png"
            p.write_bytes(raw)
            return bpy.data.images.load(str(p))

        add(
            scene,
            Asset(row["scene"], decode=decode),
            row["T_W_scene"],
            0,
            args.lighting,
        )
        add_robots(scene, row, args.lighting, getattr(args, "mesh_cache", None))
        if args.lighting in ("fixed", "indoor", "sky", "day"):
            profile = lighting.setup(scene, row["scene"], args.lighting)
            center = None
        else:
            center = np.mean([np.array(r["T_W_base"])[:2, 3] for r in row["robots"]], 0)
            x, y = center
            profile = PROFILES[
                (int(row["id"]) + OFFSETS.get(row["scene"], 0)) % len(PROFILES)
            ]
            for dx, dy, z, power, size, color in (
                profile["lights"] if args.lighting != "world" else []
            ):
                area(scene, (x + dx, y + dy, z), (x, y, 0.8), power, size, color)
            scene.view_settings.exposure = profile["exposure"]
        if getattr(args, "persistent", False):
            scene.render.use_persistent_data = True
            scene.render.image_settings.compression = 5
        save_frame(scene, path, args, vary_lights(scene, row, profile), center)
        return scene, profile


def save_frame(scene, path, args, profile, center=None):
    path.mkdir(parents=True, exist_ok=True)

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    (path / "light.json").write_text(
        json.dumps(
            dict(
                device=scene.cycles.device,
                blender=bpy.app.version_string,
                lighting=args.lighting,
                world_rgb=list(scene.world.color),
                profile=profile,
                center_xy=center.tolist() if center is not None else None,
                samples=args.samples,
                scale=args.scale,
            )
        )
    )
    scene.render.filepath = str(path / "rgb.png")
    bpy.ops.render.render(write_still=True)
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "NONE"
    bpy.data.images["Render Result"].save_render(str(path / "pass.exr"), scene=scene)
    if getattr(args, "defer_index", False):
        return
    from simulation.index_pass import read_ids

    ids = read_ids(path / "pass.exr")
    np.save(path / "ids.npy", ids)
    (path / "pass.exr").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "outputs/poses/robot")
    p.add_argument("--work", type=Path, default=ROOT / "outputs/realism/raw")
    p.add_argument("--scene", default="room_714")
    p.add_argument("--id", default="000000")
    p.add_argument("--scale", type=int, default=100)
    p.add_argument(
        "--device",
        choices=["AUTO", "CPU", "OPTIX"],
        default=os.environ.get("CYCLES_DEVICE", "AUTO"),
    )
    p.add_argument(
        "--lighting",
        choices=["all", "areas", "world", "fixed", "indoor", "sky", "day"],
        default="all",
    )
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--threads", type=int, default=18)
    args = p.parse_args()
    rows = map(
        json.loads,
        (args.source / "metadata" / f"{args.scene}.jsonl").read_text().splitlines(),
    )
    row = next(r for r in rows if r["id"] == args.id)
    render(row, args, (args.work / args.scene / args.id).resolve())
