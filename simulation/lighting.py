"""Fixed world-space lighting for the four rooms. Blender 4.5 and 5.3."""

import bpy
from mathutils import Vector

from simulation.paths import INTERNAL, room_configs

PROFILES = room_configs("fixed_lights")


def window_material(m, kind, room):
    nodes = m.node_tree.nodes
    link = m.node_tree.links.new
    bs = nodes.get("Principled BSDF")
    output = nodes.get("Material Output")
    if kind == "emit":
        bs.inputs["Emission Color"].default_value = (1, 0.78, 0.51, 1)
        bs.inputs["Emission Strength"].default_value = 5
        return
    clear = nodes.new("ShaderNodeBsdfTransparent")
    clear.inputs["Color"].default_value = (0.948, 0.970, 0.99, 1)
    mix = nodes.new("ShaderNodeMixShader")
    if kind == "aperture":
        # Synthetic daylight opening in an otherwise sealed Shanghai model.
        xyz = nodes.new("ShaderNodeSeparateXYZ")
        link(nodes.new("ShaderNodeNewGeometry").outputs["Position"], xyz.inputs[0])
        low, high = room["virtual_window_bounds"]
        mask = None
        for k in range(3):
            for op, x in [("GREATER_THAN", low[k]), ("LESS_THAN", high[k])]:
                cmp = nodes.new("ShaderNodeMath")
                cmp.operation = op
                link(xyz.outputs[k], cmp.inputs[0])
                cmp.inputs[1].default_value = x
                if mask is None:
                    mask = cmp.outputs[0]
                else:
                    product = nodes.new("ShaderNodeMath")
                    product.operation = "MULTIPLY"
                    link(mask, product.inputs[0])
                    link(cmp.outputs[0], product.inputs[1])
                    mask = product.outputs[0]
        link(mask, mix.inputs[0])
        link(bs.outputs[0], mix.inputs[1])
        link(clear.outputs[0], mix.inputs[2])
    else:
        link(clear.outputs[0], mix.inputs[1])
        if kind == "glass":
            # Thin-pane Fresnel reflection; direct shadow rays pass through.
            reflection = nodes.new("ShaderNodeBsdfAnisotropic")
            reflection.inputs["Roughness"].default_value = 0.095
            link(reflection.outputs[0], mix.inputs[2])
            fresnel = nodes.new("ShaderNodeFresnel")
            fresnel.inputs["IOR"].default_value = 1.49
            link(fresnel.outputs[0], mix.inputs[0])
        else:
            mix.inputs[0].default_value = 0.28
            link(bs.outputs[0], mix.inputs[2])
    link(mix.outputs[0], output.inputs["Surface"])


def fixture(scene, name, location, direction, energy, width, height, color):
    lamp = bpy.data.lights.new(name, "SUN" if name == "sun" else "AREA")
    lamp.energy = energy
    lamp.color = color
    if name == "sun":
        lamp.angle = 0.068
    else:
        lamp.shape = "RECTANGLE"
        lamp.size = width
        lamp.size_y = height
    obj = bpy.data.objects.new(name, lamp)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


def frame_window(room):
    # Fit the frame in the wall thickness, keeping its inner face behind the plaster.
    (_, y0, z0), (_, y1, z1) = room["virtual_window_bounds"]
    y, z = (y0 + y1) / 2, (z0 + z1) / 2
    trim = bpy.data.materials.new("window trim")
    trim.diffuse_color = (0.052, 0.048, 0.04, 1)
    trim.roughness = 0.39
    trim.metallic = 0.48
    glass = bpy.data.materials.new("thin pane")
    glass.use_nodes = True
    window_material(glass, "glass", room)
    for yy, zz, w, h, depth, material in [
        (y, z, y1 - y0, z1 - z0, 0.006, glass),
        (y, z0, y1 - y0 + 0.07, 0.06, 0.17, trim),
        (y, z1, y1 - y0 + 0.07, 0.06, 0.17, trim),
        *((v, z, 0.048, z1 - z0, 0.15, trim) for v in (y0, y, y1)),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.33, yy, zz))
        obj = bpy.context.object
        obj.dimensions = (depth, w, h)
        obj.data.materials.append(material)


def setup(scene, name, mode):
    room = PROFILES[name]
    if "scan_fill" in room and not room.get("window"):
        mode = "indoor"
    if room["aperture"]:
        frame_window(room)
    if mode != "indoor":
        world = scene.world
        world.use_nodes = True
        nodes = world.node_tree.nodes
        env = nodes.new("ShaderNodeTexEnvironment")
        file = INTERNAL / "city.exr"
        env.image = bpy.data.images.load(str(file))
        background = nodes.get("Background")
        background.inputs["Strength"].default_value = (
            0.35 if "scan_fill" in room else 2.3
        )
        world.node_tree.links.new(env.outputs["Color"], background.inputs["Color"])
        fixture(
            scene,
            "sun",
            (0, 0, 8),
            room["sun_direction"],
            0.65 if "scan_fill" in room else 4.8,
            0,
            0,
            (1, 0.88, 0.71),
        )
        if mode != "sky" and room.get("window"):
            loc, target, w, width, height = room["window"]
            fixture(
                scene,
                "window",
                loc,
                Vector(target) - Vector(loc),
                w,
                width,
                height,
                (0.78, 0.89, 1),
            )
    else:
        scene.world.color = (0, 0, 0)
    if mode in ("fixed", "indoor"):
        for kind, color in [("ceiling", (1, 0.84, 0.66)), ("bedside", (1, 0.61, 0.35))]:
            for x, y, z, w, size in room[kind]:
                fixture(scene, kind, (x, y, z), (0, 0, -1), w, size, size, color)
    scene.view_settings.exposure = room["exposure"]
    return dict(
        name=mode,
        room=name,
        settings=room,
        hdri="city.exr" if mode != "indoor" else None,
        lights=[
            dict(
                name=o.name,
                position=list(o.location),
                power=o.data.energy,
                color=list(o.data.color),
            )
            for o in scene.objects
            if o.type == "LIGHT"
        ],
    )
