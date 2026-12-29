"""Blender 5.2 CPU material controls. Run in a fresh background process."""
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bindings" / "python"))
from dcc_compute import Compute

SAMPLE = "Compute sample"
CAMERA_DISTANCES = (2.0, 4.25, 7.0)


def bake(sdk, preset, amplitude, side=128):
    recipe = sdk.invoke("texture", "preset", {"preset": preset})["report"]
    recipe["height_amplitude_m"] = amplitude
    bake_request = dict(recipe=recipe, width=side, height=side, tile_size=32,
                        reverse_tile_order=False)
    q = dict(schema_version=1, revision="material-control-v1", bake=bake_request)
    response = sdk.invoke("texture", "pixels", q)
    if not response["ok"]:
        raise ValueError(response["message"])
    return q, response["report"]["data"]


def channel_image(name, rgb, space):
    pixels = np.asarray(rgb, dtype=np.float32)
    if pixels.ndim == 1:
        pixels = np.repeat(pixels[:, None], 3, axis=1)
    side = math.isqrt(len(pixels))
    if side * side != len(pixels) or pixels.shape[1] != 3:
        raise ValueError("Expected a square RGB layout")
    image = bpy.data.images.new(name, width=side, height=side, alpha=False, float_buffer=False)
    image.colorspace_settings.name = space
    rgba = np.ones((len(pixels), 4), dtype=np.float32)
    rgba[:, :3] = pixels
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    return image


def material(name, recipe, data):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    mat["recipe"] = json.dumps(recipe, ensure_ascii=True, sort_keys=True)
    mat["payload_digest"] = data["report"]["payload_digest"]
    normals = np.asarray(data["normals"], dtype=np.float32).copy()
    convention = recipe["bake"]["recipe"]["normal_convention"]
    if convention == "direct_x_minus_y":
        normals[:, 1] *= -1
    elif convention != "open_gl_plus_y":
        raise ValueError("Unsupported tangent convention")
    maps = [("Base Color", data["base_color"], "sRGB"),
            ("Roughness", data["roughness"], "Non-Color"),
            ("Normal", 0.5 + 0.5*normals, "Non-Color")]
    if data.get("metallic") is not None:
        maps.append(("Metallic", data["metallic"], "Non-Color"))
    for i, (role, values, space) in enumerate(maps):
        texture = tree.nodes.new("ShaderNodeTexImage")
        texture.name = "Map " + role
        texture.image = channel_image(name + " " + role, values, space)
        texture.location = (-780, 480-i*340)
        output = texture.outputs["Color"]
        if role == "Normal":
            normal = tree.nodes.new("ShaderNodeNormalMap")
            normal.space = "TANGENT"
            normal.uv_map = "UVMap"
            normal.location = (-400, -350)
            tree.links.new(output, normal.inputs["Color"])
            output = normal.outputs["Normal"]
        tree.links.new(output, shader.inputs[role])
    tree.nodes.active = tree.nodes["Map Base Color"]
    mat.use_fake_user = True
    return mat


def add_object(name, data, position):
    ob = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = position
    return ob


def light(name, point, power, size, color):
    lamp = add_object(name, bpy.data.lights.new(name, "AREA"), point)
    lamp.data.shape = "DISK"
    lamp.data.size = size
    lamp.data.energy = power
    lamp.data.color = color
    lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.samples = 24
    scene.cycles.seed = 1744
    scene.cycles.max_bounces = 3
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 6
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0
    scene.render.resolution_x = 576
    scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "ZIP"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (0.06, 0.075, 0.1)
    light("Key", (-2.5, -1.8, 1.25), 420, 1.9, (1., 0.86, 0.69))
    light("Rim", (1., 2.8, 1.65), 260, 1.15, (0.72, 0.87, 1.))
    light("Fill", (2.6, -1., 2.6), 195, 3., (1., 0.96, 0.9))
    cam = add_object("Fixed lens", bpy.data.cameras.new("Camera"), (0,0,0))
    cam.data.lens = 52
    scene.camera = cam
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -0.145))
    ground = bpy.context.object
    ground.name = "Ground"
    matte = bpy.data.materials.new("Charcoal")
    if matte.node_tree is None:
        matte.use_nodes = True
    bsdf = next(n for n in matte.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.017, 0.026, 0.043, 1.)
    bsdf.inputs["Roughness"].default_value = 0.64
    ground.data.materials.append(matte)
    bpy.ops.mesh.primitive_plane_add(size=2.)
    sample = bpy.context.object
    sample.name = SAMPLE
    sample.modifiers.new("Depth", "SOLIDIFY").thickness = 0.14
    edge = sample.modifiers.new("Chamfer", "BEVEL")
    edge.width = 0.028
    edge.segments = 5
    sample.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return sample


def set_view(scene, distance):
    cam = scene.camera
    cam.location = Vector((0.62, -1.53, 1.76)).normalized()*distance
    cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def check_nodes(mat, sdk):
    request = json.loads(mat["recipe"])
    response = sdk.invoke("texture", "pixels", request)
    data = response["report"]["data"]
    assert mat["payload_digest"] == data["report"]["payload_digest"]
    tree = mat.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    roles = ["Base Color", "Roughness", "Normal"]
    if data.get("metallic") is not None:
        roles.append("Metallic")
    for role in roles:
        node = shader.inputs[role].links[0].from_node
        if role == "Normal":
            assert node.type == "NORMAL_MAP" and node.space == "TANGENT"
            node = node.inputs["Color"].links[0].from_node
        assert node.image.packed_file and node.name == "Map " + role
        assert node.image.colorspace_settings.name == ("sRGB" if role == "Base Color" else "Non-Color")
        expected = np.asarray(data[{"Base Color": "base_color", "Roughness": "roughness",
                                    "Metallic": "metallic", "Normal": "normals"}[role]])
        if role == "Normal":
            if data["report"]["normal_convention"] == "direct_x_minus_y":
                expected[:, 1] *= -1
            expected = 0.5 + 0.5*expected
        if expected.ndim == 1:
            expected = np.repeat(expected[:, None], 3, axis=1)
        rgba = np.empty(len(node.image.pixels), dtype=np.float32)
        node.image.pixels.foreach_get(rgba)
        decoded = rgba.reshape(-1, 4)[:, :3]
        error = float(np.max(np.abs(decoded - expected)))
        if error > 0.5 / 255 + 1e-6:
            raise ValueError(f"{role} exceeded byte quantization error: {error}")
    return data


def compare(before, after):
    def pixels(path):
        im = bpy.data.images.load(str(path), check_existing=False)
        values = np.empty(len(im.pixels), dtype=np.float32)
        im.pixels.foreach_get(values)
        bpy.data.images.remove(im)
        return values.reshape(-1, 4)[:, :3].astype(np.float64)

    a, b = pixels(before), pixels(after)
    assert a.shape == b.shape == (576*384, 3)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    diff = np.abs(a - b)
    changed = int(np.count_nonzero(np.max(diff, axis=1) > 0.02))
    if not changed:
        raise ValueError("No measurable response to the normal edit")
    return dict(rgb_rmse=float(np.sqrt(np.mean(diff**2))),
                p95_absolute=float(np.percentile(diff, 95)),
                changed_pixels=changed)


def study(library, output):
    if not bpy.app.background:
        raise RuntimeError("Use a dedicated background Blender process")
    if bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Start with --factory-startup and no opened scene")
    dest = Path(output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sdk = Compute(library)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    plate = studio(scene)
    controls = [("stone_joint_v1", 0.018, 0.06), ("brushed_finish_v1", 0.0005, 0.0015)]
    rows = {}
    for preset, a, b in controls:
        variants = []
        for stage, height in [("start", a), ("edit", b)]:
            request, data = bake(sdk, preset, height)
            variants.append((material(preset + "_" + stage, request, data), data))
        original, changed = [v[1] for v in variants]
        for key in ("base_color", "roughness", "metallic", "ambient_occlusion"):
            assert original.get(key) == changed.get(key)
        assert original["normals"] != changed["normals"]
        for stage, (mat, _) in zip(("start", "edit"), variants):
            plate.data.materials.clear()
            plate.data.materials.append(mat)
            size = json.loads(mat["recipe"])["bake"]["recipe"]["physical_size_m"]
            for i, loop in enumerate(plate.data.loops):
                co = plate.data.vertices[loop.vertex_index].co
                plate.data.uv_layers.active.data[i].uv = ((co.x+1)/size[0], (co.y+1)/size[1])
            plate.data.update()
            for distance in CAMERA_DISTANCES:
                set_view(scene, distance)
                scene.render.filepath = str(dest / f"{preset}-{stage}-{distance}.exr")
                bpy.ops.render.render(write_still=True)
            set_view(scene, CAMERA_DISTANCES[1])
            path = dest / f"{preset}-{stage}.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, compress=True)
        rows[preset] = {
            "start": original["report"]["payload_digest"],
            "edit": changed["report"]["payload_digest"],
            "observations": {str(d): compare(dest / f"{preset}-start-{d}.exr",
                                             dest / f"{preset}-edit-{d}.exr") for d in CAMERA_DISTANCES},
        }
    for preset, _, _ in controls:
        for stage in ("start", "edit"):
            bpy.ops.wm.open_mainfile(filepath=str(dest / f"{preset}-{stage}.blend"),
                                     load_ui=False, use_scripts=False)
            obj = bpy.data.objects[SAMPLE]
            data = check_nodes(obj.active_material, sdk)
            assert data["report"]["payload_digest"] == rows[preset][stage]
            assert abs(bpy.context.scene.camera.location.length - CAMERA_DISTANCES[1]) < 1e-5
            assert sorted(o.data.energy for o in bpy.context.scene.objects if o.type == "LIGHT") == [195., 260., 420.]
            repeat = 2 / data["report"]["physical_size_m"][0]
            assert max(uv.uv.x for uv in obj.data.uv_layers.active.data) == repeat
    (dest / "measurements.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    study(*sys.argv[sys.argv.index("--")+1:])
