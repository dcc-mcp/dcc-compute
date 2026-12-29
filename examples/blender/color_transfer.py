"""Bake the attribute-transfer control on a disposable copy in Blender 5.2."""
from pathlib import Path
import hashlib
import json
import sys

import bmesh
import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bindings" / "python"))
from dcc_compute import Compute

SIDE = 129
BORDER = 4
REVISION = "linear-paint-v1"
LOW = "Two-triangle plate"
SOURCE = "Reference colors"
PAINT = "Authored linear paint"


def invoke(sdk, domain, name, args):
    response = sdk.invoke(domain, name, args)
    if not response["ok"]:
        raise ValueError(response["message"])
    return response["report"]


def mesh(name, vertices, triangles):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], triangles)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def colors(obj, values):
    data = obj.data
    layer = data.color_attributes.new(name=PAINT, type="FLOAT_COLOR", domain="POINT")
    for v, rgb in zip(layer.data, values, strict=True):
        v.color = (*rgb, 1.)
    data.update()


def source():
    xs = (-0.023, 0.163, 0.34, 0.66, 0.87, 1.023)
    ys = (-0.043, 0.15, 0.31, 0.68, 0.85, 1.047)
    vertices, paint, triangles = [], [], []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            vertices.append((x, y, 0.))
            c = (x - xs[0]) / (xs[-1] - xs[0])
            if i <= 1 and j >= 4:
                rgb = (1., 0., 0.)
            elif i >= 4 and j <= 1:
                rgb = (0., 1., 0.)
            else:
                rgb = (c, c, c)
            paint.append(rgb)
            if i and j:
                n = len(vertices) - 1
                triangles.extend([(n-7, n-6, n), (n-7, n, n-1)])
    obj = mesh(SOURCE, vertices, triangles)
    obj["revision"] = REVISION
    colors(obj, paint)
    return obj


def low_plate():
    obj = mesh(LOW, [(0,0,0), (1,0,0), (1,1,0), (0,1,0)],
               [(0,1,2), (0,2,3)])
    data = obj.data
    uv = data.uv_layers.new(name="UVMap")
    for loop in data.loops:
        co = data.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = [(BORDER + f*(SIDE-2*BORDER))/SIDE for f in co[:2]]
    data.update()
    return obj


def subdivide_copy(low):
    tmp = low.copy()
    tmp.data = low.data.copy()
    tmp.name = "Disposable bake target"
    bpy.context.collection.objects.link(tmp)
    bm = bmesh.new()
    try:
        bm.from_mesh(tmp.data)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=15, use_grid_fill=True)
        bm.to_mesh(tmp.data)
    finally:
        bm.free()
    tmp.data.update()
    return tmp


def source_faces(src):
    data = src.data
    layer = data.color_attributes[PAINT]
    return [dict(source=dict(object_id=SOURCE, face_id=str(f.index), material_id=PAINT,
                             vertices=[list(data.vertices[i].co) for i in f.vertices]),
                 linear_base_color=[list(layer.data[i].color[:3]) for i in f.vertices])
            for f in data.polygons]


def transfer(sdk, src, dst):
    queries = [dict(id=str(v.index), position=list(v.co), material_id=PAINT,
                    max_distance_m=1e-5) for v in dst.data.vertices]
    request = dict(schema_version=1, revision=src["revision"], unit="meters",
                   tolerance_m=1e-9, channels=dict(base_color_id=PAINT),
                   faces=source_faces(src), queries=queries, protected_query_ids=[])
    report = invoke(sdk, "mesh", "transfer", request)
    if report["proposed"] != len(queries):
        raise ValueError([(r["hit"]["id"], r["status"]) for r in report["rows"]
                          if not r["proposal"]][:20])
    rgb = {int(row["hit"]["id"]): row["proposal"]["linear_base_color"] for row in report["rows"]}
    colors(dst, [rgb[v.index] for v in dst.data.vertices])
    (mid,) = [v.index for v in dst.data.vertices if tuple(v.co) == (0.5, 0.5, 0.)]
    assert np.max(np.abs(np.asarray(rgb[mid])-0.5)) <= 1e-7
    return dict(samples=report["proposed"], linear=rgb[mid], source_faces=report["indexed_faces"])


def nodes(name):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat, mat.node_tree


def select(obj):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def bake(tmp):
    mat, tree = nodes("Unlit corner transfer")
    tree.nodes.clear()
    attr = tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = PAINT
    emission = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(attr.outputs["Color"], emission.inputs["Color"])
    tree.links.new(emission.outputs[0], output.inputs["Surface"])
    image = bpy.data.images.new("Baked sRGB", SIDE, SIDE, alpha=False, float_buffer=False)
    image.colorspace_settings.name = "sRGB"
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    tree.nodes.active = target
    tmp.data.materials.append(mat)
    select(tmp)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.bake.target = "IMAGE_TEXTURES"
    scene.render.bake.use_selected_to_active = False
    if "FINISHED" not in bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True):
        raise RuntimeError("Material bake failed")
    return image


def pixels(image):
    rgba = np.empty(4 * SIDE * SIDE, dtype=np.float32)
    image.pixels.foreach_get(rgba)
    return np.rint(255*rgba).astype(np.uint8).reshape(SIDE, SIDE, 4)


def topology(obj):
    data = obj.data
    return [([int(i) for i in f.vertices],
             [list(data.uv_layers.active.data[j].uv) for j in f.loop_indices])
            for f in data.polygons]


def pad(sdk, image, low):
    before = pixels(image)
    triangles = [dict(face_id=str(i), chart_id="plate", material_id=PAINT,
                      tile_id=1001, uv=coords) for i, (_, coords) in enumerate(topology(low))]
    args = dict(schema_version=1, revision=REVISION, tile_id=1001, width=SIDE, height=SIDE,
                radius_px=BORDER, triangles=triangles, rgba=before.ravel().tolist())
    report = invoke(sdk, "texture", "atlas-pad", args)
    after = np.asarray(report["rgba"], dtype=np.uint8).reshape(before.shape)
    core = np.s_[BORDER:-BORDER, BORDER:-BORDER]
    assert len(report["filled"]) > 0 and np.array_equal(before[core], after[core])
    image.pixels.foreach_set((after.astype(np.float32) / 255.).ravel())
    image.update()
    image.pack()
    return len(report["filled"])


def bind(low, image):
    mat, tree = nodes("Plate base color")
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.location = (-480, 250)
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    low.data.materials.append(mat)
    return mat


def read_bound(obj):
    tree = obj.active_material.node_tree
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    sampler = bsdf.inputs["Base Color"].links[0].from_node
    assert sampler.type == "TEX_IMAGE" and sampler.image.colorspace_settings.name == "sRGB"
    return sampler.image


def signature(obj):
    return sorted((tuple(round(x, 6) for x in obj.data.vertices[l.vertex_index].co),
                   tuple(round(x, 6) for x in obj.data.uv_layers.active.data[l.index].uv))
                  for l in obj.data.loops)


def run(library, output):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a new factory startup background process")
    dest = Path(output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sdk = Compute(library)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = source()
    low = low_plate()
    original = source_faces(src)
    layout = topology(low)
    points = signature(low)
    src.hide_render = True
    src.hide_set(True)
    low.hide_render = True
    tmp = subdivide_copy(low)
    tmp.hide_render = False
    result = transfer(sdk, src, tmp)
    image = bake(tmp)
    bpy.data.objects.remove(tmp, do_unlink=True)
    low.hide_render = False
    assert source_faces(src) == original and topology(low) == layout
    result["filled"] = pad(sdk, image, low)
    rgb = pixels(image)[..., :3].copy()
    result["probes"] = [rgb[y, x].tolist() for x, y in [(64,64), (10,118), (118,10)]]
    print("Bake probes", result)
    assert result["probes"] == [[188]*3, [255,0,0], [0,255,0]]
    result["rgb_sha256_top_first"] = hashlib.sha256(rgb[::-1].tobytes()).hexdigest()
    bind(low, image)
    select(low)
    blend, glb = dest / "plate.blend", dest / "plate.glb"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    low = bpy.data.objects[LOW]
    assert topology(low) == layout and signature(low) == points
    assert source_faces(bpy.data.objects[SOURCE]) == original
    assert read_bound(low).packed_file and np.array_equal(pixels(read_bound(low))[..., :3], rgb)
    select(low)
    bpy.ops.export_scene.gltf(filepath=str(glb), use_selection=True, export_format="GLB",
                              export_texcoords=True, export_image_format="AUTO")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb), merge_vertices=False)
    (reloaded,) = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    assert len(reloaded.data.polygons) == 2 and len(reloaded.data.vertices) == 4
    assert signature(reloaded) == points
    assert np.array_equal(pixels(read_bound(reloaded))[..., :3], rgb)
    (dest / "observations.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run(*sys.argv[sys.argv.index("--")+1:])
