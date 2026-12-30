"""Optional FBX checks for a synthetic panel, run only in fresh batch hosts."""
import json
import math
from pathlib import Path
import sys


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def export_panel(adapter, report):
    from maya import cmds

    require(cmds.about(batch=True), "Expected batch Maya")
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm", time="film")
    cmds.joint(name="jointBase", position=(0, 0, 0))
    cmds.joint(name="jointTip", position=(0, 0, 0))
    panel = cmds.polyPlane(name="samplePanel", subdivisionsX=1, subdivisionsY=1, constructionHistory=False)[0]
    shader = cmds.shadingNode("lambert", asShader=True, name="sheetMat")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
    cmds.connectAttr(shader + ".outColor", group + ".surfaceShader")
    cmds.sets(panel, edit=True, forceElement=group)
    template = report.with_name("template.fbx")
    spec = dict(input=str(template), report=str(report), roots=["jointBase"],
                components={"hinge": panel}, materials={"plate": shader},
                joints={"base": "jointBase", "tip": "jointTip"}, target_faces=16,
                max_mm=0.001, max_uv=1e-6, max_weight=1e-6,
                key_space="frame_zero_delta", end_frame=24, bake_frames=True,
                keys={"jointTip": [(0, [0, 0, 0]), (12, [0, math.degrees(0.57), 0]),
                                   (24, [math.degrees(-0.45), 0, 0])]})
    adapter.save(template, spec)
    for name, materials in (("runtime", []), ("editable", ["plate"])):
        output = report.with_name(name + ".fbx")
        data = adapter.roundtrip(dict(spec, output=str(output), quad_materials=materials))[panel]
        require(bool(data["quads"]) == bool(materials), "Unexpected quad packing")
        require(len(data["sets"]) == 2 and len(data["morphs"]) == 1, "Missing UV set or shape")
        points = data["samples"]
        require(len(points) == 25 and points[0] != points[12] != points[24], "Missing motion")
        require(data["morphs"][0] != points[0], "Missing shape displacement")
        reference = dict(faces=list(data["faces"]), samples=points, weights=data["weights"],
                         morph=data["morphs"][0])
        with output.with_suffix(".json").open("x", encoding="utf-8") as stream:
            json.dump(reference, stream, allow_nan=False)


def ring(vertices):
    row = tuple(vertices)
    start = row.index(min(row))
    return row[start:] + row[:start]


def peak(errors):
    values = list(errors)
    require(values and all(map(math.isfinite, values)), "Missing or non-finite samples")
    return max(values)


def read_panel(path, report):
    import bpy

    require(bpy.app.background, "Expected batch Blender")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    status = bpy.ops.import_scene.fbx(filepath=str(path), use_anim=True, anim_offset=0)
    require(status == {"FINISHED"}, "Could not load the panel")
    obj, = [item for item in scene.objects if item.type == "MESH"]
    mesh = obj.data
    ref = json.loads(path.with_suffix(".json").read_bytes())
    require(len(mesh.vertices) == len(ref["weights"]), "Changed vertex count")
    require(sorted(ring(f.vertices) for f in mesh.polygons) == sorted(map(ring, ref["faces"])),
            "Changed polygon boundaries or winding")
    require([m.name for m in mesh.materials] == ["sheetMat"], "Material mismatch")
    faces = report["object"]["faces"]
    triangles = {ring(t.vertices) for t in mesh.loop_triangles}
    missing = {ring(f["vertices"]) for f in faces} - triangles
    require(len(triangles) == len(faces), "Changed triangle count")
    require(path.stem == "editable" or not missing, "Runtime triangulation changed")

    # Both UV sets are continuous on this synthetic panel.
    surface = report["attributes"]["fields"]["surface"]
    uv = {}
    for face in faces:
        corners = surface["faces"][face["id"]]["corners"]
        for i, corner in zip(face["vertices"], corners):
            require(uv.setdefault(i, corner["uv"]) == corner["uv"], "Unexpected UV seam")
    require(len(mesh.uv_layers) == len(surface["sets"]), "Changed UV set count")
    uv_error = peak(math.dist(layer.data[loop.index].uv, uv[loop.vertex_index][i])
                    for i, layer in enumerate(mesh.uv_layers) for loop in mesh.loops)
    weights = []
    for vertex, expected in zip(mesh.vertices, ref["weights"]):
        actual = {obj.vertex_groups[g.group].name: g.weight for g in vertex.groups}
        for key in actual.keys() | expected.keys():
            weights.append(abs(actual.get(key, 0.) - expected.get(key, 0.)))
    weight_error = peak(weights)
    require(max(uv_error, weight_error) <= 1e-6, "UV or skin weight mismatch")

    def error_mm(reference):
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        vertices = evaluated.data.vertices
        require(len(vertices) == len(reference), "Changed evaluated vertex count")
        # Convert Y-up centimetres to Z-up metres, preserving vertex order.
        return 1000 * peak(math.dist(evaluated.matrix_world @ v.co, (x / 100, -z / 100, y / 100))
                           for v, (x, y, z) in zip(vertices, reference))

    frame_error = 0.
    for frame in range(25):
        scene.frame_set(frame)
        frame_error = max(frame_error, error_mm(ref["samples"][str(frame)]))
    scene.frame_set(0)
    _, shape = mesh.shape_keys.key_blocks
    shape.value = 1.
    bpy.context.view_layer.update()
    morph_error = error_mm(ref["morph"])
    require(max(frame_error, morph_error) <= 0.001, "Animation or morph mismatch")
    print(path.stem, dict(frames=25, max_mm=frame_error, morph_mm=morph_error,
                          max_uv=uv_error, max_weight=weight_error, changed_triangles=len(missing)))


if __name__ == "__main__":
    source = Path(sys.argv[sys.argv.index("--") + 1])
    result = json.loads(source.read_bytes())
    for profile in ("runtime", "editable"):
        read_panel(source.with_name(profile + ".fbx"), result)
