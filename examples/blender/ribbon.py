"""Editable single-card control with native Blender mesh animation."""
from pathlib import Path
import json
import math
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hair"))
import ribbon_control as control


def strip(scene, name, q, report):
    points = [p for row in q["rows"] for p in row]
    index = {p["id"]: i for i,p in enumerate(points)}
    faces = [[index[key] for key in tri] for tri in report["triangles"]]
    data = bpy.data.meshes.new(name)
    data.from_pydata([p["position"] for p in points], [], faces)
    data.update()
    uv = data.uv_layers.new(name="UVMap")
    for loop in data.loops:
        i = loop.vertex_index
        uv.data[loop.index].uv = (i % 2, 1.-(i//2)/(len(q["rows"])-1))
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj["request"] = json.dumps(q, allow_nan=False)
    obj["point_ids"] = json.dumps(list(index))
    obj.vertex_groups.new(name="Attached rows").add(list(range(4)), 1., "REPLACE")
    return obj


def key_samples(obj, result):
    keys = json.loads(obj["point_ids"])
    for p in obj.data.vertices:
        p.keyframe_insert(data_path="co", frame=1)
    for frame, sample in enumerate(result["samples"], 2):
        for v, p in zip(obj.data.vertices, sample["particles"], strict=True):
            assert p["id"] == keys[v.index]
            v.co = p["position"]
            v.keyframe_insert(data_path="co", frame=frame)
    obj.data.update()


def verify(scene, obj, report):
    keys = json.loads(obj["point_ids"])
    mesh = obj.data
    assert mesh.animation_data.action and mesh.uv_layers.active
    assert all(obj.vertex_groups["Attached rows"].weight(i) == 1. for i in range(4))
    assert [[keys[i] for i in face.vertices] for face in mesh.polygons] == report["triangles"]
    peak = 0.
    for frame, sample in enumerate(report["samples"], 2):
        scene.frame_set(frame)
        view = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        for vertex, p in zip(view.vertices, sample["particles"], strict=True):
            assert p["id"] == keys[vertex.index]
            peak = max(peak, math.dist(vertex.co, p["position"]))
    if peak > 1e-6:
        raise ValueError("Host readback exceeded one micrometre")
    return peak


def study(library, output):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a clean factory startup background process")
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    sdk = control.Compute(library)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 145, 120
    for i, twist in enumerate((False, True)):
        q = control.request(120, twist)
        report = control.solve(sdk, q)
        obj = strip(scene, ("No twist", "Twist")[i], q, report)
        obj.location.x = (i-0.5)*0.45
        key_samples(obj, report)
    scene.frame_set(1)
    path = directory / "cards.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    observed = {}
    for name in ("No twist", "Twist"):
        obj = bpy.data.objects[name]
        q = json.loads(obj["request"])
        r = control.solve(sdk, q)
        observed[name] = control.validate(q, r)
        observed[name]["native_m"] = verify(scene, obj, r)
    assert observed["Twist"]["twist_deg"] < observed["No twist"]["twist_deg"]
    edited = json.loads(bpy.data.objects["Twist"]["request"])
    edited["twist_compliance"] = None
    assert control.validate(edited, control.solve(sdk, edited))["twist_deg"] == observed["No twist"]["twist_deg"]
    (directory / "reopened.json").write_text(json.dumps(observed, indent=2), encoding="utf-8")
    print(json.dumps(observed))


if __name__ == "__main__":
    study(*sys.argv[sys.argv.index("--")+1:])
