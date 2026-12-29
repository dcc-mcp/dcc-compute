"""Compare the two weight baselines on the verified concave shell fixture."""
import copy
import json
import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skin_readback as host


def fixture():
    return json.loads((host.REPO / "examples" / "rig" / "bind-shell.json").read_bytes())


def make_object(scene, request, name, x):
    geometry = request["object"]
    data = bpy.data.meshes.new(name)
    data.from_pydata([v["position"] for v in geometry["vertices"]], [],
                     [f["vertices"] for f in geometry["faces"]])
    data.update()
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location.x = x
    obj["vertex_ids"] = json.dumps([v["id"] for v in geometry["vertices"]])
    obj["face_ids"] = json.dumps([f["id"] for f in geometry["faces"]])
    return obj


def bind(scene, obj, result, method):
    if result["status"] != "inside_closed_shell" or not result["weights"]:
        raise ValueError("A whole-skeleton pass is required")
    if method not in {"distance", "diffused"} or obj.modifiers or obj.vertex_groups:
        raise ValueError("Select a known method on a fresh fixture")
    vertex_ids = json.loads(obj["vertex_ids"])
    assert vertex_ids == [w["vertex_id"] for w in result["weights"]]
    bones = bpy.data.armatures.new(method)
    rig = bpy.data.objects.new(method + " rig", bones)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.update()
    rig.matrix_world = obj.matrix_world.copy()
    for other in bpy.context.selected_objects:
        other.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        created = {}
        for j in result["joints"]:
            bone = bones.edit_bones.new(j["id"])
            if j["parent"] is None:
                x, y, z = j["position"]
                bone.head = (x, y, z-0.1)
            else:
                bone.parent = created[j["parent"]]
                bone.head = bone.parent.tail
                bone.use_connect = True
            bone.tail = j["position"]
            created[j["id"]] = bone
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    groups = [obj.vertex_groups.new(name=j["id"]) for j in result["joints"]]
    for i, row in enumerate(result["weights"]):
        for group, weight in zip(groups, row[method], strict=True):
            group.add([i], weight, "REPLACE")
    obj.modifiers.new("Verified skin", "ARMATURE").object = rig
    obj["method"] = method
    rig.show_in_front = True
    rig.pose.bones["north"].rotation_mode = "XYZ"
    return rig


def verify(sdk, scene, obj, rig, report, frames):
    method = obj["method"]
    for i, row in enumerate(report["weights"]):
        for j, w in zip(report["joints"], row[method], strict=True):
            assert abs(obj.vertex_groups[j["id"]].weight(i) - w) < 1e-6
    scene.frame_set(1)
    rest = host.rest_request(rig, obj, "meters", report["revision"])
    result = []
    for f in frames:
        request = host.observe(scene, rig, obj, rest, f, "angle-" + str(f))
        row, _ = host.verify(sdk, request)
        displacement = max(math.dist(v["position"], t["position"])
                           for v, t in zip(rest["vertices"], request["observed"], strict=True))
        result.append(dict(frame=f, max_m=row["max_m"], travel_m=displacement))
    assert result[0]["travel_m"] < 1e-6 and result[-1]["travel_m"] > 0.1
    return result


def run(library, directory):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a fresh factory startup background instance")
    dest = Path(directory).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sdk = host.Compute(library)
    data = fixture()
    bad = copy.deepcopy(data)
    bad["joints"][2]["parent"] = "east"
    blocked = sdk.invoke("rig", "bind-shell", bad)["report"]
    assert not blocked["weights"] and all(v["status"] == "inside" for v in blocked["endpoints"])
    report = sdk.invoke("rig", "bind-shell", data)["report"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 31
    for method, x in [("distance", -5.), ("diffused", 0.)]:
        obj = make_object(scene, data, method, x)
        rig = bind(scene, obj, report, method)
        bone = rig.pose.bones["north"]
        for frame, degrees in [(1, 0.), (16, 15.), (31, -20.)]:
            bone.rotation_euler.z = math.radians(degrees)
            bone.keyframe_insert(data_path="rotation_euler", frame=frame)
    path = dest / "bound.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    output = {}
    for method in ("distance", "diffused"):
        obj = bpy.data.objects[method]
        assert json.loads(obj["face_ids"]) == [f["id"] for f in data["object"]["faces"]]
        output[method] = verify(sdk, bpy.context.scene, obj, obj.modifiers[0].object,
                                report, (1, 16, 31))
    (dest / "measurements.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    run(*sys.argv[sys.argv.index("--")+1:])
