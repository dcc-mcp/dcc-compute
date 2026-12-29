"""Reopen and audit existing glTF skins with Blender 5.2 in background mode."""
import hashlib
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bindings" / "python"))
from dcc_compute import Compute

# See docs/skin-readback.md for source revision, attributions and units.
SAMPLES = {
    "Fox": ("d97044e701822bac5a62696459b27d7b375aada5de8574ed4362edbba94771f7",
            "centimeters", 1728, 24, "Survey", 0, 82),
    "CesiumMan": ("b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9",
                  "meters", 3273, 19, "Anim_0", 1, 48),
}


def objects(scene):
    (rig,) = (o for o in scene.objects if o.type == "ARMATURE")
    (mesh,) = (o for o in scene.objects if o.type == "MESH" and o.vertex_groups)
    (modifier,) = mesh.modifiers
    if (modifier.type != "ARMATURE" or modifier.object != rig
            or modifier.use_deform_preserve_volume or not modifier.use_vertex_groups
            or modifier.use_bone_envelopes or modifier.vertex_group or mesh.data.shape_keys):
        raise ValueError("Expected a single linear armature with unmasked vertex groups")
    return rig, mesh


def matrix(world):
    mat = np.asarray(world, dtype=np.float64)
    if not np.array_equal(mat[3], [0., 0., 0., 1.]):
        raise ValueError("Expected an affine matrix")
    return mat[:3].tolist()


def point(mesh, vertex):
    return dict(id=str(vertex.index), position=list(mesh.matrix_world @ vertex.co))


def rest_request(rig, mesh, unit, revision):
    joints = []
    for bone in sorted(rig.data.bones, key=lambda b: (len(b.parent_recursive), b.name)):
        if not bone.use_deform:
            raise ValueError("Expected deform bones")
        world = np.array(rig.matrix_world @ bone.matrix_local, dtype=np.float64)
        joints.append(dict(id=bone.name, parent=bone.parent.name if bone.parent else None,
                           bind=matrix(world), inverse_bind=matrix(np.linalg.inv(world))))
    vertices = []
    for v in mesh.data.vertices:
        influences = [dict(joint_id=mesh.vertex_groups[g.group].name, weight=float(g.weight))
                      for g in v.groups if g.weight > 0]
        vertices.append(dict(**point(mesh, v), influences=influences))
    return dict(schema_version=1, revision=revision, unit=unit, object_id=mesh.name,
                tolerance_m=1e-6, joints=joints, vertices=vertices)


def observe(scene, rig, mesh, rest, frame, pose_id):
    scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh.evaluated_get(graph)
    armature = rig.evaluated_get(graph)
    world = [dict(joint_id=b.name, world=matrix(armature.matrix_world @ b.matrix))
             for b in armature.pose.bones]
    observed = [point(evaluated, v) for v in evaluated.data.vertices]
    return dict(**rest, pose_id=pose_id, time_s=frame*scene.render.fps_base/scene.render.fps,
                posed_joints=world, observed=observed)


def verify(sdk, request):
    start = time.perf_counter()
    response = sdk.invoke("rig", "verify-skin", request)
    elapsed_ms = 1000 * (time.perf_counter() - start)
    if not response["ok"]:
        raise ValueError(response["message"])
    r = response["report"]
    if not r["within_tolerance"]:
        raise ValueError((r["pose_id"], r["max_m"], r["worst_vertex_id"]))
    del r["residuals"]
    return r, elapsed_ms


def check_sample(sdk, model, source_dir, output):
    digest, unit, n, k, action, start, end = SAMPLES[model]
    path = source_dir / (model + ".glb")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected source bytes for " + model)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = start, end
    scene.frame_set(start)
    rig, mesh = objects(scene)
    assert len(mesh.data.vertices) == n and len(rig.data.bones) == k
    assert rig.animation_data.action.name == action
    rest = rest_request(rig, mesh, unit, digest)
    original = observe(scene, rig, mesh, rest, start, action + str(start))
    before, _ = verify(sdk, original)
    output_path = output / (model + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(output_path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    scene.frame_set(start)
    rig, mesh = objects(scene)
    assert rig.animation_data.action.name == action
    assert rest == rest_request(rig, mesh, unit, digest)
    rig.data.pose_position = "REST"
    base = observe(scene, rig, mesh, rest, start, "rest")
    rest_result, _ = verify(sdk, base)
    rig.data.pose_position = "POSE"
    reports = []
    times = []
    for frame in range(start, end + 1):
        req = observe(scene, rig, mesh, rest, frame, action + str(frame))
        row, elapsed = verify(sdk, req)
        reports.append(row)
        times.append(elapsed)
    assert before == reports[0]
    repeat, _ = verify(sdk, req)
    assert repeat == reports[-1]
    # Deliberately break one readback, keeping the authored data intact.
    req["observed"][0]["position"][0] += 0.2 if unit == "centimeters" else 0.002
    bad = sdk.invoke("rig", "verify-skin", req)["report"]
    assert bad["outside_tolerance"] == 1 and bad["worst_vertex_id"] == "0"
    summary = dict(vertices=n, joints=k, action=action, samples=len(reports),
                   rest_max_m=rest_result["max_m"], negative_m=bad["max_m"],
                   max_error_m=max(row["max_m"] for row in reports),
                   max_weight_sum_error=max(row["max_weight_sum_error"] for row in reports),
                   max_p95_m=max(row["p95_m"] for row in reports),
                   call_ms=np.percentile(times, [50, 95]).tolist())
    (output / (model + ".json")).write_text(
        json.dumps(dict(summary=summary, reports=reports), indent=2), encoding="utf-8")
    print(model, json.dumps(summary))


def study(library, source_dir, output):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a new factory startup background process")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sdk = Compute(library)
    for model in SAMPLES:
        check_sample(sdk, model, Path(source_dir).resolve(), output)


if __name__ == "__main__":
    study(*sys.argv[sys.argv.index("--")+1:])
