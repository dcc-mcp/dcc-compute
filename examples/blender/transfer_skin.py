"""Transfer an existing licensed Fox skin to inserted surface samples."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from bpy_extras.mesh_utils import mesh_linked_uv_islands

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skin_readback as host

COEFFICIENTS = (0.2, 0.3, 0.5)
DUPLICATE = "Surface samples"


def corners(mesh, face):
    uv = mesh.data.uv_layers.active
    return [list(uv.data[i].uv) for i in face.loop_indices]


def blend(values):
    return np.asarray(COEFFICIENTS) @ np.asarray(values, dtype=np.float64)


def inputs(rig, src, revision):
    rest = host.rest_request(rig, src, "centimeters", revision)
    data = src.data
    islands = mesh_linked_uv_islands(data)
    chart = {i: str(j) for j, island in enumerate(islands) for i in island}
    skeleton = dict(skeleton_id=rig.name, joint_ids=[b["id"] for b in rest["joints"]],
                    max_influences=8)
    layers = dict(uv_set_id=data.uv_layers.active.name, skin=skeleton)
    faces, queries = [], []
    for face in data.polygons:
        rows = [rest["vertices"][i] for i in face.vertices]
        positions = [r["position"] for r in rows]
        spec = dict(object_id=src.name, face_id=str(face.index), vertices=positions,
                    chart_id=chart[face.index], material_id=src.active_material.name,
                    corner_uvs=corners(src, face))
        faces.append(dict(source=spec, influences=[r["influences"] for r in rows]))
        queries.append(dict(id="insert-" + spec["face_id"], position=blend(positions).tolist(),
                            max_distance_m=1e-6))
    return dict(schema_version=1, revision=revision, unit="centimeters", tolerance_m=1e-9,
                channels=layers, faces=faces, queries=queries, protected_query_ids=[])


def group_map(mesh, vertex):
    return {mesh.vertex_groups[g.group].name: g.weight for g in vertex.groups if g.weight > 0}


def check_plan(src, args, report):
    assert report["channels"] == args["channels"]
    assert len(report["rows"]) == len(src.data.polygons)
    uv_error, weight_error = 0., 0.
    for i, row in enumerate(report["rows"]):
        assert row["hit"]["id"] == "insert-" + str(i)
        if not row["proposal"]:
            continue
        hit, value = row["hit"], row["proposal"]
        assert hit["face_id"] == str(i) and hit["object_id"] == src.name
        assert hit["chart_id"] == args["faces"][i]["source"]["chart_id"]
        assert hit["material_id"] == src.active_material.name
        face = src.data.polygons[i]
        uv_error = max(uv_error, float(np.max(abs(blend(corners(src, face))-value["uv"]))))
        rows = [group_map(src, src.data.vertices[j]) for j in face.vertices]
        actual = {j["joint_id"]: j["weight"] for j in value["influences"]}
        assert abs(sum(actual.values())-1) < 1e-10
        for group in src.vertex_groups:
            expected = blend([row.get(group.name, 0.) for row in rows])
            weight_error = max(weight_error, float(abs(actual.get(group.name, 0.)-expected)))
    assert uv_error < 1e-10 and weight_error < 1e-6
    return uv_error, weight_error


def refine(rig, src, report):
    positions = [tuple(v.co) for v in src.data.vertices]
    weights = [group_map(src, v) for v in src.data.vertices]
    faces, uvs, inserted = [], [], {}
    for f, row in zip(src.data.polygons, report["rows"], strict=True):
        uv = corners(src, f)
        proposal = row["proposal"]
        if proposal is None:
            faces.append(tuple(f.vertices))
            uvs.extend(uv)
            continue
        v = len(positions)
        inserted[str(v)] = row["hit"]["id"]
        positions.append(blend([positions[i] for i in f.vertices]).tolist())
        weights.append({inf["joint_id"]: inf["weight"] for inf in proposal["influences"]})
        for i in range(3):
            j = (i+1) % 3
            faces.append((f.vertices[i], f.vertices[j], v))
            uvs.extend((uv[i], uv[j], proposal["uv"]))
    mesh = bpy.data.meshes.new(DUPLICATE)
    mesh.from_pydata(positions, [], faces)
    mesh.update()
    layer = mesh.uv_layers.new(name=src.data.uv_layers.active.name)
    for loop, pair in zip(layer.data, uvs, strict=True):
        loop.uv = pair
    obj = bpy.data.objects.new(DUPLICATE, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    obj.matrix_world = src.matrix_world.copy()
    obj["source_ids"] = json.dumps(inserted, sort_keys=True)
    obj["revision"] = report["revision"]
    mesh.materials.append(src.active_material)
    for src_group in src.vertex_groups:
        group = obj.vertex_groups.new(name=src_group.name)
        for j, row in enumerate(weights):
            if src_group.name in row:
                group.add([j], row[src_group.name], "REPLACE")
    obj.modifiers.new("Original skeleton", "ARMATURE").object = rig
    return obj, positions, uvs, weights


def check_copy(dst, src, rig, points, uvs, weights):
    assert dst.active_material == src.active_material and dst.modifiers[0].object == rig
    assert len(dst.data.vertices) == len(points) and len(dst.data.loops) == len(uvs)
    coordinates = [list(v.co) for v in dst.data.vertices]
    assert np.max(np.abs(np.asarray(points) - coordinates)) < 1e-5
    actual_uvs = [list(loop.uv) for loop in dst.data.uv_layers.active.data]
    uv_error = float(np.max(np.abs(np.asarray(uvs)-actual_uvs)))
    weight_error = 0.
    for v, expected in zip(dst.data.vertices, weights, strict=True):
        actual = group_map(dst, v)
        assert actual.keys() == expected.keys()
        weight_error = max(weight_error, max(abs(actual[k] - expected[k]) for k in actual))
    assert uv_error < 1e-6 and weight_error < 1e-6
    return uv_error, weight_error


def study(library, source, output):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a dedicated factory startup process")
    revision = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    if revision != host.SAMPLES["Fox"][0]:
        raise ValueError("Expected the pinned Fox sample")
    dest = Path(output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sdk = host.Compute(library)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(source).resolve()), merge_vertices=False)
    scene = bpy.context.scene
    scene.frame_set(0)
    rig, src = host.objects(scene)
    source_name, rig_name = src.name, rig.name
    args = inputs(rig, src, revision)
    result = sdk.invoke("mesh", "transfer", args)
    if not result["ok"]:
        raise ValueError(result["message"])
    report = result["report"]
    assert report["proposed"] == len(src.data.polygons) == 576
    uv, wt = check_plan(src, args, report)
    dst, points, uvs, weights = refine(rig, src, report)
    inserted = json.loads(dst["source_ids"])
    assert len(inserted) == report["proposed"]
    assert inputs(rig, src, revision) == args
    src.hide_set(True)
    host_path = dest / "refined.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(host_path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(host_path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    src, dst, rig = (bpy.data.objects[name] for name in (source_name, DUPLICATE, rig_name))
    assert inputs(rig, src, revision) == args
    assert json.loads(dst["source_ids"]) == inserted
    assert len(dst.data.polygons) == len(src.data.polygons) + 2*len(inserted)
    assert dst["revision"] == revision
    post_uv, post_wt = check_copy(dst, src, rig, points, uvs, weights)
    rest = host.rest_request(rig, dst, "centimeters", revision)
    original = host.rest_request(rig, src, "centimeters", revision)
    src.hide_set(False)
    poses, offsets = [], []
    for frame in (0, 14, 28, 42, 56, 70, 82):
        req = host.observe(scene, rig, dst, rest, frame, "Survey-" + str(frame))
        row, _ = host.verify(sdk, req)
        poses.append(row["max_m"])
        observed = host.observe(scene, rig, src, original, frame, "Survey-" + str(frame))
        host.verify(sdk, observed)
        source_positions = [v["position"] for v in observed["observed"]]
        for vid, identity in inserted.items():
            tri = src.data.polygons[int(identity.removeprefix("insert-"))]
            expected = blend([source_positions[j] for j in tri.vertices])
            actual = req["observed"][int(vid)]["position"]
            offsets.append(float(np.linalg.norm(actual-expected)) * 0.01)
    counts = {}
    for row in report["rows"]:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    result = dict(counts=counts, uv=uv, weight=wt, post_uv=post_uv, post_weight=post_wt,
                  max_m=max(poses), vertices=len(points), faces=len(dst.data.polygons),
                  charts=len(mesh_linked_uv_islands(src.data)),
                  max_surface_offset_m=max(offsets),
                  p95_surface_offset_m=float(np.percentile(offsets, 95)))
    (dest / "observations.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    study(*sys.argv[sys.argv.index("--")+1:])
