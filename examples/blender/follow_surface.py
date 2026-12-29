"""Bind samples to an evaluated skin. Run in a factory background Blender."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transfer_skin as transfer

host = transfer.host
OUTPUT = "Attached samples"
TOPOLOGY = "fox-nonindexed-r1"


def graph(source):
    tree = bpy.data.node_groups.new("Follow evaluated triangles", "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")

    def node(kind, x, y):
        item = tree.nodes.new(kind)
        item.location = (x, y)
        return item

    def named(kind, name, x, y):
        read = node("GeometryNodeInputNamedAttribute", x, y)
        read.data_type = kind
        read.inputs["Name"].default_value = name
        return read.outputs["Attribute"]

    link = tree.links.new
    entry = node("NodeGroupInput", -400, 490)
    final = node("NodeGroupOutput", 810, 490)
    move = node("GeometryNodeSetPosition", 555, 490)
    link(entry.outputs["Geometry"], move.inputs["Geometry"])
    link(named("BOOLEAN", "follow", 275, 345), move.inputs["Selection"])
    link(move.outputs["Geometry"], final.inputs["Geometry"])
    info = node("GeometryNodeObjectInfo", -1380, 320)
    info.transform_space = "RELATIVE"
    info.inputs["Object"].default_value = source
    pos = node("GeometryNodeInputPosition", -1380, -40)
    total = None
    for j in range(3):
        y = 180 - j*425
        sample = node("GeometryNodeSampleIndex", -830, y)
        sample.data_type = "FLOAT_VECTOR"
        sample.domain = "POINT"
        link(info.outputs["Geometry"], sample.inputs["Geometry"])
        link(pos.outputs["Position"], sample.inputs["Value"])
        link(named("INT", "corner_" + str(j), -1090, y-100), sample.inputs["Index"])
        scale = node("ShaderNodeVectorMath", -320, y)
        scale.operation = "SCALE"
        link(sample.outputs["Value"], scale.inputs[0])
        link(named("FLOAT", "factor_" + str(j), -570, y-135), scale.inputs["Scale"])
        if total is None:
            total = scale.outputs[0]
        else:
            add = node("ShaderNodeVectorMath", -225+230*j, y+205)
            add.operation = "ADD"
            link(total, add.inputs[0])
            link(scale.outputs[0], add.inputs[1])
            total = add.outputs[0]
    link(total, move.inputs["Position"])
    return tree


def binding(source, refined, plan, revision):
    # Never infer a stable identity from a different import of this asset.
    selected = {r["hit"]["id"]: r["hit"] for r in plan["rows"] if r["proposal"]}
    anchors = []
    for idx, sample in json.loads(refined["source_ids"]).items():
        hit = selected[sample]
        face = source.data.polygons[int(hit["face_id"])]
        assert hit["status"] == "matched" and hit["object_id"] == source.name
        anchors.append(dict(id=idx, face_id=hit["face_id"], barycentric=hit["barycentric"],
                            vertex_ids=list(map(str, face.vertices)), normal_offset_m=0.))
    return dict(object_id=source.name, bind_revision=revision,
                topology_revision=TOPOLOGY, anchors=anchors)


def attach(source, refined, records):
    if any(a["normal_offset_m"] != 0 for a in records["anchors"]):
        raise ValueError("The sample node group supports surface points only")
    obj = refined.copy()
    obj.data = refined.data.copy()
    obj.name = OUTPUT
    bpy.context.scene.collection.objects.link(obj)
    obj["binding"] = json.dumps(records)
    count = len(obj.data.vertices)
    rows = {int(a["id"]): a for a in records["anchors"]}

    def attribute(name, kind, values):
        item = obj.data.attributes.new(name=name, type=kind, domain="POINT")
        item.data.foreach_set("value", values)

    attribute("follow", "BOOLEAN", np.array([i in rows for i in range(count)], dtype=np.bool_))
    for j in range(3):
        indices = np.zeros(count, dtype=np.int32)
        factors = np.zeros(count, dtype=np.float32)
        for i, row in rows.items():
            indices[i] = int(row["vertex_ids"][j])
            factors[i] = row["barycentric"][j]
        attribute("corner_" + str(j), "INT", indices)
        attribute("factor_" + str(j), "FLOAT", factors)
    obj.modifiers.new("Post-skin anchors", "NODES").node_group = graph(source)
    return obj


def points(obj):
    buf = np.empty(3*len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", buf)
    mat = np.asarray(obj.matrix_world, dtype=float)
    return buf.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]


def query(records, source, frame, seconds):
    coords = points(source)
    geometry = dict(id=source.name, transform_determinant=source.matrix_world.determinant(),
                    vertices=[dict(id=str(i), position=p) for i,p in enumerate(coords.tolist())],
                    faces=[dict(id=str(f.index), vertices=list(f.vertices)) for f in source.data.polygons])
    return dict(schema_version=1, revision="Survey-" + str(frame), time_s=seconds,
                unit="centimeters", topology_revision=TOPOLOGY, binding=records, object=geometry)


def study(library, source, destination):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a fresh factory startup background instance")
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    transfer.study(library, source, dest / "transfer")
    sdk = host.Compute(library)
    scene = bpy.context.scene
    scene.frame_set(0)
    rig, src, obj = [bpy.data.objects[k] for k in ("root", "fox", transfer.DUPLICATE)]
    src.hide_set(False)
    original = transfer.inputs(rig, src, obj["revision"])
    plan = sdk.invoke("mesh", "transfer", original)["report"]
    records = binding(src, obj, plan, obj["revision"])
    follower = attach(src, obj, records)
    assert follower.active_material == src.active_material
    assert len(records["anchors"]) == 576
    path = dest / "attached.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    rig, src, obj, follower = [bpy.data.objects[k] for k in ("root", "fox", transfer.DUPLICATE, OUTPUT)]
    assert transfer.inputs(rig, src, obj["revision"]) == original
    assert json.loads(follower["binding"]) == records
    assert [m.type for m in follower.modifiers] == ["ARMATURE", "NODES"]
    assert follower.active_material == src.active_material
    index = np.array([int(a["id"]) for a in records["anchors"]])
    triangles = np.array([list(map(int, a["vertex_ids"])) for a in records["anchors"]])
    reference_errors, host_errors, prior_errors = [], [], []
    for frame in range(83):
        scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        current = src.evaluated_get(deps)
        request = query(records, current, frame, frame*scene.render.fps_base/scene.render.fps)
        response = sdk.invoke("mesh", "follow", request)
        if not response["ok"]:
            raise ValueError(response["message"])
        report = response["report"]
        assert report["complete"] and report["attached"] == len(index)
        assert [int(r["id"]) for r in report["rows"]] == index.tolist()
        prediction = np.asarray([r["position_m"] for r in report["rows"]])
        target = np.einsum("ijk,j->ik", points(current)[triangles], transfer.COEFFICIENTS)*0.01
        native = points(follower.evaluated_get(deps))
        prior = points(obj.evaluated_get(deps))
        assert np.array_equal(native[:1728], prior[:1728])
        reference_errors.extend(np.linalg.norm(prediction-target, axis=1))
        host_errors.extend(np.linalg.norm(native[index]*0.01-prediction, axis=1))
        prior_errors.extend(np.linalg.norm(prior[index]*0.01-target, axis=1))
    assert max(reference_errors) < 1e-10 and max(host_errors) < 1e-6
    assert max(prior_errors) > 0.01
    # Reject stale topology instead of searching for a different face.
    request["topology_revision"] = "unrelated"
    assert not sdk.invoke("mesh", "follow", request)["ok"]
    result = dict(samples=len(host_errors), max_rust_m=float(max(reference_errors)),
                  max_native_m=float(max(host_errors)), max_prior_m=float(max(prior_errors)))
    print(json.dumps(result))
    (dest / "measured.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    study(*sys.argv[sys.argv.index("--")+1:])
