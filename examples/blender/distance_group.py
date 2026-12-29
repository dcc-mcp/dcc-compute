"""Blender 5.2 example. Call explicitly on the host thread in a metre scene."""
import hashlib
import json
import math

import bpy

WEIGHT = "compute_weight"
INDEX = "compute_point"
FACE = "compute_triangle"


def _new_attribute(mesh, name, kind, domain, values):
    attr = mesh.attributes.new(name=name, type=kind, domain=domain)
    attr.data.foreach_set("value", values)
    return attr


def fixture_object(payload, collection):
    """Create an editable, ID-bearing example input in the supplied collection."""
    if payload["unit"] != "meters":
        raise ValueError("Convert example coordinates to metres first")
    geometry = payload["object"]
    vertices, faces = geometry["vertices"], geometry["faces"]
    mesh = bpy.data.meshes.new(geometry["id"])
    mesh.from_pydata([v["position"] for v in vertices], [], [f["vertices"] for f in faces])
    _new_attribute(mesh, INDEX, "INT", "POINT", list(range(len(vertices))))
    _new_attribute(mesh, FACE, "INT", "FACE", list(range(len(faces))))
    mesh.update()
    source = bpy.data.objects.new(geometry["id"], mesh)
    source["source_id"] = geometry["id"]
    source["point_ids"] = json.dumps([v["id"] for v in vertices])
    source["face_ids"] = json.dumps([f["id"] for f in faces])
    collection.objects.link(source)
    return source


def _identities(mesh, key, domain, names):
    attr = mesh.attributes.get(key)
    if not attr or attr.domain != domain or attr.data_type != "INT":
        raise ValueError("Missing original IDs on " + domain)
    indices = [item.value for item in attr.data]
    if sorted(indices) != list(range(len(names))) or len(set(names)) != len(names):
        raise ValueError("Original ID mapping was changed by evaluation")
    return [names[index] for index in indices]


def snapshot(source, depsgraph, revision, sources, radius_m):
    """Read evaluated triangles in world metres. Keep point and face identities."""
    evaluated = source.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    try:
        world = evaluated.matrix_world
        points = _identities(mesh, INDEX, "POINT", json.loads(source["point_ids"]))
        faces = _identities(mesh, FACE, "FACE", json.loads(source["face_ids"]))
        if any(len(p.vertices) != 3 for p in mesh.polygons):
            raise ValueError("Supply evaluated triangles")
        geometry = {
            "id": source["source_id"],
            "transform_determinant": world.to_3x3().determinant(),
            "vertices": [{"id": points[v.index], "position": list(world @ v.co)}
                         for v in mesh.vertices],
            "faces": [{"id": faces[p.index], "vertices": list(p.vertices)}
                      for p in mesh.polygons],
        }
        return dict(schema_version=1, revision=revision, unit="meters", object=geometry,
                    sources=list(sources), radius_m=radius_m)
    finally:
        evaluated.to_mesh_clear()


def _group():
    tree = bpy.data.node_groups.new("Surface distance · Offset", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    height = tree.interface.new_socket(name="Height (m)", in_out="INPUT", socket_type="NodeSocketFloat")
    height.default_value = 0.5
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    def place(kind, x, y):
        node = tree.nodes.new(kind)
        node.location = (x, y)
        return node

    entry = place("NodeGroupInput", -650, 180)
    read = place("GeometryNodeInputNamedAttribute", -650, -30)
    read.data_type = "FLOAT"
    read.inputs["Name"].default_value = WEIGHT
    scale = place("ShaderNodeMath", -420, -30)
    scale.operation = "MULTIPLY"
    vector = place("ShaderNodeCombineXYZ", -180, -30)
    move = place("GeometryNodeSetPosition", 40, 180)
    exit_node = place("NodeGroupOutput", 280, 180)
    link = tree.links.new
    link(entry.outputs["Geometry"], move.inputs["Geometry"])
    link(read.outputs["Attribute"], scale.inputs[0])
    link(entry.outputs["Height (m)"], scale.inputs[1])
    link(scale.outputs[0], vector.inputs["Z"])
    link(vector.outputs[0], move.inputs["Offset"])
    link(move.outputs[0], exit_node.inputs["Geometry"])
    return tree, height.identifier


def _response(node, request):
    if node.descriptor["operation"] != "mesh.distance" or request["unit"] != "meters":
        raise ValueError("Expected the mesh distance node and world metres")
    result = node.compute(request)
    geometry = request["object"]
    weights = {v["id"]: v["weight"] for v in result["vertices"]}
    ids = [v["id"] for v in geometry["vertices"]]
    if (result["revision"] != request["revision"] or result["object_id"] != geometry["id"]
            or len(weights) != len(ids) or set(weights) != set(ids)
            or any(not math.isfinite(w) or not 0 <= w <= 1 for w in weights.values())):
        raise ValueError("Invalid weight domain or stale source")
    return result, [weights[i] for i in ids]


def _geometry_key(geometry):
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _set_receipt(output, node, request):
    output["operation"] = node.descriptor["operation"]
    output["revision"] = request["revision"]
    output["cache_key"] = node.cache_key(request)
    output["radius_m"] = request["radius_m"]


def create_output(node, request, collection):
    """Write a separate object and a native modifier after successful computation."""
    report, values = _response(node, request)
    output = fixture_object(request, collection)
    output.name = report["object_id"] + " · Distance"
    _new_attribute(output.data, WEIGHT, "FLOAT", "POINT", values)
    tree, identifier = _group()
    tree["compute_operation"] = node.descriptor["operation"]
    modifier = output.modifiers.new("Compute · Distance", "NODES")
    modifier.node_group = tree
    output["height_socket"] = identifier
    output["geometry_key"] = _geometry_key(request["object"])
    _set_receipt(output, node, request)
    output.data.update()
    return output, report


def refresh(node, request, output):
    """Change source selection or radius while preserving native graph edits."""
    if (request["revision"] != output["revision"]
            or _geometry_key(request["object"]) != output["geometry_key"]):
        raise ValueError("Source changed. Create a new output for this revision.")
    geometry = request["object"]
    mesh = output.data
    points = _identities(mesh, INDEX, "POINT", json.loads(output["point_ids"]))
    faces = _identities(mesh, FACE, "FACE", json.loads(output["face_ids"]))
    if (points != [v["id"] for v in geometry["vertices"]]
            or faces != [f["id"] for f in geometry["faces"]]
            or any(list(p.vertices) != f["vertices"]
                   for p, f in zip(mesh.polygons, geometry["faces"]))):
        raise ValueError("Output topology changed")
    attr = mesh.attributes.get(WEIGHT)
    if not attr or attr.domain != "POINT" or attr.data_type != "FLOAT":
        raise ValueError("Output is missing its weight attribute")
    report, values = _response(node, request)
    attr.data.foreach_set("value", values)
    _set_receipt(output, node, request)
    mesh.update()
    return report


def set_height(output, metres):
    """Apply an explicit edit to the native Blender 5.2 modifier input."""
    if not math.isfinite(metres):
        raise ValueError("Expected a finite displacement in metres")
    matches = [m for m in output.modifiers
               if m.type == "NODES" and m.node_group
               and m.node_group.get("compute_operation") == "mesh.distance"]
    if len(matches) != 1:
        raise ValueError("Expected exactly one Compute distance modifier")
    inputs = matches[0].properties.inputs
    socket = getattr(inputs, output["height_socket"])
    socket.value = metres
    output.update_tag()
