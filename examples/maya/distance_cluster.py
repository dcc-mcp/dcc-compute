"""Use an extracted SDK and an editable Maya cluster in a new batch scene."""
from pathlib import Path
import copy
import json
import sys

import maya.standalone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "interop"))
import fold_control as study_data

SOURCE = "FoldSource"
OUTPUT = "FoldDeformed"
OFFSET_CM = 310.


def path(name):
    selection = om.MSelectionList()
    selection.add(name)
    return selection.getDagPath(0)


def mesh(name):
    (shape,) = cmds.listRelatives(name, shapes=True, noIntermediate=True, fullPath=True)
    return om.MFnMesh(path(shape))


def write(name, key, data):
    if not cmds.attributeQuery(key, node=name, exists=True):
        cmds.addAttr(name, longName=key, dataType="string")
    cmds.setAttr(name + "." + key, json.dumps(data, allow_nan=False), type="string")


def read(name, key):
    return json.loads(cmds.getAttr(name + "." + key))


def create(name, spec, offset):
    obj = cmds.createNode("transform", name=name)
    data = spec["object"]
    points = [om.MPoint(*[100*x for x in v["position"]]) for v in data["vertices"]]
    indices = [i for f in data["faces"] for i in f["vertices"]]
    om.MFnMesh().create(points, [3]*len(data["faces"]), indices, parent=path(obj).node())
    cmds.setAttr(obj + ".translateX", offset)
    write(obj, "computePoints", [v["id"] for v in data["vertices"]])
    write(obj, "computeFaces", [f["id"] for f in data["faces"]])
    return obj


def validate_topology(name, spec):
    m = mesh(name)
    counts, indices = m.getVertices()
    vertices, faces = spec["object"]["vertices"], spec["object"]["faces"]
    if (m.numVertices != len(vertices) or list(counts) != [3]*len(faces)
            or list(indices) != [i for f in faces for i in f["vertices"]]
            or read(name, "computePoints") != [v["id"] for v in vertices]
            or read(name, "computeFaces") != [f["id"] for f in faces]):
        raise ValueError("Topology or fixture identities changed")
    return m


def snapshot(spec):
    if read(SOURCE, "computeInput")["revision"] != spec["revision"]:
        raise ValueError("Unexpected source revision")
    if cmds.currentUnit(query=True, linear=True) != "cm":
        raise ValueError("The example expects a centimetre scene")
    args = copy.deepcopy(spec)
    vertices = args["object"]["vertices"]
    actual = validate_topology(SOURCE, spec).getPoints(om.MSpace.kWorld)
    for p, v in zip(actual, vertices):
        v["position"] = [p.x/100., p.y/100., p.z/100.]
    if args["object"] != spec["object"]:
        raise ValueError("The source geometry changed at this revision")
    args["radius_m"] = cmds.getAttr(OUTPUT + ".computeRadiusM")
    return args


def apply(node, spec, cluster):
    args = snapshot(spec)
    validate_topology(OUTPUT, spec)
    result = node.compute(args)
    ids = read(OUTPUT, "computePoints")
    weights = {v["id"]: v["weight"] for v in result["vertices"]}
    if (set(weights) != set(ids) or result["revision"] != spec["revision"]
            or result["object_id"] != spec["object"]["id"]):
        raise ValueError("Unrelated field result")
    for i, key in enumerate(ids):
        cmds.percent(cluster, "{}.vtx[{}]".format(OUTPUT, i), value=weights[key])
    write(OUTPUT, "computeCacheKey", node.cache_key(args))
    return weights


def verify(node, spec, cluster, handle, delta_cm):
    args = snapshot(spec)
    expected = node.compute(args)
    assert node.cache_key(args) == read(OUTPUT, "computeCacheKey")
    cmds.setAttr(handle + ".translateZ", delta_cm)
    actual = validate_topology(OUTPUT, spec).getPoints(om.MSpace.kWorld)
    assigned = []
    evaluated = []
    for i, p in enumerate(actual):
        attr = "{}.vtx[{}]".format(OUTPUT, i)
        assigned.append(cmds.percent(cluster, attr, query=True, value=True)[0])
        evaluated.append(((p.x-OFFSET_CM)/100., p.y/100., p.z/100.))
    return study_data.check(args, expected, delta_cm/100., assigned, evaluated)


def study(directory, output):
    if not cmds.about(batch=True) or cmds.file(query=True, sceneName=True):
        raise RuntimeError("Use a fresh mayapy process")
    node, spec = study_data.backend(directory)
    dest = Path(output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    cmds.currentUnit(linear="cm")
    create(SOURCE, spec, 0.)
    create(OUTPUT, spec, OFFSET_CM)
    write(SOURCE, "computeInput", spec)
    cmds.addAttr(OUTPUT, longName="computeRadiusM", attributeType="double",
                 keyable=True, minValue=0.001, defaultValue=spec["radius_m"])
    cluster, handle = cmds.cluster(OUTPUT + ".vtx[*]", relative=True, name="SurfaceFalloff")
    rows = []
    for stage, radius in zip(("initial", "edited"), study_data.RADII):
        cmds.setAttr(OUTPUT + ".computeRadiusM", radius)
        apply(node, spec, cluster)
        cmds.setAttr(handle + ".translateZ", -30.)
        file = dest / ("fold-" + stage + ".mb")
        cmds.file(rename=str(file))
        cmds.file(save=True, type="mayaBinary", force=False)
        cmds.file(new=True, force=True)
        cmds.file(str(file), open=True, force=True, executeScriptNodes=False)
        assert read(SOURCE, "computeInput") == spec
        for height in study_data.HEIGHTS:
            rows.append(verify(node, spec, cluster, handle, 100.*height))
    assert rows[0]["weighted"] < rows[-1]["weighted"]
    assert snapshot(spec)["object"] == spec["object"]
    stale = copy.deepcopy(spec)
    stale["object"]["vertices"][0]["position"][0] += 0.1
    before = read(OUTPUT, "computeCacheKey")
    try:
        apply(node, stale, cluster)
    except ValueError as reason:
        assert "source geometry changed" in str(reason)
    else:
        raise AssertionError("Accepted a stale distance request")
    try:
        apply(node, dict(spec, revision="stale"), cluster)
    except ValueError as reason:
        assert "source revision" in str(reason)
    else:
        raise AssertionError("Accepted an unrelated revision")
    assert read(OUTPUT, "computeCacheKey") == before
    (dest / "readback.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Cluster readback", len(rows), max(row["max_error_m"] for row in rows))


if __name__ == "__main__":
    maya.standalone.initialize(name="python")
    try:
        import maya.cmds as cmds
        import maya.api.OpenMaya as om
        study(*sys.argv[1:])
    finally:
        maya.standalone.uninitialize()
