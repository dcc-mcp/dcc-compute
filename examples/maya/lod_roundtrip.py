"""Headless Maya FBX export and independent scene reload for a reviewed LOD.

Run only in a new mayapy process. The manifest binds stable IDs to a local
skeleton template, materials and optional test animation. No GUI interaction.
"""
import json
import math
from pathlib import Path
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def start():
    global cmds, mel, om, oma
    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as cmds
    import maya.mel as mel
    import maya.api.OpenMaya as om
    import maya.api.OpenMayaAnim as oma
    require(cmds.about(batch=True), "requires isolated batch Maya")
    cmds.loadPlugin("fbxmaya", quiet=True)


def mesh(name):
    selection = om.MSelectionList()
    selection.add(name)
    return om.MFnMesh(selection.getDagPath(0))


def shape(name):
    nodes = cmds.listRelatives(name, shapes=True, noIntermediate=True, fullPath=True) or []
    require(len(nodes) == 1, "expected a single mesh shape on " + name)
    return nodes[0]


def skin_fn(node):
    selection = om.MSelectionList()
    selection.add(node)
    return oma.MFnSkinCluster(selection.getDependNode(0))


def all_vertices(n):
    component = om.MFnSingleIndexedComponent()
    data = component.create(om.MFn.kMeshVertComponent)
    component.setCompleteData(n)
    return data


def path_arg(path):
    text = Path(path).resolve().as_posix()
    require(not any(x in text for x in ['"', '\n', '\r', chr(96)]), "unsafe MEL path")
    return '"' + text + '"'


def load(path):
    require(Path(path).is_file(), "missing FBX input")
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm", time="film")
    mel.eval("FBXImportMode -v add")
    mel.eval("FBXImport -f " + path_arg(path))
    cmds.currentTime(0)


def connect_skin(name, weights, bones):
    active = [j for j in range(len(bones)) if any(row[j] > 0 for row in weights)]
    names = [bones[j] for j in active]
    require(all(cmds.objExists(j) for j in names), "missing influence on " + name)
    node = cmds.skinCluster(names, name, toSelectedBones=True, normalizeWeights=1,
                            maximumInfluences=8, obeyMaxInfluences=False)[0]
    fn = skin_fn(node)
    order = [bones.index(p.partialPathName()) for p in fn.influenceObjects()]
    require(sorted(order) == active, "unexpected influence order")
    values = om.MDoubleArray([row[k] for row in weights for k in order])
    fn.setWeights(mesh(shape(name)).dagPath(), all_vertices(len(weights)),
                  om.MIntArray(list(range(len(order)))), values, False)


def add_morphs(name, ids, fields, component):
    targets = []
    for channel in fields.get("morphs", []):
        if channel["component_id"] != component:
            continue
        duplicate = cmds.duplicate(name, name="target_" + str(len(targets)))[0]
        fn = mesh(shape(duplicate))
        points = fn.getPoints()
        for i, key in enumerate(ids):
            d = channel["offsets_m"].get(key, (0., 0., 0.))
            points[i] = points[i] + om.MVector(*d) * 100.
        fn.setPoints(points)
        targets.append(duplicate)
    if targets:
        cmds.blendShape(targets, name, origin="local", frontOfChain=True)
        cmds.delete(targets)


def component_slots(obj):
    """Group global face slots by the same effective ID as the mesh kernel."""
    groups = {}
    for index, face in enumerate(obj["faces"]):
        component = face.get("component_id")
        groups.setdefault(obj["id"] if component is None else component, []).append(index)
    return groups


def component_pairs(report, face_slots, allowed):
    """Map the SDK's global triangle slots to this Maya mesh."""
    if not allowed:
        return []
    require("quad_candidates" in report, "request quad materials in the compute job")
    faces = report["object"]["faces"]
    local = {slot: j for j, slot in enumerate(face_slots)}
    pairs = []
    for entry in report["quad_candidates"]:
        a, b = entry["faces"]
        if a not in local:
            continue
        require(b in local, "quad crosses a component")
        if report["face_materials"][faces[a]["id"]] not in allowed:
            continue
        slots = tuple(3 * local[c // 3] + c % 3 for c in entry["corners"])
        pairs.append((entry["score"], local[a], local[b], slots))
    return pairs


def triangle_key(t):
    k = t.index(min(t))
    return tuple(t[k:] + t[:k])


def packing(indices, points, options):
    """Accept a quad only if Maya triangulates it to the original diagonals."""
    rows = [tuple(range(i, i + 3)) for i in range(0, len(indices), 3)]
    if not options:
        return rows
    # Ask the host for both cyclic starts. FBX and other hosts may choose
    # different diagonals, so the second scene load must verify them again.
    candidates = [order for _, _, _, c in options for order in (c, c[1:] + c[:1])]
    holder = om.MFnMeshData().create()
    test = om.MFnMesh()
    test.create(points, [4] * len(candidates), [indices[j] for row in candidates for j in row], parent=holder)
    counts, verts = test.getTriangles()
    require(len(counts) == len(candidates) and all(c == 2 for c in counts), "quad trial failed")
    verts = list(verts)
    used = set()
    for slot, (_, i, j, corners) in enumerate(options):
        if i in used or j in used:
            continue
        expected = {triangle_key(indices[3*k:3*k+3]) for k in (i, j)}
        for start in [2 * slot, 2 * slot + 1]:
            offset = 6 * start
            if {triangle_key(verts[k:k+3]) for k in (offset, offset + 3)} == expected:
                rows[i], rows[j] = candidates[start], None
                used.update((i, j))
                break
    return [row for row in rows if row is not None]


def triangle_set(fn):
    ids = list(fn.getTriangles()[1])
    return {triangle_key(ids[i:i+3]) for i in range(0, len(ids), 3)}


def split_unstable(rows, indices, rejected):
    # Restore only the original triangles of unstable quads. A second
    # matching run could introduce new pairs with untested diagonals.
    original = []
    for row in rows:
        if len(row) == 4 and tuple(sorted(indices[j] for j in row)) in rejected:
            for i in sorted({j // 3 for j in row}):
                original.append((3*i, 3*i+1, 3*i+2))
        else:
            original.append(row)
    return sorted(original, key=lambda row: min(row))


def create_verified_mesh(name, points, indices, rows):
    expected = {triangle_key(indices[k:k+3]) for k in range(0, len(indices), 3)}
    for attempt in range(3):
        counts = [len(row) for row in rows]
        packed = [indices[k] for row in rows for k in row]
        parent = om.MFnMesh().create(points, counts, packed)
        transform = cmds.rename(om.MFnDagNode(parent).fullPathName(), "lod_" + name)
        fn = mesh(shape(transform))
        if triangle_set(fn) == expected:
            return transform, fn, rows
        # An isolated polygon and a connected mesh can choose different
        # diagonals. Keep the original triangles wherever they disagree.
        flat = list(fn.getTriangles()[1])
        bad = set()
        offset = 0
        for row in rows:
            if len(row) == 4 and (attempt or any(
                    triangle_key(flat[k:k+3]) not in expected for k in (offset, offset+3))):
                bad.add(tuple(sorted(indices[j] for j in row)))
            offset += (len(row)-2)*3
        require(bad, "host changed triangle indices")
        cmds.delete(transform)
        rows = split_unstable(rows, indices, bad)
    raise ValueError("could not reproduce the source triangulation")


def construct(report, spec, rejected=None):
    require(report["unit"] == "meters", "adapter expects metre output")
    require(report["stop_reason"] == "target_reached", "partial mesh")
    require(report.get("review", {}).get("accepted") is True, "quality gate did not pass")
    obj = report["object"]
    fields = report["attributes"]["fields"]
    skin, surface = fields["skin"], fields["surface"]
    bones = [spec["joints"][j["id"]] for j in skin["joints"]]
    require(len(set(bones)) == len(bones), "duplicate host joint")
    groups = component_slots(obj)
    require(groups.keys() == spec["components"].keys(), "incomplete component map")
    for component, name in spec["components"].items():
        faces = [obj["faces"][i] for i in groups[component]]
        used = sorted({v for f in faces for v in f["vertices"]})
        compact = {v: k for k, v in enumerate(used)}
        vertices = [obj["vertices"][v] for v in used]
        ids = [v["id"] for v in vertices]
        points = [om.MPoint(*(100 * x for x in v["position"])) for v in vertices]
        indices = [compact[v] for f in faces for v in f["vertices"]]
        records = surface["faces"]
        options = component_pairs(report, groups[component], set(spec.get("quad_materials", [])))
        rows = packing(indices, points, options)
        if rejected:
            rows = split_unstable(rows, indices, rejected[name])
        transform, fn, rows = create_verified_mesh(name, points, indices, rows)
        counts = [len(row) for row in rows]
        packed = [indices[k] for row in rows for k in row]
        corners = [records[faces[k // 3]["id"]]["corners"][k % 3] for row in rows for k in row]
        for slot, layer in enumerate(surface["sets"]):
            uv_set = fn.currentUVSetName() if slot == 0 else fn.createUVSet(layer["name"])
            lookup = {}
            mapped = []
            for c in corners:
                key = tuple(c["uv"][slot])
                mapped.append(lookup.setdefault(key, len(lookup)))
            u, v = zip(*lookup)
            fn.setUVs(list(u), list(v), uv_set)
            fn.assignUVs(counts, mapped, uv_set)
        fn.setFaceVertexNormals([om.MVector(*c["normal"]) for c in corners],
                                [i for i, row in enumerate(rows) for _ in row], packed)
        assignments = {}
        for i, row in enumerate(rows):
            f = faces[row[0] // 3]
            material = spec["materials"][report["face_materials"][f["id"]]]
            assignments.setdefault(material, []).append(transform + ".f[" + str(i) + "]")
        for mat, group in assignments.items():
            slots = cmds.listConnections(mat, type="shadingEngine") or []
            require(len(slots) == 1, "unresolved material " + mat)
            cmds.sets(group, edit=True, forceElement=slots[0])
        add_morphs(transform, ids, fields, component)
        connect_skin(transform, [skin["weights"][key] for key in ids], bones)
        require(cmds.objExists(name), "missing template component " + name)
        cmds.delete(name)
        require(cmds.rename(transform, name) == name, "name collision")
    return report["after"]["faces"]


def bake_frames(end):
    """Freeze evaluated scalar curve values at integer delivery frames."""
    require(type(end) is int and 0 < end <= 10000, "invalid bake range")
    for curve in cmds.ls(type="animCurve"):
        if not cmds.nodeType(curve).startswith("animCurveT"):
            continue
        values = [cmds.keyframe(curve, query=True, eval=True, time=(i, i))[0]
                  for i in range(end + 1)]
        for i, value in enumerate(values):
            cmds.setKeyframe(curve, time=i, value=value, inTangentType="linear",
                             outTangentType="linear")


def bake_auxiliary(spec):
    """Transfer bind-relative driver motion and bounded world-space corrections."""
    followers = spec.get("followers", {})
    translations = spec.get("clearance_m", {})
    if not followers and not translations:
        return
    end = spec["end_frame"]
    require(type(end) is int and 0 < end <= 10000, "invalid auxiliary bake range")
    targets = set(followers) | set(translations)
    require(len(targets) == len(followers) + len(translations)
            and targets.isdisjoint(followers.values()) and targets.isdisjoint(spec.get("keys", {})),
            "overlapping driver and auxiliary channels")
    channels = [kind + axis for kind in ("rotate", "translate") for axis in "XYZ"]
    for node in targets:
        require(cmds.nodeType(node) == "joint", "auxiliary target must be a joint")
        for channel in channels:
            plug = node + "." + channel
            require(cmds.getAttr(plug, settable=True)
                    and not cmds.listConnections(plug, source=True, destination=False),
                    "auxiliary joint already driven")
    for node, track in translations.items():
        require(len(track) == end + 1 and all(len(d) == 3 and all(math.isfinite(x) for x in d)
                                               for d in track), "invalid corrective offsets")
        require(all(x == 0 for x in track[0]), "correction changes the bind pose")
    cmds.currentTime(0)
    if followers:
        constraints = []
        try:
            for target, driver in followers.items():
                require(cmds.nodeType(driver) == "joint", "expected a joint driver")
                constraints.extend(cmds.parentConstraint(driver, target, maintainOffset=True))
            cmds.bakeResults(sorted(followers), simulation=True, time=(0, end), sampleBy=1,
                             attribute=channels, minimizeRotation=True)
        finally:
            if constraints:
                cmds.delete(constraints)
    # Sample each original parent basis before modifying any local channels.
    curves = {node: [] for node in translations}
    local = {node: cmds.getAttr(node + ".translate")[0] for node in translations}
    for frame in range(end + 1):
        cmds.currentTime(frame)
        for node, track in translations.items():
            inverse = om.MMatrix(cmds.getAttr(node + ".parentInverseMatrix[0]"))
            vector = om.MVector(*track[frame]) * 100.0 * inverse
            curves[node].append([a + b for a, b in zip(local[node], vector)])
    for node, values in curves.items():
        for frame, xyz in enumerate(values):
            for axis, value in zip("XYZ", xyz):
                cmds.setKeyframe(node, attribute="translate" + axis, time=frame, value=value,
                                 inTangentType="linear", outTangentType="linear")
    cmds.currentTime(0)


def animate(spec):
    keys = spec.get("keys", {})
    mode = spec.get("key_space", "absolute")
    require(mode in ("absolute", "frame_zero_delta"), "invalid rotation key space")
    cmds.currentTime(0)
    for name, poses in keys.items():
        require(cmds.objExists(name), "unknown animated joint")
        # Sample once before writing any key. Imported local channels may
        # be nonzero even when the joint orientation is also nonzero.
        base = cmds.getAttr(name + ".rotate")[0] if mode == "frame_zero_delta" else (0., 0., 0.)
        previous = -1
        for time, rotation in poses:
            require(previous < time <= spec["end_frame"] and time >= 0, "invalid key time")
            previous = time
            require(len(rotation) == 3 and all(math.isfinite(a) for a in rotation), "invalid XYZ key")
            for axis, offset, channel in zip("XYZ", base, rotation):
                value = offset + channel
                cmds.setKeyframe(name, attribute="rotate" + axis, time=time, value=value,
                                 inTangentType="linear", outTangentType="linear")
    cmds.playbackOptions(minTime=0, maxTime=spec["end_frame"],
                         animationStartTime=0, animationEndTime=spec["end_frame"])
    cmds.currentTime(0)
    bake_auxiliary(spec)


def relink(folder):
    count = 0
    for node in cmds.ls(type="file"):
        filename = Path(cmds.getAttr(node + ".fileTextureName")).name
        path = Path(folder) / filename
        if path.is_file():
            cmds.setAttr(node + ".fileTextureName", path.resolve().as_posix(), type="string")
            count += 1
    return count


def save(path, spec):
    require(not path.exists(), "refusing to overwrite an export")
    mel.eval("FBXResetExport")
    for setting in ("Skins", "Shapes", "InputConnections", "SmoothingGroups"):
        mel.eval("FBXExport" + setting + " -v true")
    mel.eval("FBXExportBakeComplexAnimation -v false")
    mel.eval("FBXExportConstraints -v false")
    cmds.select(list(spec["components"].values()) + spec["roots"], replace=True)
    mel.eval("FBXExport -f " + path_arg(path) + " -s")
    require(path.is_file() and path.stat().st_size > 0, "no FBX output")

def weights(fn, cluster):
    skin = skin_fn(cluster)
    values, count = skin.getWeights(fn.dagPath(), all_vertices(fn.numVertices))
    names = [p.partialPathName() for p in skin.influenceObjects()]
    rows = []
    for i in range(fn.numVertices):
        row = {names[j]: values[i * count + j] for j in range(count)
               if abs(values[i * count + j]) > 1e-8}
        require(abs(sum(row.values()) - 1.) < 1e-5, "unnormalized skin weights")
        rows.append(row)
    return rows


def check_diagonals(entry, node):
    if not entry["diagonals"]:
        return
    counts, vertices = mesh(node).getTriangles()
    flat = list(vertices)
    for offset, quad, diagonal in entry["diagonals"]:
        if (not diagonal.issubset(flat[offset:offset+3])
                or not diagonal.issubset(flat[offset+3:offset+6])):
            entry["changed"].add(quad)


def sample(spec):
    cmds.currentTime(0)
    data = {}
    for name in spec["components"].values():
        node = shape(name)
        fn = mesh(node)
        history = cmds.listHistory(node)
        clusters = cmds.ls(history, type="skinCluster")
        require(len(clusters) == 1, "expected a single skin cluster on " + name)
        channels = cmds.ls(history, type="blendShape")
        require(len(channels) <= 1, "multiple blend shape deformers on " + name)
        uv_sets = fn.getUVSetNames()
        shading, slots = fn.getConnectedShaders(0)
        def material(o):
            slot = om.MFnDependencyNode(o).name()
            return (cmds.listConnections(slot + ".surfaceShader", source=True, destination=False) or [""])[0]
        mats = [material(s) for s in shading]
        require(all(x >= 0 for x in slots), "unassigned material")
        indices, corners = fn.getAssignedUVs(uv_sets[0])
        u, v = fn.getUVs(uv_sets[0])
        counts, ids = fn.getVertices()
        require(list(indices) == list(counts), "missing primary UV corners")
        faces = {}
        offset = 0
        for f, count in enumerate(counts):
            row = []
            for i in range(offset, offset + count):
                row.append((ids[i], u[corners[i]], v[corners[i]]))
            offset += count
            k = min(range(count), key=lambda j: row[j][0])
            row = row[k:] + row[:k]
            key = tuple(a for a, _, _ in row)
            require(key not in faces, "duplicate face")
            faces[key] = (mats[slots[f]], tuple((x, y) for _, x, y in row))
        diagonals = []
        if spec.get("quad_materials"):
            _, triangles = fn.getTriangles()
            offset = 0
            for face in faces:
                if len(face) == 4:
                    diag = set(triangles[offset:offset+3]).intersection(triangles[offset+3:offset+6])
                    require(len(diag) == 2, "inconsistent quad tessellation")
                    diagonals.append((offset, tuple(sorted(face)), diag))
                offset += 3 * (len(face)-2)
        data[name] = dict(diagonals=diagonals, changed=set(), faces=faces,
                          triangles_set=triangle_set(fn), quads=list(counts).count(4), weights=weights(fn, clusters[0]),
                          triangles=sum(fn.getTriangles()[0]), samples={},
                          sets=list(uv_sets), morphs={})
        for blend in channels:
            plugs = [blend + ".weight[{}]".format(i) for i in cmds.getAttr(blend + ".weight", multiIndices=True)]
            for i, plug in enumerate(plugs):
                val = cmds.getAttr(plug)
                require(not cmds.listConnections(plug, s=True, d=False), "animated blend weight needs a dedicated audit")
                try:
                    cmds.setAttr(plug, 1.)
                    data[name]["morphs"][i] = positions(node)
                    check_diagonals(data[name], node)
                finally:
                    cmds.setAttr(plug, val)
    for t in range(spec["end_frame"] + 1):
        cmds.currentTime(t)
        for name, entry in data.items():
            node = shape(name)
            entry["samples"][t] = positions(node)
            check_diagonals(entry, node)
    cmds.currentTime(0)
    return data


def positions(node):
    points = mesh(node).getPoints(om.MSpace.kWorld)
    return [(p.x, p.y, p.z) for p in points]


def compare(before, after, spec):
    result = dict(triangles=0, max_mm=0., morph_mm=0., max_uv=0., max_weight=0.,
                  frames=spec["end_frame"] + 1, morphs=0, materials=0, meshes=len(before))
    for name, a in before.items():
        b = after[name]
        require(a["triangles"] == b["triangles"], "triangle count changed " + name)
        require(len(a["weights"]) == len(b["weights"]), "vertex count changed " + name)
        require(a["faces"].keys() == b["faces"].keys(), "topology or vertex order changed " + name)
        require(len(a["sets"]) == len(b["sets"]), "UV set count changed")
        require(a["triangles_set"] == b["triangles_set"], "host changed the diagonal " + name)
        result["quads"] = result.get("quads", 0) + b["quads"]
        result["unstable_quads"] = result.get("unstable_quads", 0) + len(a["changed"] | b["changed"])
        result["triangles"] += a["triangles"]
        result["materials"] += len({m for m, _ in b["faces"].values()})
        for face, (mat, uv) in a["faces"].items():
            ref, actual = b["faces"][face]
            require(mat == ref, "material remapped " + name)
            result["max_uv"] = max(result["max_uv"], max(math.dist(x, y) for x, y in zip(uv, actual)))
        for x, y in zip(a["weights"], b["weights"]):
            result["max_weight"] = max(result["max_weight"], max(
                abs(x.get(k, 0.) - y.get(k, 0.)) for k in x.keys() | y.keys()))
        for kind, field in (("samples", "max_mm"), ("morphs", "morph_mm")):
            require(a[kind].keys() == b[kind].keys(), "deformation channels changed")
            for key, ref in a[kind].items():
                result[field] = max(result[field], 10 * max(
                    math.dist(x, y) for x, y in zip(ref, b[kind][key])))
        result["morphs"] += len(b["morphs"])
    result["accepted"] = (result["unstable_quads"] == 0 and result["triangles"] == spec["target_faces"]
                          and result["max_mm"] <= spec["max_mm"]
                          and result["morph_mm"] <= spec["max_mm"]
                          and result["max_uv"] <= spec["max_uv"]
                          and result["max_weight"] <= spec["max_weight"])
    return result


def roundtrip(spec):
    """Exercise the same export path in an already initialized batch session."""
    require(cmds.about(batch=True), "requires isolated batch Maya")
    output = Path(spec["output"])
    receipt = output.with_suffix(".audit.json")
    require(not output.exists() and not receipt.exists(), "provide a new output path")
    load(spec["input"])
    if spec.get("report"):
        report = json.loads(Path(spec["report"]).read_bytes())
        require(construct(report, spec) == spec["target_faces"], "wrong LOD target")
    if spec.get("textures"):
        relink(spec["textures"])
    animate(spec)
    before = sample(spec)
    rejected = {n: row["changed"] for n, row in before.items()}
    if spec.get("report") and any(rejected.values()):
        load(spec["input"])
        construct(report, spec, rejected)
        if spec.get("textures"):
            relink(spec["textures"])
        animate(spec)
        before = sample(spec)
    if spec.get("bake_frames"):
        bake_frames(spec["end_frame"])
    save(output, spec)
    load(output)
    after = sample(spec)
    result = compare(before, after, spec)
    result["restored_pairs"] = sum(map(len, rejected.values()))
    result.update(maya=cmds.about(version=True), plugin=cmds.pluginInfo("fbxmaya", q=True, version=True))
    receipt.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)
    require(result["accepted"], "export readback exceeds tolerance")
    return after


def main(manifest):
    spec = json.loads(Path(manifest).read_bytes())
    start()
    try:
        roundtrip(spec)
    finally:
        import maya.standalone
        maya.standalone.uninitialize()


if __name__ == "__main__":
    main(sys.argv[1])
