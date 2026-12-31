"""Maya standalone helper for editable rigged/animated/morph USD round trip.

Invoked by `check_usd_rig_lod.py --maya-py <mayapy-exe>`.
Imports the actual reduced USD result layer with `readAnimData=1`, verifies
editable joints, skinCluster with normalized weights, blendShape with animated
weights, UVs, and materials, applies real edits, saves to `.ma`, reopens from
disk, and verifies everything survived intact.
"""
import hashlib
import json
from pathlib import Path
import sys

import maya.standalone  # type: ignore

maya.standalone.initialize(name="python")
import maya.cmds as cmds  # type: ignore


def _find_texture_info(mesh_shape, consumer_root, expected_sha256):
    mesh_engines = set(cmds.listConnections(mesh_shape, type="shadingEngine") or [])
    for node in (cmds.ls(type="file") or []):
        raw_path = cmds.getAttr(node + ".fileTextureName") or ""
        if not raw_path:
            continue
        expected_attrs = {"color", "baseColor", "diffuseColor"}
        conns = cmds.listConnections(node + ".outColor", destination=True, plugs=True) or []
        bound_engines = set()
        color_conns = []
        for plug in conns:
            shader, _, attr = plug.partition(".")
            if attr not in expected_attrs:
                continue
            engines = [se for se in (cmds.listConnections(shader, type="shadingEngine") or []) if se in mesh_engines]
            if engines:
                bound_engines.update(engines)
                color_conns.append(plug)
        if not bound_engines:
            continue
        resolved = Path(raw_path).resolve()
        exists = resolved.is_file()
        sha = hashlib.sha256(resolved.read_bytes()).hexdigest() if exists else None
        under_root = False
        if exists and consumer_root is not None:
            try:
                resolved.relative_to(Path(consumer_root).resolve())
                under_root = True
            except ValueError:
                under_root = False
        return {
            "file_node": node,
            "exists": exists,
            "under_consumer_root": under_root,
            "sha256": sha,
            "digest_matches": (sha == expected_sha256.lower()) if expected_sha256 else True,
            "connected_to": color_conns,
            "bound_shading_engines": sorted(bound_engines),
        }
    return {
        "file_node": None,
        "exists": False,
        "under_consumer_root": False,
        "sha256": None,
        "digest_matches": False,
        "connected_to": [],
        "bound_shading_engines": [],
    }


def _inspect_skin(mesh_shape):
    history = cmds.listHistory(mesh_shape, pruneDagObjects=True) or []
    skin_clusters = cmds.ls(history, type="skinCluster") or []
    if not skin_clusters:
        return {"has_skin_cluster": False, "influences": [], "nontrivial_blended_vertices": 0, "max_weight_sum_error": None}
    sc = skin_clusters[0]
    influences = cmds.skinCluster(sc, query=True, influence=True) or []
    v_count = int(cmds.polyEvaluate(mesh_shape, vertex=True))
    max_sum_err = 0.0
    nontrivial = 0
    for i in range(v_count):
        ws = cmds.skinPercent(sc, "{}.vtx[{}]".format(mesh_shape, i), query=True, value=True) or []
        total = sum(ws)
        max_sum_err = max(max_sum_err, abs(total - 1.0))
        if sum(1 for w in ws if 0.01 < w < 0.99) >= 2:
            nontrivial += 1
    return {
        "has_skin_cluster": True,
        "node": sc,
        "influences": influences,
        "vertex_count": v_count,
        "nontrivial_blended_vertices": nontrivial,
        "max_weight_sum_error": max_sum_err,
    }


def _inspect_blendshape(mesh_shape):
    history = cmds.listHistory(mesh_shape, pruneDagObjects=True) or []
    bs_nodes = cmds.ls(history, type="blendShape") or []
    if not bs_nodes:
        return {"has_blend_shape": False, "targets": [], "key_counts": {}, "values": {}}
    bs = bs_nodes[0]
    targets = cmds.listAttr(bs + ".weight", multi=True) or []
    key_counts = {}
    values = {}
    for t in targets:
        plug = "{}.{}".format(bs, t)
        values[t] = float(cmds.getAttr(plug))
        kc = cmds.keyframe(plug, query=True, keyframeCount=True) or 0
        key_counts[t] = int(kc)
    return {
        "has_blend_shape": True,
        "node": bs,
        "targets": targets,
        "key_counts": key_counts,
        "values": values,
    }


def main():
    argv = sys.argv[1:]
    result_usd = Path(argv[0]).resolve()
    maya_scene = Path(argv[1]).resolve()
    out_json = Path(argv[2]).resolve()
    expected_sha256 = argv[3] if len(argv) > 3 and argv[3] else None
    consumer_root = Path(argv[4]).resolve() if len(argv) > 4 and argv[4] else None

    if not cmds.pluginInfo("mayaUsdPlugin", query=True, loaded=True):
        cmds.loadPlugin("mayaUsdPlugin")
    mayausd_version = cmds.pluginInfo("mayaUsdPlugin", query=True, version=True)

    cmds.file(new=True, force=True)
    cmds.file(
        str(result_usd),
        i=True,
        type="USD Import",
        ignoreVersion=True,
        options="readAnimData=1;shadingMode=[[useRegistry,UsdPreviewSurface]]",
    )

    meshes = cmds.ls(type="mesh", noIntermediate=True, long=True) or []
    if len(meshes) != 1:
        raise RuntimeError("Expected 1 non-intermediate mesh, got {}: {}".format(len(meshes), meshes))
    mesh_shape = meshes[0]
    transform = cmds.listRelatives(mesh_shape, parent=True, fullPath=True)[0]
    joints = cmds.ls(type="joint", long=True) or []
    joint_short = [j.split("|")[-1] for j in joints]

    # Inspect animation keys on joints before edit
    joint_key_counts = {}
    for j, jname in zip(joints, joint_short):
        kc = cmds.keyframe(j, query=True, keyframeCount=True) or 0
        joint_key_counts[jname] = int(kc)

    bs_pre = _inspect_blendshape(mesh_shape)

    # Apply real editable modifications before save:
    # 1. Custom attribute on mesh transform
    cmds.addAttr(transform, longName="dccComputeRigEdit", dataType="string")
    cmds.setAttr(transform + ".dccComputeRigEdit", "verified", type="string")

    # 2. Edit joint rotation (and verify after reopen at current time)
    edited_joint = None
    edited_ry_expected = None
    if joints:
        edited_joint = joints[-1].split("|")[-1]
        cur_ry = float(cmds.getAttr(joints[-1] + ".rotateY"))
        edited_ry_expected = cur_ry + 12.5
        cmds.setAttr(joints[-1] + ".rotateY", edited_ry_expected)
        # Key at current frame so animation curve preserves the edit if keyed
        if joint_key_counts.get(edited_joint, 0) > 0:
            cmds.setKeyframe(joints[-1], attribute="rotateY")

    # 3. Edit blendShape target weight
    edited_bs_target = None
    edited_bs_value = 0.65
    if bs_pre["has_blend_shape"] and bs_pre["targets"]:
        bs_node = bs_pre["node"]
        edited_bs_target = bs_pre["targets"][0]
        plug = "{}.{}".format(bs_node, edited_bs_target)
        # Break incoming anim curve connection only if we want the static edit to stick
        conns = cmds.listConnections(plug, source=True, destination=False, plugs=True) or []
        for c in conns:
            cmds.disconnectAttr(c, plug)
        cmds.setAttr(plug, edited_bs_value)

    maya_scene.parent.mkdir(parents=True, exist_ok=True)
    cmds.file(rename=str(maya_scene))
    cmds.file(save=True, type="mayaAscii", force=True)

    # Reopen from disk
    cmds.file(new=True, force=True)
    cmds.file(str(maya_scene), open=True, force=True)

    re_meshes = cmds.ls(type="mesh", noIntermediate=True, long=True) or []
    if len(re_meshes) != 1:
        raise RuntimeError("Expected 1 mesh after reopen, got {}".format(len(re_meshes)))
    re_shape = re_meshes[0]
    re_transform = cmds.listRelatives(re_shape, parent=True, fullPath=True)[0]
    re_prop = cmds.getAttr(re_transform + ".dccComputeRigEdit")
    re_joints = cmds.ls(type="joint", long=True) or []
    re_joint_short = [j.split("|")[-1] for j in re_joints]

    joint_edit_ok = False
    re_ry = None
    if edited_joint:
        matches = [j for j in re_joints if j.split("|")[-1] == edited_joint]
        if matches:
            re_ry = float(cmds.getAttr(matches[0] + ".rotateY"))
            joint_edit_ok = abs(re_ry - edited_ry_expected) < 1e-3

    skin_info = _inspect_skin(re_shape)
    bs_info = _inspect_blendshape(re_shape)
    bs_edit_ok = bool(
        edited_bs_target
        and bs_info["has_blend_shape"]
        and abs(bs_info["values"].get(edited_bs_target, -1.0) - edited_bs_value) < 1e-3
    )

    face_count = int(cmds.polyEvaluate(re_shape, face=True))
    vertex_count = int(cmds.polyEvaluate(re_shape, vertex=True))
    uv_sets = sorted(cmds.polyUVSet(re_shape, query=True, allUVSets=True) or [])
    tex_info = _find_texture_info(re_shape, consumer_root, expected_sha256)

    unsupported = []
    if not re_joints:
        unsupported.append("joints_not_imported")
    if not skin_info["has_skin_cluster"]:
        unsupported.append("skin_cluster_not_imported")
    if not bs_info["has_blend_shape"]:
        unsupported.append("blend_shape_not_imported")
    if not any(v > 0 for v in joint_key_counts.values()):
        unsupported.append("joint_animation_keys_not_imported")
    if bs_pre["has_blend_shape"] and not any(v > 0 for v in bs_pre["key_counts"].values()):
        unsupported.append("blend_shape_animation_keys_not_imported")

    payload = {
        "maya_version": cmds.about(version=True),
        "mayausd_version": mayausd_version,
        "scene_bytes": maya_scene.stat().st_size,
        "face_count": face_count,
        "vertex_count": vertex_count,
        "joints": re_joint_short,
        "joint_key_counts_on_import": joint_key_counts,
        "skin_cluster": skin_info,
        "blend_shape": bs_info,
        "blend_shape_key_counts_on_import": bs_pre["key_counts"],
        "editable_property_value": re_prop,
        "joint_edit_verified": joint_edit_ok,
        "edited_joint": edited_joint,
        "edited_joint_ry_deg": re_ry,
        "blend_shape_edit_verified": bs_edit_ok,
        "uv_sets": uv_sets,
        "texture_check": tex_info,
        "unsupported_or_omitted": unsupported,
        "save_reopen_verified": (re_prop == "verified"),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            maya.standalone.uninitialize()
        except Exception:
            pass
