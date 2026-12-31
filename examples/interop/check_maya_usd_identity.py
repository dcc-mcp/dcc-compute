"""Maya standalone helper for native USD import, save, reopen, and readback.

Invoked by `check_usd_identity.py --maya-py <mayapy-exe>`.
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
    file_nodes = cmds.ls(type="file") or []
    for node in file_nodes:
        raw_path = cmds.getAttr(node + ".fileTextureName") or ""
        if not raw_path:
            continue
        expected_color_attrs = {"color", "baseColor", "diffuseColor"}
        conns = cmds.listConnections(node + ".outColor", destination=True, plugs=True) or []
        bound_engines = set()
        color_conns = []
        for plug in conns:
            shader, _, attr = plug.partition(".")
            if attr not in expected_color_attrs:
                continue
            engines = [
                se for se in (cmds.listConnections(shader, type="shadingEngine") or [])
                if se in mesh_engines
            ]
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


def main():
    argv = sys.argv[1:]
    source_usd = Path(argv[0]).resolve()
    maya_scene = Path(argv[1]).resolve()
    out_json = Path(argv[2]).resolve()
    expected_sha256 = argv[3] if len(argv) > 3 and argv[3] else None
    consumer_root = Path(argv[4]).resolve() if len(argv) > 4 and argv[4] else None

    if not cmds.pluginInfo("mayaUsdPlugin", query=True, loaded=True):
        cmds.loadPlugin("mayaUsdPlugin")
    mayausd_version = cmds.pluginInfo("mayaUsdPlugin", query=True, version=True)

    cmds.file(new=True, force=True)
    cmds.file(
        str(source_usd),
        i=True,
        type="USD Import",
        ignoreVersion=True,
        options="readAnimData=0;shadingMode=[[useRegistry,UsdPreviewSurface]]",
    )

    meshes = cmds.ls(type="mesh", long=True) or []
    if len(meshes) != 1:
        raise RuntimeError("Expected 1 imported mesh, got {}: {}".format(len(meshes), meshes))

    transform = cmds.listRelatives(meshes[0], parent=True, fullPath=True)[0]
    cmds.addAttr(transform, longName="dccComputeInteropEdit", dataType="string")
    cmds.setAttr(transform + ".dccComputeInteropEdit", "verified", type="string")

    maya_scene.parent.mkdir(parents=True, exist_ok=True)
    cmds.file(rename=str(maya_scene))
    cmds.file(save=True, type="mayaAscii", force=True)

    # Reopen from disk to prove native editable save/reopen fidelity.
    cmds.file(new=True, force=True)
    cmds.file(str(maya_scene), open=True, force=True)

    reopened_meshes = cmds.ls(type="mesh", long=True) or []
    if len(reopened_meshes) != 1:
        raise RuntimeError("Expected 1 mesh after reopen, got {}".format(len(reopened_meshes)))

    reopened_transform = cmds.listRelatives(reopened_meshes[0], parent=True, fullPath=True)[0]
    editable_prop = cmds.getAttr(reopened_transform + ".dccComputeInteropEdit")
    face_count = int(cmds.polyEvaluate(reopened_meshes[0], face=True))
    uv_sets = sorted(cmds.polyUVSet(reopened_meshes[0], query=True, allUVSets=True) or [])
    shading_engines = sorted(set(cmds.listConnections(reopened_meshes[0], type="shadingEngine") or []))
    tex_info = _find_texture_info(reopened_meshes[0], consumer_root, expected_sha256)

    payload = {
        "maya_version": cmds.about(version=True),
        "mayausd_version": mayausd_version,
        "scene_bytes": maya_scene.stat().st_size,
        "save_reopen_verified": editable_prop == "verified",
        "editable_property_value": editable_prop,
        "face_count": face_count,
        "uv_sets": uv_sets,
        "shading_engines": shading_engines,
        "texture_check": tex_info,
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
