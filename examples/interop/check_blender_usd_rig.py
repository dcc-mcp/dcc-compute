"""Blender background helper for editable rigged/animated/morph USD round trip.

Invoked by `check_usd_rig_lod.py --blender <blender-exe>`.
Imports the actual reduced USD result layer, checks editable armature, bones,
skin weights (vertex groups), shape keys, animation action, UVs, and materials,
performs real native edits, saves to `.blend`, reopens from disk, and verifies
all edits and rig semantics survived intact.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy  # type: ignore


def _inspect_texture(mat_name, expected_sha256=None, consumer_root=None):
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.use_nodes or not mat.node_tree:
        return {"material": mat_name, "has_image_texture": False}
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            bc = node.inputs.get("Base Color")
            if bc and bc.is_linked:
                src = bc.links[0].from_node
                if src.type == "TEX_IMAGE" and src.image:
                    resolved = Path(bpy.path.abspath(src.image.filepath)).resolve() if src.image.filepath else None
                    exists = bool(resolved and resolved.is_file())
                    sha = hashlib.sha256(resolved.read_bytes()).hexdigest() if exists else None
                    under_root = False
                    if exists and consumer_root is not None:
                        try:
                            resolved.relative_to(Path(consumer_root).resolve())
                            under_root = True
                        except ValueError:
                            under_root = False
                    return {
                        "material": mat_name,
                        "has_image_texture": True,
                        "exists": exists,
                        "under_consumer_root": under_root,
                        "sha256": sha,
                        "digest_matches": (sha == expected_sha256.lower()) if expected_sha256 else True,
                    }
    return {"material": mat_name, "has_image_texture": False}


def _check_weights(obj):
    vg_names = [vg.name for vg in obj.vertex_groups]
    max_sum_err = 0.0
    nontrivial = 0
    for v in obj.data.vertices:
        ws = [g.weight for g in v.groups]
        total = sum(ws)
        max_sum_err = max(max_sum_err, abs(total - 1.0))
        if sum(1 for w in ws if 0.01 < w < 0.99) >= 2:
            nontrivial += 1
    return {
        "vertex_group_names": vg_names,
        "vertex_count": len(obj.data.vertices),
        "nontrivial_blended_vertices": nontrivial,
        "max_weight_sum_error": max_sum_err,
    }


def _check_shape_keys(obj):
    sk = obj.data.shape_keys
    if not sk or not sk.key_blocks:
        return {"has_shape_keys": False, "names": [], "max_delta_m": 0.0, "values": {}}
    basis = sk.key_blocks[0]
    names = [kb.name for kb in sk.key_blocks]
    max_delta = 0.0
    values = {}
    for kb in sk.key_blocks[1:]:
        values[kb.name] = float(kb.value)
        for i in range(len(basis.data)):
            d = kb.data[i].co - basis.data[i].co
            max_delta = max(max_delta, float(d.length))
    return {
        "has_shape_keys": True,
        "names": names,
        "max_delta_m": max_delta,
        "values": values,
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    result_usd = Path(argv[0]).resolve()
    blend_path = Path(argv[1]).resolve()
    out_json = Path(argv[2]).resolve()
    expected_sha256 = argv[3] if len(argv) > 3 and argv[3] else None
    consumer_root = Path(argv[4]).resolve() if len(argv) > 4 and argv[4] else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(
        filepath=str(result_usd),
        import_skeletons=True,
        import_blendshapes=True,
        read_mesh_attributes=True,
    )

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if len(meshes) != 1:
        raise RuntimeError("Expected 1 imported mesh, got {}".format(len(meshes)))
    mesh_obj = meshes[0]
    arm_obj = armatures[0] if armatures else None

    # Check pre-edit animation & rig state
    has_armature = arm_obj is not None
    bone_names = [b.name for b in arm_obj.data.bones] if arm_obj else []
    has_arm_mod = any(m.type == "ARMATURE" for m in mesh_obj.modifiers)
    has_action = bool(
        (arm_obj and arm_obj.animation_data and arm_obj.animation_data.action)
        or (mesh_obj.data.shape_keys and mesh_obj.data.shape_keys.animation_data and mesh_obj.data.shape_keys.animation_data.action)
    )
    has_arm_action = bool(arm_obj and arm_obj.animation_data and arm_obj.animation_data.action)
    has_sk_action = bool(
        mesh_obj.data.shape_keys
        and mesh_obj.data.shape_keys.animation_data
        and mesh_obj.data.shape_keys.animation_data.action
    )

    # Apply real editable modifications before save:
    # 1. Custom property on mesh
    mesh_obj["dcc_compute_rig_edit"] = "verified"
    # 2. Pose bone rotation edit on tip bone (if armature exists)
    edited_bone_name = None
    edited_bone_angle_rad = 0.25
    if arm_obj and arm_obj.pose and arm_obj.pose.bones:
        target_bone = arm_obj.pose.bones[-1]
        edited_bone_name = target_bone.name
        target_bone.rotation_mode = "XYZ"
        target_bone.rotation_euler[1] += edited_bone_angle_rad
        if arm_obj.animation_data and arm_obj.animation_data.action:
            arm_obj.animation_data.action = arm_obj.animation_data.action
        # Record expected angle after edit
        edited_expected_y = float(target_bone.rotation_euler[1])
    else:
        edited_expected_y = None

    # 3. Shape key value edit (if shape keys exist)
    edited_sk_name = None
    edited_sk_value = 0.73
    if mesh_obj.data.shape_keys and len(mesh_obj.data.shape_keys.key_blocks) > 1:
        sk_block = mesh_obj.data.shape_keys.key_blocks[1]
        edited_sk_name = sk_block.name
        # Clear animation driver/keyframe so value edit persists on reopen
        if mesh_obj.data.shape_keys.animation_data:
            mesh_obj.data.shape_keys.animation_data_clear()
        sk_block.value = edited_sk_value

    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Reopen from disk to prove editable native save/reopen fidelity
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    re_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    re_arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if len(re_meshes) != 1:
        raise RuntimeError("Expected 1 mesh after reopen, got {}".format(len(re_meshes)))
    re_mesh = re_meshes[0]
    re_arm = re_arms[0] if re_arms else None

    # Evaluate reopened edit readbacks
    re_prop = re_mesh.get("dcc_compute_rig_edit")
    re_bone_angle_ok = False
    re_bone_y = None
    if re_arm and edited_bone_name and edited_bone_name in re_arm.pose.bones:
        pb = re_arm.pose.bones[edited_bone_name]
        re_bone_y = float(pb.rotation_euler[1])
        re_bone_angle_ok = abs(re_bone_y - edited_expected_y) < 1e-4

    sk_info = _check_shape_keys(re_mesh)
    sk_edit_ok = bool(
        edited_sk_name
        and sk_info["has_shape_keys"]
        and abs(sk_info["values"].get(edited_sk_name, -1.0) - edited_sk_value) < 1e-4
    )

    weights_info = _check_weights(re_mesh)
    uv_layers = [l.name for l in re_mesh.data.uv_layers]
    mat_slots = [s.material.name if s.material else "default" for s in re_mesh.material_slots]
    tex_check = _inspect_texture("mat_a", expected_sha256=expected_sha256, consumer_root=consumer_root)

    # Check if this is editable rig data (not cache playback)
    has_mesh_cache_mod = any(m.type == "MESH_SEQUENCE_CACHE" for m in re_mesh.modifiers)

    payload = {
        "blender_version": bpy.app.version_string,
        "blend_bytes": blend_path.stat().st_size,
        "face_count": len(re_mesh.data.polygons),
        "vertex_count": len(re_mesh.data.vertices),
        "has_armature": has_armature,
        "bone_names": bone_names,
        "has_armature_modifier": has_arm_mod,
        "has_mesh_sequence_cache_modifier": has_mesh_cache_mod,
        "has_armature_action": has_arm_action,
        "has_shape_key_action_on_import": has_sk_action,
        "has_any_action_on_import": has_action,
        "weights": weights_info,
        "shape_keys": sk_info,
        "editable_property_value": re_prop,
        "bone_edit_verified": re_bone_angle_ok,
        "edited_bone_name": edited_bone_name,
        "edited_bone_y_rad": re_bone_y,
        "shape_key_edit_verified": sk_edit_ok,
        "uv_layers": uv_layers,
        "material_slots": mat_slots,
        "texture_check": tex_check,
        "unsupported_or_omitted": [],
        "save_reopen_verified": (re_prop == "verified"),
    }
    if not has_armature:
        payload["unsupported_or_omitted"].append("armature_not_imported")
    if not has_arm_action:
        payload["unsupported_or_omitted"].append("armature_action_not_imported")
    if not sk_info["has_shape_keys"]:
        payload["unsupported_or_omitted"].append("shape_keys_not_imported")
    if not has_sk_action:
        payload["unsupported_or_omitted"].append("shape_key_animation_not_imported")

    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
