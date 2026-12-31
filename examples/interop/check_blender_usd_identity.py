"""Blender background helper for native USD import, save, reopen, and readback.

Invoked by `check_usd_identity.py --blender <blender-exe>`.
"""
import json
from pathlib import Path
import sys

import bpy  # type: ignore


def _extract_snapshot(obj):
    mesh = obj.data
    mat_slots = [slot.material.name if slot.material else "default" for slot in obj.material_slots]
    uv_layers = [layer.name for layer in mesh.uv_layers]

    verts = [
        {"id": "v{}".format(v.index), "position": [float(c) for c in (obj.matrix_world @ v.co)]}
        for v in mesh.vertices
    ]
    faces = []
    face_materials = {}
    surface_faces = {}
    rot = obj.matrix_world.to_3x3().normalized()

    # Blender 4.x/5.x stores corner normals on mesh.corner_normals.
    corner_normals = mesh.corner_normals

    for poly in mesh.polygons:
        fid = "t{}".format(poly.index)
        v_indices = [int(mesh.loops[li].vertex_index) for li in poly.loop_indices]
        faces.append({"id": fid, "vertices": v_indices})
        mat_id = mat_slots[poly.material_index] if mat_slots else "default"
        face_materials[fid] = mat_id

        corners = []
        for li in poly.loop_indices:
            n_world = (rot @ corner_normals[li].vector).normalized()
            uvs = []
            for layer in mesh.uv_layers:
                uv = layer.data[li].uv
                uvs.append([float(uv[0]), float(uv[1])])
            corners.append(
                {
                    "uv": uvs,
                    "normal": [float(n_world[0]), float(n_world[1]), float(n_world[2])],
                    # Placeholder for schema compatibility when tangent comparison is skipped.
                    "tangent": [1.0, 0.0, 0.0, 1.0],
                }
            )
        surface_faces[fid] = {
            "charts": ["native_{}".format(i) for i in range(len(uv_layers))],
            "corners": corners,
        }

    sets = [{"name": name, "size_px": [512, 512]} for name in uv_layers]
    return {
        "unit": "meters",
        "object": {
            "id": obj.name,
            "transform_determinant": 1,
            "vertices": verts,
            "faces": faces,
        },
        "face_materials": face_materials,
        "attributes": {
            "surface": {
                "sets": sets,
                "textures": {},
                "faces": surface_faces,
            }
        },
    }, uv_layers, mat_slots


def _inspect_material_texture(mat_name, expected_sha256=None, consumer_root=None):
    import hashlib

    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.use_nodes or not mat.node_tree:
        return {"material": mat_name, "has_image_texture": False}
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            base_color = node.inputs.get("Base Color")
            if base_color and base_color.is_linked:
                src_node = base_color.links[0].from_node
                if src_node.type == "TEX_IMAGE" and src_node.image:
                    img = src_node.image
                    resolved = Path(bpy.path.abspath(img.filepath)).resolve() if img.filepath else None
                    exists = bool(resolved and resolved.is_file())
                    sha = None
                    under_root = False
                    if exists:
                        sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
                        if consumer_root is not None:
                            try:
                                resolved.relative_to(Path(consumer_root).resolve())
                                under_root = True
                            except ValueError:
                                under_root = False
                    return {
                        "material": mat_name,
                        "has_image_texture": True,
                        "image_size": [int(img.size[0]), int(img.size[1])],
                        "exists": exists,
                        "under_consumer_root": under_root,
                        "sha256": sha,
                        "digest_matches": (sha == expected_sha256.lower()) if expected_sha256 else True,
                    }
    return {"material": mat_name, "has_image_texture": False}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    source_usd = Path(argv[0]).resolve()
    blend_path = Path(argv[1]).resolve()
    out_json = Path(argv[2]).resolve()
    expected_sha256 = argv[3] if len(argv) > 3 and argv[3] else None
    consumer_root = Path(argv[4]).resolve() if len(argv) > 4 and argv[4] else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(source_usd), read_mesh_attributes=True)

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise RuntimeError("Expected 1 imported mesh, got {}".format(len(meshes)))

    # Apply a harmless editable custom property to prove editable native save/reopen.
    meshes[0]["dcc_compute_interop_edit"] = "verified"

    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    # Reopen from disk to prove native editable save/reopen fidelity.
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    reopened_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(reopened_meshes) != 1:
        raise RuntimeError("Expected 1 mesh after reopen, got {}".format(len(reopened_meshes)))

    editable_prop = reopened_meshes[0].get("dcc_compute_interop_edit")
    snapshot, uv_layers, mat_slots = _extract_snapshot(reopened_meshes[0])
    payload = {
        "blender_version": bpy.app.version_string,
        "blend_bytes": blend_path.stat().st_size,
        "save_reopen_verified": editable_prop == "verified",
        "editable_property_value": editable_prop,
        "uv_layers": uv_layers,
        "material_slots": mat_slots,
        "snapshot": snapshot,
    }
    if expected_sha256:
        payload["texture_check"] = _inspect_material_texture(
            "mat_a",
            expected_sha256=expected_sha256,
            consumer_root=consumer_root,
        )
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
