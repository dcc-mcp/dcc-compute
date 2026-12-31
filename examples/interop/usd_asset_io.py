"""Optional OpenUSD asset I/O adapter for dcc-compute-mesh.

Adapts USD stages into the existing versioned `dcc-compute-mesh` `decimate`
contract (`surface::Surface` and optional `skin::Skin`) without introducing a
new mesh schema or adding USD dependencies to Rust kernels, transport-only CLI
builds, or WASM boundaries.

Requires an optional OpenUSD runtime (`pxr` from `usd-core` or a DCC host).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ABI_MAX_INPUT_BYTES = 16 * 1024 * 1024
ABI_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_ATTRIBUTE_VERTICES = 512
MAX_ATTRIBUTE_FACES = 512
MAX_UV_SETS = 4

CAPABILITY_CONTRACT: Dict[str, Any] = {
    "adapter": "usd_asset_io",
    "schema_version": 1,
    "target_contract": "dcc-compute-mesh::decimate",
    "supported": [
        "units_meters_per_unit",
        "rigid_transform",
        "stable_source_ids",
        "per_corner_uv_sets_1_to_4",
        "per_corner_normals",
        "per_corner_tangents_with_sign",
        "material_subsets",
        "texture_sha256_provenance",
        "single_rigid_skeleton_lbs_contract",
        "non_mutating_result_sublayer",
        "nonzero_lod_topology_reauthoring",
        "relative_sublayer_paths",
        "relative_texture_asset_paths",
        "usd_preview_surface_texture_binding",
        "dependency_integrity_validation",
    ],
    "baked": [
        "material_shader_networks_host_retained",
    ],
    "omitted": [
        "host_viewport_display_settings",
        "unmapped_prim_custom_metadata",
    ],
    "refused": [
        "morph_targets_and_blend_shapes",
        "non_rigid_bind_transforms",
        "negative_transform_determinant",
        "uv_sets_gt_4",
        "attribute_mesh_gt_512_vertices_or_faces",
        "missing_or_invalid_units",
        "degenerate_uv_triangles",
        "unresolved_remap_entries",
        "skin_weight_reauthoring",
        "absolute_or_escaped_dependencies",
    ],
    "writer_limitations": {
        "result_layer_mode": "points_only_override_or_nonzero_lod_reauthor",
        "result_layer_modes": ["points_only_override", "nonzero_lod_reauthor"],
        "nonzero_lod_topology_reauthoring": True,
        "skin_weight_reauthoring": False,
    },
    "fbx_status": "evaluated_not_integrated_pending_redistributable_reader",
}

DEFAULT_GRID_TEXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "relocatable" / "textures" / "grid.png"
DEFAULT_GRID_TEXTURE_SHA256 = "9ccfc2abaa3984dc34c93aee16be0afa8a5e1395f25492b3df67897e6d00df10"
_DRIVE_OR_SCHEME_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|[A-Za-z][A-Za-z0-9+.-]*://|file:)", re.IGNORECASE)


class AssetIoError(RuntimeError):
    """Raised when an optional USD runtime is missing or input is refused."""


def _require_pxr() -> Tuple[Any, Any, Any, Any, Any]:
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # type: ignore
    except ImportError as exc:
        raise AssetIoError(
            "OpenUSD runtime (pxr) is not installed; install optional usd-core "
            "or run inside an OpenUSD-enabled host."
        ) from exc
    return Gf, Sdf, Usd, UsdGeom, UsdShade


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unit_vec(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    if norm <= 1e-12:
        raise AssetIoError("Zero-length vector encountered in authored frame.")
    return [vec[0] / norm, vec[1] / norm, vec[2] / norm]


def _orthogonal_tangent(normal: Sequence[float], hint: Sequence[float], sign: float = 1.0) -> List[float]:
    dot_nh = normal[0] * hint[0] + normal[1] * hint[1] + normal[2] * hint[2]
    proj = [hint[i] - dot_nh * normal[i] for i in range(3)]
    tx, ty, tz = _unit_vec(proj)
    return [tx, ty, tz, 1.0 if sign >= 0.0 else -1.0]


def build_identity_fixture(revision: str = "interop-identity-v1") -> Dict[str, Any]:
    """Return a two-face synthetic mesh matching issue #115 identity criteria.

    Features:
    - Two triangles sharing interior edge (v1, v2) with a 90-degree crease
      so corner normals are explicitly split/hard along the shared edge.
    - Two named UV sets:
      - `UVMap` (512x512): shared UV indices across vertices v1 and v2.
      - `Lightmap` (256x256): split per-corner UV indices carrying coincident
        numeric values along the shared edge.
    - Two material IDs (`mat_a`, `mat_b`) with synthetic SHA-256 digests.
    """
    n_a = [0.0, 0.0, 1.0]
    n_b = [0.0, -1.0, 0.0]
    t_a = _orthogonal_tangent(n_a, [1.0, 0.0, 0.0], 1.0)
    t_b = _orthogonal_tangent(n_b, [1.0, 0.0, 0.0], 1.0)

    # UVMap (shared values and shared index entries on v1/v2)
    uv_shared = {
        "v0": [0.0, 0.0],
        "v1": [1.0, 0.0],
        "v2": [0.0, 1.0],
        "v3": [1.0, 1.0],
    }
    # Lightmap (distinct per-corner index slots, coincident values on shared edge)
    lm_t0 = [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]]
    lm_t1 = [[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]

    return {
        "schema_version": 1,
        "revision": revision,
        "unit": "meters",
        "object": {
            "id": "identity_patch",
            "transform_determinant": 1,
            "vertices": [
                {"id": "v0", "position": [0.0, 0.0, 0.0]},
                {"id": "v1", "position": [1.0, 0.0, 0.0]},
                {"id": "v2", "position": [0.0, 1.0, 0.0]},
                {"id": "v3", "position": [1.0, 1.0, 1.0]},
            ],
            "faces": [
                {"id": "t0", "vertices": [0, 1, 2]},
                {"id": "t1", "vertices": [1, 3, 2]},
            ],
        },
        "target_faces": 2,
        "max_collapses": 1,
        "max_deviation_m": 0.0001,
        "feature_angle_deg": 35.0,
        "protected_edges": [],
        "face_materials": {
            "t0": "mat_a",
            "t1": "mat_b",
        },
        "attributes": {
            "surface": {
                "sets": [
                    {"name": "UVMap", "size_px": [512, 512]},
                    {"name": "Lightmap", "size_px": [256, 256]},
                ],
                "textures": {
                    "mat_a": [
                        {
                            "id": "albedo_a",
                            "uv_set": "UVMap",
                            "sha256": "1" * 64,
                        }
                    ],
                    "mat_b": [
                        {
                            "id": "albedo_b",
                            "uv_set": "UVMap",
                            "sha256": "2" * 64,
                        }
                    ],
                },
                "faces": {
                    "t0": {
                        "charts": ["shared_a", "lm_split_a"],
                        "corners": [
                            {"uv": [uv_shared["v0"], lm_t0[0]], "normal": n_a, "tangent": t_a},
                            {"uv": [uv_shared["v1"], lm_t0[1]], "normal": n_a, "tangent": t_a},
                            {"uv": [uv_shared["v2"], lm_t0[2]], "normal": n_a, "tangent": t_a},
                        ],
                    },
                    "t1": {
                        "charts": ["shared_b", "lm_split_b"],
                        "corners": [
                            {"uv": [uv_shared["v1"], lm_t1[0]], "normal": n_b, "tangent": t_b},
                            {"uv": [uv_shared["v3"], lm_t1[1]], "normal": n_b, "tangent": t_b},
                            {"uv": [uv_shared["v2"], lm_t1[2]], "normal": n_b, "tangent": t_b},
                        ],
                    },
                },
                "max_density_change": 0.025,
                "max_normal_deg": 5.0,
                "texel_weight_m": 0.0001,
            }
        },
        # Optional metadata preserved on the USD stage for round-trip audit
        "_interop_meta": {
            "up_axis": "Z",
            "uv_sharing_mode": {
                "UVMap": "shared",
                "Lightmap": "split_coincident",
            },
        },
    }


def _dedup_table(values: Sequence[Tuple[float, ...]], force_split: bool = False) -> Tuple[List[Any], List[int]]:
    if force_split:
        return list(values), list(range(len(values)))
    table: List[Any] = []
    index_map: Dict[Tuple[float, ...], int] = {}
    indices: List[int] = []
    for item in values:
        key = tuple(round(x, 12) for x in item)
        if key not in index_map:
            index_map[key] = len(table)
            table.append(item)
        indices.append(index_map[key])
    return table, indices


def _is_non_relocatable_asset_path(raw_path: str) -> bool:
    if not raw_path:
        return True
    if raw_path.startswith(("/", "\\")):
        return True
    if _DRIVE_OR_SCHEME_RE.match(raw_path):
        return True
    return False


def _relative_posix_asset_path(from_dir: Path, target_path: Path) -> str:
    try:
        rel = os.path.relpath(str(target_path.resolve()), str(from_dir.resolve()))
    except ValueError as exc:
        raise AssetIoError(
            "Cannot express {!r} relative to {!r}.".format(str(target_path), str(from_dir))
        ) from exc
    posix_rel = rel.replace("\\", "/")
    if not posix_rel.startswith(("./", "../")):
        posix_rel = "./" + posix_rel
    if _is_non_relocatable_asset_path(posix_rel):
        raise AssetIoError("Computed non-relocatable asset path: {!r}".format(posix_rel))
    return posix_rel


def _unit_scale_to_meters(unit: str) -> float:
    scales = {
        "meters": 1.0,
        "centimeters": 0.01,
        "millimeters": 0.001,
    }
    if unit not in scales:
        raise AssetIoError("Unsupported or missing unit: {!r}".format(unit))
    return scales[unit]


def _author_preview_texture_network(
    stage: Any,
    Sdf: Any,
    UsdShade: Any,
    mat_prim: Any,
    uv_set_name: str,
    rel_asset_path: str,
) -> None:
    """Author a minimal UsdPreviewSurface -> UsdUVTexture -> PrimvarReader graph."""
    mat_path = mat_prim.GetPath()
    preview = UsdShade.Shader.Define(stage, "{}/Surface".format(mat_path))
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    reader = UsdShade.Shader.Define(stage, "{}/UVReader".format(mat_path))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(uv_set_name)
    reader_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    tex = UsdShade.Shader.Define(stage, "{}/AlbedoTexture".format(mat_path))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(rel_asset_path))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader_out)
    tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_rgb)
    mat_prim.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")


def write_usd_asset(
    request: Dict[str, Any],
    output_path: Path,
    texture_files: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Author a clean USD asset file from a `dcc-compute-mesh` decimate payload.

    When `texture_files` maps a texture ID (e.g. ``"albedo_a"``) to a real image
    file path, the bytes are copied into ``<output_dir>/textures/<filename>``,
    its real SHA-256 digest is recorded in ``dcc_compute:textures``, and a
    relocatable ``UsdPreviewSurface``/``UsdUVTexture`` network referencing
    ``@./textures/<filename>@`` is authored on that material.
    """
    Gf, Sdf, Usd, UsdGeom, UsdShade = _require_pxr()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    unit = request.get("unit", "meters")
    meters_per_unit = _unit_scale_to_meters(unit)
    meta = request.get("_interop_meta", {})
    up_axis = meta.get("up_axis", "Z")
    uv_sharing_mode = meta.get("uv_sharing_mode", {})

    obj = request["object"]
    if obj.get("transform_determinant", 1) <= 0:
        raise AssetIoError("Negative or zero transform determinant refused.")
    surface = request["attributes"]["surface"]
    sets = surface["sets"]
    if not (1 <= len(sets) <= MAX_UV_SETS):
        raise AssetIoError("Expected 1..4 UV sets, got {}.".format(len(sets)))

    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up_axis == "Z" else UsdGeom.Tokens.y)

    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())

    mesh_path = "/World/{}".format(obj["id"])
    usd_mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    usd_mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    points = [Gf.Vec3f(*v["position"]) for v in obj["vertices"]]
    vertex_ids = [v["id"] for v in obj["vertices"]]
    face_ids = [f["id"] for f in obj["faces"]]
    face_counts = [len(f["vertices"]) for f in obj["faces"]]
    face_indices = [idx for f in obj["faces"] for idx in f["vertices"]]

    usd_mesh.GetPointsAttr().Set(points)
    usd_mesh.GetFaceVertexCountsAttr().Set(face_counts)
    usd_mesh.GetFaceVertexIndicesAttr().Set(face_indices)

    prim = usd_mesh.GetPrim()
    prim.SetCustomDataByKey("dcc_compute:revision", request["revision"])
    prim.SetCustomDataByKey("dcc_compute:vertex_ids", json.dumps(vertex_ids))
    prim.SetCustomDataByKey("dcc_compute:face_ids", json.dumps(face_ids))
    prim.SetCustomDataByKey("dcc_compute:uv_sets", json.dumps(sets))
    prim.SetCustomDataByKey(
        "dcc_compute:face_charts",
        json.dumps({fid: surface["faces"][fid]["charts"] for fid in face_ids}),
    )
    prim.SetCustomDataByKey(
        "dcc_compute:surface_limits",
        json.dumps(
            {
                "max_density_change": surface["max_density_change"],
                "max_normal_deg": surface["max_normal_deg"],
                "texel_weight_m": surface["texel_weight_m"],
            }
        ),
    )

    primvars = UsdGeom.PrimvarsAPI(usd_mesh)

    # Named UV sets
    for set_idx, uv_set in enumerate(sets):
        set_name = uv_set["name"]
        raw_uvs = [
            tuple(surface["faces"][f["id"]]["corners"][c_idx]["uv"][set_idx])
            for f in obj["faces"]
            for c_idx in range(3)
        ]
        force_split = uv_sharing_mode.get(set_name) == "split_coincident"
        uv_table, uv_indices = _dedup_table(raw_uvs, force_split=force_split)
        pv = primvars.CreatePrimvar(set_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set([Gf.Vec2f(u, v) for u, v in uv_table])
        pv.SetIndices(uv_indices)
        pv.GetAttr().SetCustomDataByKey("dcc_compute:size_px", json.dumps(list(uv_set["size_px"])))
        pv.GetAttr().SetCustomDataByKey(
            "dcc_compute:sharing_mode",
            "split_coincident" if force_split else "shared",
        )

    # Authored corner normals (faceVarying indexed)
    raw_normals = [
        tuple(surface["faces"][f["id"]]["corners"][c_idx]["normal"])
        for f in obj["faces"]
        for c_idx in range(3)
    ]
    n_table, n_indices = _dedup_table(raw_normals, force_split=False)
    npv = primvars.CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
    npv.Set([Gf.Vec3f(*n) for n in n_table])
    npv.SetIndices(n_indices)

    # Authored corner tangents (float4 with handedness sign)
    raw_tangents = [
        tuple(surface["faces"][f["id"]]["corners"][c_idx]["tangent"])
        for f in obj["faces"]
        for c_idx in range(3)
    ]
    t_table, t_indices = _dedup_table(raw_tangents, force_split=False)
    tpv = primvars.CreatePrimvar("tangents", Sdf.ValueTypeNames.Float4Array, UsdGeom.Tokens.faceVarying)
    tpv.Set([Gf.Vec4f(*t) for t in t_table])
    tpv.SetIndices(t_indices)

    # Material subsets and texture provenance
    materials_scope = UsdGeom.Scope.Define(stage, "/World/Looks")
    by_material: Dict[str, List[int]] = {}
    for face_idx, f in enumerate(obj["faces"]):
        mat_id = request["face_materials"][f["id"]]
        by_material.setdefault(mat_id, []).append(face_idx)

    if hasattr(UsdGeom.Subset, "SetFamilyType"):
        UsdGeom.Subset.SetFamilyType(usd_mesh, "materialBind", UsdGeom.Tokens.partition)

    written_textures: List[Dict[str, Any]] = []
    copied_destinations: Dict[Path, str] = {}
    texture_files_map = texture_files or {}
    for mat_id in sorted(by_material):
        mat_prim = UsdShade.Material.Define(stage, "{}/{}".format(materials_scope.GetPath(), mat_id))
        mat_prim.GetPrim().SetCustomDataByKey("dcc_compute:material_id", mat_id)
        textures: List[Dict[str, Any]] = []
        bound_preview = False
        for entry in surface["textures"].get(mat_id, []):
            tex_copy = dict(entry)
            tex_id = tex_copy.get("id", "")
            src_file = texture_files_map.get(tex_id)
            if src_file is not None:
                src_path = Path(src_file).resolve(strict=True)
                src_digest = file_sha256(src_path)
                dest_dir = output_path.parent.resolve() / "textures"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = (dest_dir / src_path.name).resolve()
                existing_digest = copied_destinations.get(dest_path)
                if existing_digest is not None and existing_digest != src_digest:
                    raise AssetIoError(
                        "Texture filename collision for {!r}: distinct sources map to {!r}.".format(
                            tex_id, dest_path.name
                        )
                    )
                if existing_digest is None and src_path != dest_path:
                    shutil.copy2(str(src_path), str(dest_path))
                copied_destinations[dest_path] = src_digest
                rel_asset_path = _relative_posix_asset_path(output_path.parent, dest_path)
                digest = file_sha256(dest_path)
                tex_copy["asset_path"] = rel_asset_path
                tex_copy["sha256"] = digest
                written_textures.append(
                    {
                        "material_id": mat_id,
                        "texture_id": tex_id,
                        "asset_path": rel_asset_path,
                        "path": str(dest_path),
                        "bytes": dest_path.stat().st_size,
                        "sha256": digest,
                    }
                )
                if not bound_preview:
                    _author_preview_texture_network(
                        stage,
                        Sdf,
                        UsdShade,
                        mat_prim,
                        tex_copy.get("uv_set", sets[0]["name"]),
                        rel_asset_path,
                    )
                    bound_preview = True
            textures.append(tex_copy)
        mat_prim.GetPrim().SetCustomDataByKey("dcc_compute:textures", json.dumps(textures))

        subset = UsdGeom.Subset.CreateGeomSubset(
            usd_mesh,
            mat_id,
            UsdGeom.Tokens.face,
            by_material[mat_id],
            familyName="materialBind",
        )
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat_prim)

    stage.GetRootLayer().Save()
    result: Dict[str, Any] = {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": file_sha256(output_path),
    }
    if written_textures:
        result["textures"] = written_textures
    return result


def _is_finite_vec(vec: Any, length: int) -> bool:
    if not isinstance(vec, (list, tuple)) or len(vec) != length:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vec)


def _validate_lod_report(
    source_stage: Any,
    source_mesh_prim: Any,
    result_report: Dict[str, Any],
    after_faces: int,
    UsdGeom: Any,
    UsdShade: Any,
) -> Dict[str, Any]:
    """Validate a nonzero LOD decimate report before authoring a USD result layer."""
    refusals = _check_refused_features(source_stage)
    if refusals:
        raise AssetIoError("Refused unsupported source USD semantics: {}".format(", ".join(refusals)))

    obj = result_report.get("object")
    if not isinstance(obj, dict):
        raise AssetIoError("Non-zero LOD report is missing `object`.")
    obj_id = obj.get("id")
    if obj_id != source_mesh_prim.GetName():
        raise AssetIoError(
            "Non-zero LOD mesh id {!r} does not match source mesh prim {!r}.".format(
                obj_id, source_mesh_prim.GetName()
            )
        )

    attributes = result_report.get("attributes")
    if not isinstance(attributes, dict):
        raise AssetIoError(
            "Non-zero LOD reauthoring requires `attributes.fields.surface`; refusing to drop source attributes."
        )
    fields = attributes.get("fields")
    if not isinstance(fields, dict):
        raise AssetIoError("Non-zero LOD report is missing `attributes.fields`.")
    if fields.get("skin") is not None:
        raise AssetIoError(
            "Non-zero LOD skin weight reauthoring is not supported; refusing to silently drop skin data."
        )
    if fields.get("morphs"):
        raise AssetIoError(
            "Non-zero LOD morph target reauthoring is not supported; refusing to silently drop morph data."
        )
    surface = fields.get("surface")
    if not isinstance(surface, dict):
        raise AssetIoError(
            "Non-zero LOD reauthoring requires `attributes.fields.surface`; refusing to drop UVs/normals/tangents."
        )

    vertices = obj.get("vertices")
    faces = obj.get("faces")
    if not isinstance(vertices, list) or not vertices:
        raise AssetIoError("Non-zero LOD report has empty or invalid `object.vertices`.")
    if not isinstance(faces, list) or not faces:
        raise AssetIoError("Non-zero LOD report has empty or invalid `object.faces`.")
    if len(faces) != after_faces:
        raise AssetIoError(
            "Non-zero LOD face count mismatch: after.faces={} vs len(object.faces)={}.".format(
                after_faces, len(faces)
            )
        )

    vertex_ids: List[str] = []
    vertex_id_set: set = set()
    points: List[Tuple[float, float, float]] = []
    for v_idx, v in enumerate(vertices):
        if not isinstance(v, dict) or not isinstance(v.get("id"), str) or not v["id"]:
            raise AssetIoError("Vertex {} is missing a valid string id.".format(v_idx))
        vid = v["id"]
        if vid in vertex_id_set:
            raise AssetIoError("Duplicate output vertex id {!r}.".format(vid))
        pos = v.get("position")
        if not _is_finite_vec(pos, 3):
            raise AssetIoError("Vertex {!r} has non-finite or invalid position.".format(vid))
        vertex_ids.append(vid)
        vertex_id_set.add(vid)
        points.append((float(pos[0]), float(pos[1]), float(pos[2])))

    face_ids: List[str] = []
    face_id_set: set = set()
    face_indices: List[int] = []
    n_verts = len(vertices)
    for f_idx, f in enumerate(faces):
        if not isinstance(f, dict) or not isinstance(f.get("id"), str) or not f["id"]:
            raise AssetIoError("Face {} is missing a valid string id.".format(f_idx))
        fid = f["id"]
        if fid in face_id_set:
            raise AssetIoError("Duplicate output face id {!r}.".format(fid))
        tri = f.get("vertices")
        if not isinstance(tri, list) or len(tri) != 3:
            raise AssetIoError("Face {!r} must have exactly 3 vertex indices.".format(fid))
        for idx in tri:
            if not isinstance(idx, int) or isinstance(idx, bool) or not (0 <= idx < n_verts):
                raise AssetIoError("Face {!r} has out-of-range vertex index {!r}.".format(fid, idx))
        face_ids.append(fid)
        face_id_set.add(fid)
        face_indices.extend(tri)

    vertex_map = result_report.get("vertex_map")
    if vertex_map is not None:
        if not isinstance(vertex_map, dict):
            raise AssetIoError("Invalid `vertex_map`: expected mapping.")
        for src_vid, dst_vid in vertex_map.items():
            if not isinstance(dst_vid, str) or dst_vid not in vertex_id_set:
                raise AssetIoError(
                    "Unresolved vertex_map entry {!r} -> {!r}: target not in output vertices.".format(
                        src_vid, dst_vid
                    )
                )

    face_map = result_report.get("face_map")
    if face_map is not None:
        if not isinstance(face_map, dict):
            raise AssetIoError("Invalid `face_map`: expected mapping.")
        for src_fid, dst_fid in face_map.items():
            if dst_fid is not None and (not isinstance(dst_fid, str) or dst_fid not in face_id_set):
                raise AssetIoError(
                    "Unresolved face_map entry {!r} -> {!r}: target not in output faces.".format(
                        src_fid, dst_fid
                    )
                )

    face_materials = result_report.get("face_materials")
    if not isinstance(face_materials, dict):
        raise AssetIoError("Non-zero LOD report is missing `face_materials`.")

    source_mesh = UsdGeom.Mesh(source_mesh_prim)
    source_subsets: Dict[str, Any] = {}
    for subset in UsdGeom.Subset.GetGeomSubsets(source_mesh, UsdGeom.Tokens.face, "materialBind"):
        mat_id = subset.GetPrim().GetName()
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
        if binding:
            custom_id = binding.GetPrim().GetCustomDataByKey("dcc_compute:material_id")
            if custom_id:
                mat_id = str(custom_id)
        source_subsets[mat_id] = subset

    by_material: Dict[str, List[int]] = {mat_id: [] for mat_id in source_subsets}
    for f_idx, fid in enumerate(face_ids):
        if fid not in face_materials:
            raise AssetIoError("Unresolved material mapping: output face {!r} missing from `face_materials`.".format(fid))
        mat_id = face_materials[fid]
        if mat_id not in source_subsets:
            raise AssetIoError(
                "Unresolved material {!r} on output face {!r}: no matching `materialBind` subset on source stage.".format(
                    mat_id, fid
                )
            )
        by_material[mat_id].append(f_idx)

    sets = surface.get("sets")
    if not isinstance(sets, list) or not (1 <= len(sets) <= MAX_UV_SETS):
        raise AssetIoError("Expected 1..{} UV sets in `attributes.fields.surface.sets`.".format(MAX_UV_SETS))
    set_names: List[str] = []
    for uv_set in sets:
        if not isinstance(uv_set, dict) or not isinstance(uv_set.get("name"), str) or not uv_set["name"]:
            raise AssetIoError("UV set entry is missing a valid string name.")
        size_px = uv_set.get("size_px")
        if not isinstance(size_px, list) or len(size_px) != 2:
            raise AssetIoError("UV set {!r} has invalid `size_px`.".format(uv_set["name"]))
        set_names.append(uv_set["name"])

    source_primvars = UsdGeom.PrimvarsAPI(source_mesh)
    source_uv_names = {
        pv.GetPrimvarName()
        for pv in source_primvars.GetPrimvars()
        if str(pv.GetTypeName()) == "texCoord2f[]"
    }
    missing_source_uvs = sorted(source_uv_names - set(set_names))
    if missing_source_uvs:
        raise AssetIoError(
            "Non-zero LOD output omits source UV sets: {}; refusing to silently drop UV primvars.".format(
                ", ".join(missing_source_uvs)
            )
        )
    uv_sharing_mode: Dict[str, str] = {}
    for set_name in set_names:
        src_pv = source_primvars.GetPrimvar(set_name)
        mode = "shared"
        if src_pv and src_pv.GetAttr():
            custom_mode = src_pv.GetAttr().GetCustomDataByKey("dcc_compute:sharing_mode")
            if custom_mode:
                mode = str(custom_mode)
        uv_sharing_mode[set_name] = mode

    surface_faces = surface.get("faces")
    if not isinstance(surface_faces, dict):
        raise AssetIoError("Non-zero LOD `attributes.fields.surface.faces` must be a mapping.")

    uv_corners: List[List[Tuple[float, float]]] = [[] for _ in sets]
    raw_normals: List[Tuple[float, float, float]] = []
    raw_tangents: List[Tuple[float, float, float, float]] = []
    face_charts: Dict[str, Any] = {}
    for fid in face_ids:
        if fid not in surface_faces:
            raise AssetIoError("Unresolved surface mapping: output face {!r} missing from `surface.faces`.".format(fid))
        entry = surface_faces[fid]
        corners = entry.get("corners") if isinstance(entry, dict) else None
        if not isinstance(corners, list) or len(corners) != 3:
            raise AssetIoError("Surface face {!r} must have exactly 3 corners.".format(fid))
        face_charts[fid] = entry.get("charts", ["default_{}".format(s) for s in range(len(sets))])
        for c_idx, corner in enumerate(corners):
            if not isinstance(corner, dict):
                raise AssetIoError("Surface face {!r} corner {} is invalid.".format(fid, c_idx))
            uvs = corner.get("uv")
            if not isinstance(uvs, list) or len(uvs) != len(sets):
                raise AssetIoError("Surface face {!r} corner {} UV set count mismatch.".format(fid, c_idx))
            for s_idx, uv in enumerate(uvs):
                if not _is_finite_vec(uv, 2):
                    raise AssetIoError(
                        "Surface face {!r} corner {} UV set {!r} has non-finite coordinate.".format(
                            fid, c_idx, set_names[s_idx]
                        )
                    )
                uv_corners[s_idx].append((float(uv[0]), float(uv[1])))
            normal = corner.get("normal")
            if not _is_finite_vec(normal, 3):
                raise AssetIoError("Surface face {!r} corner {} has invalid normal.".format(fid, c_idx))
            unit_n = _unit_vec([float(normal[0]), float(normal[1]), float(normal[2])])
            raw_normals.append((unit_n[0], unit_n[1], unit_n[2]))
            tangent = corner.get("tangent")
            if not _is_finite_vec(tangent, 4):
                raise AssetIoError("Surface face {!r} corner {} has invalid tangent.".format(fid, c_idx))
            ortho_t = _orthogonal_tangent(
                unit_n,
                [float(tangent[0]), float(tangent[1]), float(tangent[2])],
                float(tangent[3]),
            )
            raw_tangents.append((ortho_t[0], ortho_t[1], ortho_t[2], ortho_t[3]))

    return {
        "obj_id": obj_id,
        "vertex_ids": vertex_ids,
        "face_ids": face_ids,
        "points": points,
        "face_indices": face_indices,
        "vertex_map": vertex_map,
        "face_map": face_map,
        "sets": sets,
        "uv_sharing_mode": uv_sharing_mode,
        "uv_corners": uv_corners,
        "raw_normals": raw_normals,
        "raw_tangents": raw_tangents,
        "face_charts": face_charts,
        "surface_limits": {
            "max_density_change": surface.get("max_density_change", 0.025),
            "max_normal_deg": surface.get("max_normal_deg", 5.0),
            "texel_weight_m": surface.get("texel_weight_m", 0.0001),
        },
        "source_subsets": source_subsets,
        "by_material": by_material,
    }


def write_usd_result_layer(
    source_path: Path,
    result_report: Dict[str, Any],
    output_layer_path: Path,
) -> Dict[str, Any]:
    """Write a non-mutating USD result layer with a relative sublayer path.

    The source layer file hash is checked before and after authoring.
    - Identity/points-only reports (`after.faces == source_faces` and no collapses)
      use `points_only_override`.
    - Non-zero LOD reports with validated `attributes.fields.surface` reauthor
      output topology, positions, indexed per-corner UV sets, corner normals,
      corner tangents, and `materialBind` subsets using `nonzero_lod_reauthor`.
    Unresolved remap entries, missing surface attributes, skin weights, and
    morph targets are explicitly refused rather than silently dropped.
    """
    Gf, Sdf, Usd, UsdGeom, UsdShade = _require_pxr()

    source_path = Path(source_path).resolve()
    output_layer_path = Path(output_layer_path).resolve()
    source_sha_before = file_sha256(source_path)

    source_stage = Usd.Stage.Open(str(source_path))
    if source_stage is None:
        raise AssetIoError("Failed to open source USD stage: {}".format(source_path))

    source_mesh_prim = _find_single_mesh(source_stage, UsdGeom)
    source_counts = list(UsdGeom.Mesh(source_mesh_prim).GetFaceVertexCountsAttr().Get() or [])
    obj = result_report["object"]
    after_faces = int(result_report.get("after", {}).get("faces", len(obj.get("faces", []))))
    collapses = list(result_report.get("collapses", []) or [])
    is_nonzero_lod = after_faces != len(source_counts) or bool(collapses)

    validated_lod: Optional[Dict[str, Any]] = None
    if is_nonzero_lod:
        validated_lod = _validate_lod_report(
            source_stage,
            source_mesh_prim,
            result_report,
            after_faces,
            UsdGeom,
            UsdShade,
        )

    output_layer_path.parent.mkdir(parents=True, exist_ok=True)
    if output_layer_path.exists():
        output_layer_path.unlink()

    rel_sublayer = _relative_posix_asset_path(output_layer_path.parent, source_path)

    stage = Usd.Stage.CreateNew(str(output_layer_path))
    root_layer = stage.GetRootLayer()
    root_layer.subLayerPaths.append(rel_sublayer)
    UsdGeom.SetStageMetersPerUnit(stage, float(UsdGeom.GetStageMetersPerUnit(source_stage)))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
    default_prim = source_stage.GetDefaultPrim()
    if default_prim:
        stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
    stage.SetEditTarget(Usd.EditTarget(root_layer))

    mesh_prim = stage.OverridePrim(str(source_mesh_prim.GetPath()))
    usd_mesh = UsdGeom.Mesh(mesh_prim)
    stop_reason = str(result_report.get("stop_reason", "unknown"))

    if not is_nonzero_lod:
        writer_mode = "points_only_override"
        usd_mesh.GetPointsAttr().Set([Gf.Vec3f(*v["position"]) for v in obj["vertices"]])
        mesh_prim.SetCustomDataByKey("dcc_compute:stop_reason", stop_reason)
        mesh_prim.SetCustomDataByKey("dcc_compute:after_faces", after_faces)
        mesh_prim.SetCustomDataByKey("dcc_compute:writer_mode", writer_mode)
        mesh_prim.SetCustomDataByKey("dcc_compute:source_sublayer_rel", rel_sublayer)
    else:
        assert validated_lod is not None
        writer_mode = "nonzero_lod_reauthor"
        source_revision = str(source_mesh_prim.GetCustomDataByKey("dcc_compute:revision") or "unknown")
        output_revision = str(result_report.get("revision") or source_revision)
        sampled_dev = result_report.get("sampled_deviation", {})
        max_dev_m = sampled_dev.get("max_m") if isinstance(sampled_dev, dict) else None

        usd_mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in validated_lod["points"]])
        usd_mesh.GetFaceVertexCountsAttr().Set([3] * after_faces)
        usd_mesh.GetFaceVertexIndicesAttr().Set(validated_lod["face_indices"])

        primvars = UsdGeom.PrimvarsAPI(usd_mesh)
        for set_idx, uv_set in enumerate(validated_lod["sets"]):
            set_name = uv_set["name"]
            force_split = validated_lod["uv_sharing_mode"].get(set_name) == "split_coincident"
            uv_table, uv_indices = _dedup_table(validated_lod["uv_corners"][set_idx], force_split=force_split)
            pv = primvars.CreatePrimvar(set_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            pv.Set([Gf.Vec2f(u, v) for u, v in uv_table])
            pv.SetIndices(uv_indices)
            pv.GetAttr().SetCustomDataByKey("dcc_compute:size_px", json.dumps(list(uv_set["size_px"])))
            pv.GetAttr().SetCustomDataByKey(
                "dcc_compute:sharing_mode",
                "split_coincident" if force_split else "shared",
            )

        n_table, n_indices = _dedup_table(validated_lod["raw_normals"], force_split=False)
        npv = primvars.CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
        npv.Set([Gf.Vec3f(*n) for n in n_table])
        npv.SetIndices(n_indices)

        t_table, t_indices = _dedup_table(validated_lod["raw_tangents"], force_split=False)
        tpv = primvars.CreatePrimvar("tangents", Sdf.ValueTypeNames.Float4Array, UsdGeom.Tokens.faceVarying)
        tpv.Set([Gf.Vec4f(*t) for t in t_table])
        tpv.SetIndices(t_indices)

        for mat_id, src_subset in sorted(validated_lod["source_subsets"].items()):
            subset_prim = stage.OverridePrim(str(src_subset.GetPath()))
            subset = UsdGeom.Subset(subset_prim)
            subset.GetIndicesAttr().Set(validated_lod["by_material"].get(mat_id, []))

        mesh_prim.SetCustomDataByKey("dcc_compute:writer_mode", writer_mode)
        mesh_prim.SetCustomDataByKey("dcc_compute:revision", output_revision)
        mesh_prim.SetCustomDataByKey("dcc_compute:source_revision", source_revision)
        mesh_prim.SetCustomDataByKey("dcc_compute:source_sha256", source_sha_before)
        mesh_prim.SetCustomDataByKey("dcc_compute:source_sublayer_rel", rel_sublayer)
        mesh_prim.SetCustomDataByKey("dcc_compute:stop_reason", stop_reason)
        mesh_prim.SetCustomDataByKey("dcc_compute:before_faces", len(source_counts))
        mesh_prim.SetCustomDataByKey("dcc_compute:after_faces", after_faces)
        mesh_prim.SetCustomDataByKey("dcc_compute:collapse_count", len(collapses))
        mesh_prim.SetCustomDataByKey("dcc_compute:vertex_ids", json.dumps(validated_lod["vertex_ids"]))
        mesh_prim.SetCustomDataByKey("dcc_compute:face_ids", json.dumps(validated_lod["face_ids"]))
        if validated_lod["vertex_map"] is not None:
            mesh_prim.SetCustomDataByKey("dcc_compute:vertex_map", json.dumps(validated_lod["vertex_map"]))
        if validated_lod["face_map"] is not None:
            mesh_prim.SetCustomDataByKey("dcc_compute:face_map", json.dumps(validated_lod["face_map"]))
        mesh_prim.SetCustomDataByKey("dcc_compute:uv_sets", json.dumps(validated_lod["sets"]))
        mesh_prim.SetCustomDataByKey("dcc_compute:face_charts", json.dumps(validated_lod["face_charts"]))
        mesh_prim.SetCustomDataByKey("dcc_compute:surface_limits", json.dumps(validated_lod["surface_limits"]))
        if isinstance(max_dev_m, (int, float)) and not isinstance(max_dev_m, bool) and math.isfinite(float(max_dev_m)):
            mesh_prim.SetCustomDataByKey("dcc_compute:sampled_deviation_max_m", float(max_dev_m))

    root_layer.Save()

    source_sha_after = file_sha256(source_path)
    if source_sha_before != source_sha_after:
        raise AssetIoError("Source USD asset was unexpectedly mutated during result layer write.")

    result: Dict[str, Any] = {
        "path": str(output_layer_path),
        "bytes": output_layer_path.stat().st_size,
        "sha256": file_sha256(output_layer_path),
        "source_sublayer_path": rel_sublayer,
        "writer_mode": writer_mode,
        "source_unchanged": True,
        "source_sha256": source_sha_after,
        "before_faces": len(source_counts),
        "after_faces": after_faces,
        "collapse_count": len(collapses),
    }
    if validated_lod is not None:
        result["material_face_counts"] = {
            mat_id: len(indices) for mat_id, indices in sorted(validated_lod["by_material"].items())
        }
        result["uv_sets"] = [s["name"] for s in validated_lod["sets"]]
    return result


def _collect_expected_texture_digests(stage: Any, UsdShade: Any) -> Dict[str, str]:
    """Collect authored SHA-256 expectations from material custom metadata."""
    expected: Dict[str, str] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        raw = prim.GetCustomDataByKey("dcc_compute:textures")
        if not raw:
            continue
        try:
            entries = json.loads(raw)
        except Exception:
            continue
        for entry in entries:
            digest = entry.get("sha256")
            if not digest:
                continue
            asset_path = entry.get("asset_path")
            if asset_path:
                expected[asset_path.replace("\\", "/")] = str(digest).lower()
            tex_id = entry.get("id")
            if tex_id:
                expected[str(tex_id)] = str(digest).lower()
    return expected


def _is_within_root(candidate: Path, root_dir: Path) -> bool:
    try:
        candidate.resolve().relative_to(root_dir.resolve())
        return True
    except ValueError:
        return False


def validate_usd_dependencies(
    usd_path: Path,
    root_dir: Optional[Path] = None,
    expected_digests: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Validate that a USD stage is relocatable and all dependencies resolve intact.

    Unlike calling ``Usd.Stage.Open`` alone (which still succeeds when texture
    files are missing or replaced), this checks:
    - Stage composition errors (broken references, payloads, sublayers; stages
      are opened with default ``LoadAll`` so loaded payloads are covered).
    - All sublayer, authored ``Sdf.AssetPath`` (including time-sampled), and
      ``dcc_compute:textures`` metadata ``asset_path`` entries are relative.
    - All resolved files exist on disk under ``root_dir``.
    - All non-layer texture assets match authored or caller-supplied SHA-256 digests
      (assets with no available digest are explicitly listed in ``unverified_assets``).
    """
    _, Sdf, Usd, _, UsdShade = _require_pxr()

    usd_path = Path(usd_path).resolve()
    root = Path(root_dir).resolve() if root_dir is not None else usd_path.parent

    if not usd_path.is_file():
        return {
            "stage_path": str(usd_path),
            "root_dir": str(root),
            "stage_open": False,
            "layers": [],
            "composition_errors": [],
            "resolved_assets": [],
            "unverified_assets": [],
            "missing_assets": [{"kind": "root_layer", "authored_path": str(usd_path)}],
            "absolute_dependencies": [],
            "escaped_assets": [],
            "digest_mismatches": [],
            "passed": False,
        }

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return {
            "stage_path": str(usd_path),
            "root_dir": str(root),
            "stage_open": False,
            "layers": [],
            "composition_errors": [],
            "resolved_assets": [],
            "unverified_assets": [],
            "missing_assets": [{"kind": "root_layer", "authored_path": str(usd_path)}],
            "absolute_dependencies": [],
            "escaped_assets": [],
            "digest_mismatches": [],
            "passed": False,
        }

    layers_info: List[Dict[str, Any]] = []
    composition_errors: List[Dict[str, Any]] = [
        {"error": str(err)} for err in (stage.GetCompositionErrors() or [])
    ]
    resolved_assets: List[Dict[str, Any]] = []
    unverified_assets: List[Dict[str, Any]] = []
    missing_assets: List[Dict[str, Any]] = []
    absolute_dependencies: List[Dict[str, Any]] = []
    escaped_assets: List[Dict[str, Any]] = []
    digest_mismatches: List[Dict[str, Any]] = []

    layer_stack = list(stage.GetLayerStack(includeSessionLayers=False))
    for layer in layer_stack:
        layer_real = Path(layer.realPath).resolve() if layer.realPath else None
        if layer_real is not None:
            if not _is_within_root(layer_real, root):
                escaped_assets.append(
                    {
                        "kind": "layer",
                        "resolved_path": str(layer_real),
                    }
                )
            layers_info.append(
                {
                    "relative_to_root": _relative_posix_asset_path(root, layer_real)
                    if _is_within_root(layer_real, root)
                    else str(layer_real),
                    "bytes": layer_real.stat().st_size if layer_real.is_file() else 0,
                    "sha256": file_sha256(layer_real) if layer_real.is_file() else None,
                }
            )
        for sub_rel in list(layer.subLayerPaths):
            if _is_non_relocatable_asset_path(sub_rel):
                absolute_dependencies.append(
                    {
                        "kind": "sublayer",
                        "owner": str(layer.identifier),
                        "authored_path": sub_rel,
                    }
                )
                continue
            if layer_real is None:
                missing_assets.append(
                    {
                        "kind": "sublayer",
                        "owner": str(layer.identifier),
                        "authored_path": sub_rel,
                    }
                )
                continue
            target = (layer_real.parent / sub_rel).resolve()
            if not target.is_file():
                missing_assets.append(
                    {
                        "kind": "sublayer",
                        "owner": _relative_posix_asset_path(root, layer_real)
                        if _is_within_root(layer_real, root)
                        else str(layer_real),
                        "authored_path": sub_rel,
                    }
                )
            elif not _is_within_root(target, root):
                escaped_assets.append(
                    {
                        "kind": "sublayer",
                        "authored_path": sub_rel,
                        "resolved_path": str(target),
                    }
                )

    authored_digests = _collect_expected_texture_digests(stage, UsdShade)
    caller_digests = {k.replace("\\", "/"): v.lower() for k, v in (expected_digests or {}).items()}
    seen_checked: set = set()

    def _validate_asset_ref(
        owner: str,
        raw_path: str,
        anchor_dir: Path,
        entry_sha: Optional[str] = None,
    ) -> None:
        if _is_non_relocatable_asset_path(raw_path):
            absolute_dependencies.append(
                {
                    "kind": "asset",
                    "owner": owner,
                    "authored_path": raw_path,
                }
            )
            return
        target = (anchor_dir / raw_path).resolve()
        if not target.is_file():
            missing_assets.append(
                {
                    "kind": "asset",
                    "owner": owner,
                    "authored_path": raw_path,
                }
            )
            return
        if not _is_within_root(target, root):
            escaped_assets.append(
                {
                    "kind": "asset",
                    "owner": owner,
                    "authored_path": raw_path,
                    "resolved_path": str(target),
                }
            )
            return

        rel_key = raw_path.replace("\\", "/")
        rel_to_root = _relative_posix_asset_path(root, target)
        dedup_key = (owner, rel_to_root)
        if dedup_key in seen_checked:
            return
        seen_checked.add(dedup_key)

        actual_sha = file_sha256(target)
        expected_sha = (
            caller_digests.get(rel_to_root)
            or caller_digests.get(rel_key)
            or caller_digests.get(target.name)
            or (entry_sha.lower() if entry_sha else None)
            or authored_digests.get(rel_key)
        )
        if expected_sha is not None and actual_sha != expected_sha:
            digest_mismatches.append(
                {
                    "kind": "asset",
                    "owner": owner,
                    "authored_path": raw_path,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                }
            )
            return

        record = {
            "owner": owner,
            "authored_path": raw_path,
            "relative_to_root": rel_to_root,
            "bytes": target.stat().st_size,
            "sha256": actual_sha,
        }
        if expected_sha is None:
            unverified_assets.append(record)
        else:
            resolved_assets.append(record)

    for prim in stage.Traverse():
        # 1. Authored Asset / AssetArray attributes (including time-sampled values)
        for attr in prim.GetAuthoredAttributes():
            type_name = attr.GetTypeName()
            if type_name not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                continue
            time_codes = [Usd.TimeCode.Default()] + list(attr.GetTimeSamples() or [])
            prop_stack = attr.GetPropertyStack()
            anchor_layer = prop_stack[0].layer if prop_stack else stage.GetRootLayer()
            anchor_real = Path(anchor_layer.realPath).resolve() if anchor_layer.realPath else usd_path
            for tc in time_codes:
                val = attr.Get(tc)
                if val is None:
                    continue
                asset_items = list(val) if type_name == Sdf.ValueTypeNames.AssetArray else [val]
                for item in asset_items:
                    raw_path = getattr(item, "path", "") or ""
                    _validate_asset_ref(str(attr.GetPath()), raw_path, anchor_real.parent)

        # 2. Metadata-declared texture files (catches copied textures not bound to a shader)
        if prim.IsA(UsdShade.Material):
            raw_meta = prim.GetCustomDataByKey("dcc_compute:textures")
            if not raw_meta:
                continue
            try:
                meta_entries = json.loads(raw_meta)
            except Exception:
                continue
            prim_stack = prim.GetPrimStack()
            anchor_layer = prim_stack[0].layer if prim_stack else stage.GetRootLayer()
            anchor_real = Path(anchor_layer.realPath).resolve() if anchor_layer.realPath else usd_path
            for entry in meta_entries:
                asset_path = entry.get("asset_path")
                if not asset_path:
                    continue
                tex_id = entry.get("id", "unknown")
                _validate_asset_ref(
                    "{}[dcc_compute:textures:{}]".format(prim.GetPath(), tex_id),
                    str(asset_path),
                    anchor_real.parent,
                    entry_sha=entry.get("sha256"),
                )

    passed = (
        not composition_errors
        and not missing_assets
        and not absolute_dependencies
        and not escaped_assets
        and not digest_mismatches
    )
    return {
        "stage_path": str(usd_path),
        "root_dir": str(root),
        "stage_open": True,
        "layers": layers_info,
        "composition_errors": composition_errors,
        "resolved_assets": resolved_assets,
        "unverified_assets": unverified_assets,
        "missing_assets": missing_assets,
        "absolute_dependencies": absolute_dependencies,
        "escaped_assets": escaped_assets,
        "digest_mismatches": digest_mismatches,
        "passed": passed,
    }


def _find_single_mesh(stage: Any, UsdGeom: Any) -> Any:
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    if len(meshes) != 1:
        raise AssetIoError("Expected exactly 1 UsdGeom.Mesh, found {}.".format(len(meshes)))
    return meshes[0]


def _check_refused_features(stage: Any) -> List[str]:
    """Explicitly detect unsupported rig/morph semantics and refuse them."""
    refusals: List[str] = []
    for prim in stage.Traverse():
        if prim.GetTypeName() == "BlendShape":
            refusals.append("morph_target_prim:{}".format(prim.GetPath()))
        for attr_name in ("skel:blendShapes", "skel:blendShapeWeights"):
            attr = prim.GetAttribute(attr_name)
            if attr and attr.HasAuthoredValueOpinion():
                refusals.append("{}:{}".format(attr_name, prim.GetPath()))
    return refusals


def read_usd_snapshot(usd_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Read a USD file into a `dcc-compute-mesh` decimate request + loss report."""
    _, _, Usd, UsdGeom, UsdShade = _require_pxr()

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise AssetIoError("Failed to open USD stage: {}".format(usd_path))

    refusals = _check_refused_features(stage)
    if refusals:
        raise AssetIoError("Refused unsupported USD semantics: {}".format(", ".join(refusals)))

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
        raise AssetIoError("Missing or invalid metersPerUnit on USD stage.")
    unit = "meters"
    up_axis = str(UsdGeom.GetStageUpAxis(stage))

    prim = _find_single_mesh(stage, UsdGeom)
    usd_mesh = UsdGeom.Mesh(prim)

    raw_points = list(usd_mesh.GetPointsAttr().Get() or [])
    counts = list(usd_mesh.GetFaceVertexCountsAttr().Get() or [])
    fv_indices = list(usd_mesh.GetFaceVertexIndicesAttr().Get() or [])
    if not raw_points or not counts or any(c != 3 for c in counts):
        raise AssetIoError("Only non-empty triangulated UsdGeom.Mesh inputs are supported in slice 1.")

    raw_vertex_ids = prim.GetCustomDataByKey("dcc_compute:vertex_ids")
    raw_face_ids = prim.GetCustomDataByKey("dcc_compute:face_ids")
    vertex_ids = json.loads(raw_vertex_ids) if raw_vertex_ids else ["v{}".format(i) for i in range(len(raw_points))]
    face_ids = json.loads(raw_face_ids) if raw_face_ids else ["t{}".format(i) for i in range(len(counts))]
    revision = str(prim.GetCustomDataByKey("dcc_compute:revision") or "usd-import-v1")

    uv_sets_raw = prim.GetCustomDataByKey("dcc_compute:uv_sets")
    primvars = UsdGeom.PrimvarsAPI(usd_mesh)
    if uv_sets_raw:
        sets = json.loads(uv_sets_raw)
    else:
        sets = []
        for pv in primvars.GetPrimvars():
            if str(pv.GetTypeName()) == "texCoord2f[]":
                sets.append({"name": pv.GetPrimvarName(), "size_px": [512, 512]})
    if not (1 <= len(sets) <= MAX_UV_SETS):
        raise AssetIoError("Expected 1..4 UV sets, got {}.".format(len(sets)))

    # Read indexed face-varying UV arrays and record sharing topology stats
    uv_per_set: List[List[List[float]]] = []
    uv_topology: Dict[str, Dict[str, Any]] = {}
    corner_count = len(fv_indices)
    for uv_set in sets:
        name = uv_set["name"]
        pv = primvars.GetPrimvar(name)
        if not pv or not pv.HasAuthoredValue():
            raise AssetIoError("Missing UV primvar {!r}.".format(name))
        vals = list(pv.Get() or [])
        if pv.IsIndexed():
            idx = list(pv.GetIndices() or [])
        else:
            idx = list(range(len(vals)))
        if len(idx) != corner_count:
            raise AssetIoError("UV primvar {!r} corner count mismatch.".format(name))
        expanded = [[float(vals[i][0]), float(vals[i][1])] for i in idx]
        uv_per_set.append(expanded)
        uv_topology[name] = {
            "unique_table_entries": len(vals),
            "corner_indices": idx,
            "is_indexed": bool(pv.IsIndexed()),
            "sharing_mode": str(pv.GetAttr().GetCustomDataByKey("dcc_compute:sharing_mode") or "unknown"),
        }

    # Read corner normals
    npv = primvars.GetPrimvar("normals")
    if npv and npv.HasAuthoredValue():
        n_vals = list(npv.Get() or [])
        n_idx = list(npv.GetIndices() or []) if npv.IsIndexed() else list(range(len(n_vals)))
        normals = [_unit_vec([float(n_vals[i][0]), float(n_vals[i][1]), float(n_vals[i][2])]) for i in n_idx]
    else:
        raise AssetIoError("Missing authored faceVarying `primvars:normals` on USD mesh.")

    # Read corner tangents
    tpv = primvars.GetPrimvar("tangents")
    if tpv and tpv.HasAuthoredValue():
        t_vals = list(tpv.Get() or [])
        t_idx = list(tpv.GetIndices() or []) if tpv.IsIndexed() else list(range(len(t_vals)))
        tangents = [
            _orthogonal_tangent(
                normals[c],
                [float(t_vals[i][0]), float(t_vals[i][1]), float(t_vals[i][2])],
                float(t_vals[i][3]),
            )
            for c, i in enumerate(t_idx)
        ]
    else:
        raise AssetIoError("Missing authored faceVarying `primvars:tangents` on USD mesh.")

    # Read materialBind subsets
    face_materials: Dict[str, str] = {}
    textures: Dict[str, List[Dict[str, str]]] = {}
    for subset in UsdGeom.Subset.GetGeomSubsets(usd_mesh, UsdGeom.Tokens.face, "materialBind"):
        mat_id = subset.GetPrim().GetName()
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
        if binding:
            mat_prim = binding.GetPrim()
            custom_id = mat_prim.GetCustomDataByKey("dcc_compute:material_id")
            if custom_id:
                mat_id = str(custom_id)
            tex_raw = mat_prim.GetCustomDataByKey("dcc_compute:textures")
            if tex_raw:
                textures[mat_id] = [
                    {
                        "id": entry["id"],
                        "uv_set": entry["uv_set"],
                        "sha256": entry["sha256"],
                    }
                    for entry in json.loads(tex_raw)
                ]
        for fi in list(subset.GetIndicesAttr().Get() or []):
            face_materials[face_ids[int(fi)]] = mat_id
    for fid in face_ids:
        if fid not in face_materials:
            raise AssetIoError("Face {!r} has no materialBind subset.".format(fid))
        textures.setdefault(face_materials[fid], [])

    charts_raw = prim.GetCustomDataByKey("dcc_compute:face_charts")
    charts_by_face = json.loads(charts_raw) if charts_raw else {}
    limits_raw = prim.GetCustomDataByKey("dcc_compute:surface_limits")
    limits = json.loads(limits_raw) if limits_raw else {
        "max_density_change": 0.025,
        "max_normal_deg": 5.0,
        "texel_weight_m": 0.0001,
    }

    faces_payload: List[Dict[str, Any]] = []
    surface_faces: Dict[str, Any] = {}
    cursor = 0
    for f_idx, fid in enumerate(face_ids):
        tri_indices = [int(fv_indices[cursor + k]) for k in range(3)]
        corners = []
        for k in range(3):
            c_idx = cursor + k
            corners.append(
                {
                    "uv": [uv_per_set[s][c_idx] for s in range(len(sets))],
                    "normal": normals[c_idx],
                    "tangent": tangents[c_idx],
                }
            )
        faces_payload.append({"id": fid, "vertices": tri_indices})
        surface_faces[fid] = {
            "charts": charts_by_face.get(fid, ["default_{}".format(s) for s in range(len(sets))]),
            "corners": corners,
        }
        cursor += 3

    request = {
        "schema_version": 1,
        "revision": revision,
        "unit": unit,
        "object": {
            "id": prim.GetName(),
            "transform_determinant": 1,
            "vertices": [
                {
                    "id": vertex_ids[i],
                    "position": [float(p[c]) * meters_per_unit for c in range(3)],
                }
                for i, p in enumerate(raw_points)
            ],
            "faces": faces_payload,
        },
        "target_faces": len(faces_payload),
        "max_collapses": 1,
        "max_deviation_m": 0.0001,
        "feature_angle_deg": 35.0,
        "protected_edges": [],
        "face_materials": face_materials,
        "attributes": {
            "surface": {
                "sets": sets,
                "textures": textures,
                "faces": surface_faces,
                "max_density_change": limits["max_density_change"],
                "max_normal_deg": limits["max_normal_deg"],
                "texel_weight_m": limits["texel_weight_m"],
            }
        },
    }

    loss_report = {
        "source_path": str(usd_path),
        "meters_per_unit": meters_per_unit,
        "up_axis": up_axis,
        "uv_topology": uv_topology,
        "supported_fields": CAPABILITY_CONTRACT["supported"],
        "baked_fields": ["material_shader_networks_host_retained"],
        "omitted_fields": [],
        "refused_fields": [],
    }
    return request, loss_report


def _canonical_triangle_key(
    request: Dict[str, Any],
    face: Dict[str, Any],
    tol_digits: int = 5,
    ignore_tangent: bool = False,
) -> Tuple[Any, ...]:
    """Build a renumbering-independent triangle key preserving winding."""
    verts = request["object"]["vertices"]
    surface = request["attributes"]["surface"]
    set_names = [s["name"] for s in surface["sets"]]
    set_order = sorted(range(len(set_names)), key=lambda i: set_names[i])
    mat_id = request["face_materials"][face["id"]]
    face_attr = surface["faces"][face["id"]]

    def rq(val: float) -> float:
        r = round(float(val), tol_digits)
        return 0.0 if r == 0.0 else r

    corners = []
    for k in range(3):
        pos = tuple(rq(x) for x in verts[face["vertices"][k]]["position"])
        c_attr = face_attr["corners"][k]
        normal = tuple(rq(x) for x in c_attr["normal"])
        uvs = tuple(tuple(rq(x) for x in c_attr["uv"][s]) for s in set_order)
        if ignore_tangent:
            corners.append((pos, normal, uvs))
        else:
            tangent = tuple(rq(x) for x in c_attr["tangent"])
            corners.append((pos, normal, tangent, uvs))

    # Pick minimum cyclic rotation to remain invariant to corner rotation while preserving winding.
    rotations = [
        tuple(corners[i:] + corners[:i])
        for i in range(3)
    ]
    return (mat_id, min(rotations))


def compare_corner_equivalence(
    reference: Dict[str, Any],
    candidate: Dict[str, Any],
    tol_digits: int = 5,
    ignore_tangent: bool = False,
) -> Dict[str, Any]:
    """Compare two mesh snapshots by renumbering-independent corner equivalence classes."""
    ref_tris = sorted(
        _canonical_triangle_key(reference, f, tol_digits=tol_digits, ignore_tangent=ignore_tangent)
        for f in reference["object"]["faces"]
    )
    cand_tris = sorted(
        _canonical_triangle_key(candidate, f, tol_digits=tol_digits, ignore_tangent=ignore_tangent)
        for f in candidate["object"]["faces"]
    )

    ref_corners = sorted(c for tri in ref_tris for c in tri[1])
    cand_corners = sorted(c for tri in cand_tris for c in tri[1])

    units_match = reference.get("unit") == candidate.get("unit")
    triangles_match = ref_tris == cand_tris
    corners_match = ref_corners == cand_corners

    # Count distinct equivalence classes across all corners
    ref_classes = set(ref_corners)
    cand_classes = set(cand_corners)

    return {
        "units_match": units_match,
        "triangles_match": triangles_match,
        "corners_match": corners_match,
        "equivalence_class_count_ref": len(ref_classes),
        "equivalence_class_count_cand": len(cand_classes),
        "face_count_ref": len(ref_tris),
        "face_count_cand": len(cand_tris),
        "passed": units_match and triangles_match and corners_match,
    }


def run_cli_identity_solve(cli_binary: Path, request: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Invoke `dcc-compute mesh decimate -` and report ABI 1 byte metrics."""
    payload = json.dumps(request, separators=(",", ":")).encode("utf-8")
    input_bytes = len(payload)
    if input_bytes > ABI_MAX_INPUT_BYTES:
        raise AssetIoError(
            "Serialized request ({} bytes) exceeds ABI 1 input limit ({} bytes).".format(
                input_bytes, ABI_MAX_INPUT_BYTES
            )
        )

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(Path(cli_binary).resolve(strict=True)), "mesh", "decimate", "-"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    solve_ms = (time.perf_counter() - t0) * 1000.0
    output_bytes = len(proc.stdout)
    if output_bytes > ABI_MAX_OUTPUT_BYTES:
        raise AssetIoError(
            "Serialized response ({} bytes) exceeds ABI 1 output limit ({} bytes).".format(
                output_bytes, ABI_MAX_OUTPUT_BYTES
            )
        )

    envelope = json.loads(proc.stdout.decode("utf-8"))
    return envelope, {
        "solve_ms": round(solve_ms, 3),
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "abi_input_limit_bytes": ABI_MAX_INPUT_BYTES,
        "abi_output_limit_bytes": ABI_MAX_OUTPUT_BYTES,
        "within_abi_limits": input_bytes <= ABI_MAX_INPUT_BYTES and output_bytes <= ABI_MAX_OUTPUT_BYTES,
    }


def measure_identity_roundtrip(
    cli_binary: Path,
    work_dir: Path,
    texture_files: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Run full zero-reduction USD round-trip with separate decode/solve/write metrics."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    source_usd = work_dir / "source" / "identity_source.usda"
    result_usd = work_dir / "identity_result_layer.usda"

    fixture = build_identity_fixture()

    tracemalloc.start()
    t_write0 = time.perf_counter()
    source_info = write_usd_asset(fixture, source_usd, texture_files=texture_files)
    source_write_ms = (time.perf_counter() - t_write0) * 1000.0

    t_decode = time.perf_counter()
    decoded_req, loss_report = read_usd_snapshot(source_usd)
    decode_ms = (time.perf_counter() - t_decode) * 1000.0

    envelope, solve_metrics = run_cli_identity_solve(cli_binary, decoded_req)
    report = envelope["report"]

    t_write1 = time.perf_counter()
    result_info = write_usd_result_layer(source_usd, report, result_usd)
    result_write_ms = (time.perf_counter() - t_write1) * 1000.0
    _, peak_python_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    equiv_fixture_vs_decoded = compare_corner_equivalence(fixture, decoded_req)
    solver_snapshot = {
        "unit": report.get("unit", decoded_req["unit"]),
        "object": report["object"],
        "face_materials": decoded_req["face_materials"],
        "attributes": report["attributes"]["fields"],
    }
    equiv_decoded_vs_solver = compare_corner_equivalence(decoded_req, solver_snapshot)

    # Verify result layer preserves source layer unchanged, keeps authored UV/normal topology,
    # and passes relocatable dependency integrity checks.
    _, result_loss = read_usd_snapshot(result_usd)
    dep_validation = validate_usd_dependencies(result_usd, root_dir=work_dir)

    return {
        "capability_contract": CAPABILITY_CONTRACT,
        "source_usd": source_info,
        "result_layer_usd": result_info,
        "dependency_validation": dep_validation,
        "metrics": {
            "decode_ms": round(decode_ms, 3),
            "solve_ms": solve_metrics["solve_ms"],
            "write_source_ms": round(source_write_ms, 3),
            "write_result_layer_ms": round(result_write_ms, 3),
            "peak_python_bytes": peak_python_bytes,
            **{k: solve_metrics[k] for k in ("input_bytes", "output_bytes", "abi_input_limit_bytes", "abi_output_limit_bytes", "within_abi_limits")},
        },
        "identity_checks": {
            "stop_reason": report["stop_reason"],
            "collapses": report.get("collapses", []),
            "fixture_vs_decoded": equiv_fixture_vs_decoded,
            "decoded_vs_solver": equiv_decoded_vs_solver,
            "uv_topology_source": loss_report["uv_topology"],
            "uv_topology_result_layer": result_loss["uv_topology"],
            "source_sha256_unchanged": result_info["source_unchanged"],
            "source_sublayer_path": result_info["source_sublayer_path"],
            "dependencies_valid": dep_validation["passed"],
        },
        "passed": (
            report["stop_reason"] == "target_reached"
            and report["after"]["faces"] == 2
            and equiv_fixture_vs_decoded["passed"]
            and equiv_decoded_vs_solver["passed"]
            and result_info["source_unchanged"]
            and not _is_non_relocatable_asset_path(result_info["source_sublayer_path"])
            and dep_validation["passed"]
            and solve_metrics["within_abi_limits"]
            and loss_report["uv_topology"]["UVMap"]["unique_table_entries"] == 4
            and loss_report["uv_topology"]["Lightmap"]["unique_table_entries"] == 6
        ),
    }
