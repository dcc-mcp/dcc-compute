"""Optional OpenUSD UsdSkel + BlendShape interop adapter for dcc-compute-mesh.

Adapts rigged, animated, and morph-target USD stages into the existing versioned
`dcc-compute-mesh::decimate` contract (`surface::Surface`, `skin::Skin`, and
`morph::Morph`) without changing Rust kernels, transport-only CLI builds, or
existing static USD behavior in `usd_asset_io.py`.

Requires an optional OpenUSD runtime (`pxr` from `usd-core` or a DCC host).
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from usd_asset_io import (
    DEFAULT_GRID_TEXTURE_PATH,
    MAX_UV_SETS,
    AssetIoError,
    _author_preview_texture_network,
    _dedup_table,
    _is_finite_vec,
    _orthogonal_tangent,
    _relative_posix_asset_path,
    _unit_vec,
    _unit_scale_to_meters,
    file_sha256,
)

RIG_CAPABILITY_CONTRACT: Dict[str, Any] = {
    "adapter": "usd_skel_io",
    "schema_version": 1,
    "target_contract": "dcc-compute-mesh::decimate",
    "supported": [
        "units_meters_per_unit",
        "rigid_parent_first_skeleton",
        "bind_and_inverse_bind_matrices",
        "normalized_vertex_skin_weights",
        "time_sampled_skel_animation_poses",
        "sparse_morph_targets_with_normal_deltas",
        "time_sampled_blend_shape_weights",
        "per_corner_uv_sets_1_to_4",
        "per_corner_normals",
        "per_corner_tangents_with_sign",
        "material_subsets_with_preview_texture",
        "non_mutating_rigged_result_sublayer",
        "rigged_nonzero_lod_reauthoring",
    ],
    "baked": [
        "material_shader_networks_host_retained",
    ],
    "omitted": [
        "host_viewport_display_settings",
        "unmapped_prim_custom_metadata",
    ],
    "refused": [
        "non_rigid_bind_transforms",
        "negative_transform_determinant",
        "unnormalized_or_out_of_range_skin_weights",
        "non_parent_first_joint_ordering",
        "multiple_skeletons_or_meshes",
        "missing_morph_offsets_for_lod_output",
        "unresolved_remap_entries",
        "omitted_source_uv_sets",
    ],
    "writer_limitations": {
        "result_layer_modes": [
            "rigged_points_only_override",
            "rigged_nonzero_lod_reauthor",
        ],
        "skin_weight_reauthoring": True,
        "morph_target_reauthoring": True,
        "animation_source_retargeting": "inherited_from_immutable_source_sublayer",
    },
}


def _require_pxr_skel() -> Tuple[Any, Any, Any, Any, Any, Any]:
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel  # type: ignore
    except ImportError as exc:
        raise AssetIoError(
            "OpenUSD runtime (pxr with UsdSkel) is not installed; install optional "
            "usd-core or run inside an OpenUSD-enabled host."
        ) from exc
    return Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel


# ---------------------------------------------------------------------------
# Rigid transform & linear blend skinning math (mirrors skinning.rs)
# ---------------------------------------------------------------------------


def transform_point(m: Sequence[Sequence[float]], p: Sequence[float]) -> List[float]:
    """Apply a row-major 3x4 affine transform to a 3D point (matches skinning.rs)."""
    return [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]


def mat3x4_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    """Compose two row-major 3x4 affine transforms: (a * b)(p) = a(b(p))."""
    out: List[List[float]] = []
    for r in range(3):
        row = [
            a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
            for c in range(3)
        ]
        t = a[r][0] * b[0][3] + a[r][1] * b[1][3] + a[r][2] * b[2][3] + a[r][3]
        row.append(t)
        out.append(row)
    return out


def mat3x4_rigid_inverse(m: Sequence[Sequence[float]]) -> List[List[float]]:
    """Invert a rigid row-major 3x4 affine transform: [R^T | -R^T * t]."""
    rt = [[m[c][r] for c in range(3)] for r in range(3)]
    t = [m[0][3], m[1][3], m[2][3]]
    inv_t = [-(rt[r][0] * t[0] + rt[r][1] * t[1] + rt[r][2] * t[2]) for r in range(3)]
    return [rt[r] + [inv_t[r]] for r in range(3)]


def mat3x4_from_rot_y(angle_deg: float, translation: Sequence[float] = (0.0, 0.0, 0.0)) -> List[List[float]]:
    """Build a rigid row-major 3x4 transform rotating around +Y by angle_deg."""
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return [
        [c, 0.0, s, float(translation[0])],
        [0.0, 1.0, 0.0, float(translation[1])],
        [-s, 0.0, c, float(translation[2])],
    ]


def mat3x4_from_rot_x(angle_deg: float, translation: Sequence[float] = (0.0, 0.0, 0.0)) -> List[List[float]]:
    """Build a rigid row-major 3x4 transform rotating around +X by angle_deg."""
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return [
        [1.0, 0.0, 0.0, float(translation[0])],
        [0.0, c, -s, float(translation[1])],
        [0.0, s, c, float(translation[2])],
    ]


def mat3x4_identity() -> List[List[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]


def is_rigid_transform(m: Sequence[Sequence[float]], eps: float = 1e-6) -> bool:
    if len(m) != 3 or any(len(row) != 4 for row in m):
        return False
    for row in m:
        for v in row:
            if not math.isfinite(float(v)) or abs(float(v)) > 1e6:
                return False
    r0 = [m[0][0], m[0][1], m[0][2]]
    r1 = [m[1][0], m[1][1], m[1][2]]
    r2 = [m[2][0], m[2][1], m[2][2]]

    def _dot(a: Sequence[float], b: Sequence[float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def _cross(a: Sequence[float], b: Sequence[float]) -> List[float]:
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    def _len(a: Sequence[float]) -> float:
        return math.sqrt(_dot(a, a))

    for r in (r0, r1, r2):
        if abs(_len(r) - 1.0) > eps:
            return False
    if abs(_dot(r0, r1)) > eps:
        return False
    c01 = _cross(r0, r1)
    diff = [c01[i] - r2[i] for i in range(3)]
    return _len(diff) <= eps


def round_trip_error(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    probes = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    best = 0.0
    for p in probes:
        q = transform_point(b, transform_point(a, p))
        err = math.sqrt(sum((q[i] - p[i]) ** 2 for i in range(3)))
        if err > best:
            best = err
    return best


def mat3x4_to_usd_matrix4d(m: Sequence[Sequence[float]], Gf: Any) -> Any:
    """Convert row-major column-vector 3x4 affine to USD row-vector Matrix4d."""
    return Gf.Matrix4d(
        m[0][0], m[1][0], m[2][0], 0.0,
        m[0][1], m[1][1], m[2][1], 0.0,
        m[0][2], m[1][2], m[2][2], 0.0,
        m[0][3], m[1][3], m[2][3], 1.0,
    )


def usd_matrix4d_to_mat3x4(mat: Any) -> List[List[float]]:
    """Convert USD row-vector Matrix4d to row-major column-vector 3x4 affine."""
    return [
        [float(mat[0][0]), float(mat[1][0]), float(mat[2][0]), float(mat[3][0])],
        [float(mat[0][1]), float(mat[1][1]), float(mat[2][1]), float(mat[3][1])],
        [float(mat[0][2]), float(mat[1][2]), float(mat[2][2]), float(mat[3][2])],
    ]


def _mat3x4_to_quatf_and_translation(m: Sequence[Sequence[float]], Gf: Any) -> Tuple[Any, Any, Any]:
    usd_m = mat3x4_to_usd_matrix4d(m, Gf)
    rot_m = Gf.Matrix3d(
        float(usd_m[0][0]), float(usd_m[0][1]), float(usd_m[0][2]),
        float(usd_m[1][0]), float(usd_m[1][1]), float(usd_m[1][2]),
        float(usd_m[2][0]), float(usd_m[2][1]), float(usd_m[2][2]),
    )
    q = rot_m.ExtractRotation().GetQuat()
    quatf = Gf.Quatf(float(q.GetReal()), float(q.GetImaginary()[0]), float(q.GetImaginary()[1]), float(q.GetImaginary()[2]))
    trans = Gf.Vec3f(float(m[0][3]), float(m[1][3]), float(m[2][3]))
    scale = Gf.Vec3h(1.0, 1.0, 1.0)
    return trans, quatf, scale


def _usd_trs_to_mat3x4(trans: Sequence[float], quat: Any, scale: Sequence[float], Gf: Any) -> List[List[float]]:
    sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])
    if any(abs(s - 1.0) > 1e-5 for s in (sx, sy, sz)):
        raise AssetIoError("Non-rigid animation scale refused: ({}, {}, {}).".format(sx, sy, sz))
    w = float(quat.GetReal())
    imag = quat.GetImaginary()
    x, y, z = float(imag[0]), float(imag[1]), float(imag[2])
    qlen = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(qlen) or abs(qlen - 1.0) > 1e-5:
        raise AssetIoError("Non-unit animation quaternion refused (len={}).".format(qlen))
    # Re-normalize float32 Quatf in float64 to satisfy strict 1e-8 rigid checks.
    w, x, y, z = w / qlen, x / qlen, y / qlen, z / qlen
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return [
        [r00, r01, r02, float(trans[0])],
        [r10, r11, r12, float(trans[1])],
        [r20, r21, r22, float(trans[2])],
    ]


def evaluate_lbs_points(
    request: Dict[str, Any],
    joint_world: Sequence[Sequence[Sequence[float]]],
    morph_weights: Optional[Dict[str, float]] = None,
) -> List[List[float]]:
    """Evaluate posed vertex positions (morph deltas then LBS, matching USD Skel)."""
    obj = request["object"]
    skin = request["attributes"]["skin"]
    morphs = request["attributes"].get("morphs", [])
    joints = skin["joints"]
    weights_map = skin["weights"]

    mw = morph_weights or {}
    out: List[List[float]] = []
    for v in obj["vertices"]:
        vid = v["id"]
        p = [float(v["position"][0]), float(v["position"][1]), float(v["position"][2])]
        for shape in morphs:
            w = float(mw.get(shape["id"], 0.0))
            if w != 0.0:
                delta = shape["offsets_m"].get(vid)
                if delta:
                    p[0] += w * float(delta[0])
                    p[1] += w * float(delta[1])
                    p[2] += w * float(delta[2])
        w_row = weights_map[vid]
        blended = [0.0, 0.0, 0.0]
        for j_idx, weight in enumerate(w_row):
            if weight > 0.0:
                local_p = transform_point(joints[j_idx]["inverse_bind"], p)
                posed_p = transform_point(joint_world[j_idx], local_p)
                blended[0] += weight * posed_p[0]
                blended[1] += weight * posed_p[1]
                blended[2] += weight * posed_p[2]
        out.append(blended)
    return out


# ---------------------------------------------------------------------------
# Bidirectional sampled point-to-triangle geometric error budget
# ---------------------------------------------------------------------------


def _point_to_triangle_dist(p: Sequence[float], a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Exact closest-point distance from point p to triangle (a, b, c) in R^3."""
    def _sub(u: Sequence[float], v: Sequence[float]) -> List[float]:
        return [u[0] - v[0], u[1] - v[1], u[2] - v[2]]

    def _dot(u: Sequence[float], v: Sequence[float]) -> float:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def _dist(u: Sequence[float], v: Sequence[float]) -> float:
        return math.sqrt((u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2 + (u[2] - v[2]) ** 2)

    ab = _sub(b, a)
    ac = _sub(c, a)
    ap = _sub(p, a)
    d1 = _dot(ab, ap)
    d2 = _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _dist(p, a)

    bp = _sub(p, b)
    d3 = _dot(ab, bp)
    d4 = _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _dist(p, b)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        proj = [a[i] + v * ab[i] for i in range(3)]
        return _dist(p, proj)

    cp = _sub(p, c)
    d5 = _dot(ab, cp)
    d6 = _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _dist(p, c)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        proj = [a[i] + w * ac[i] for i in range(3)]
        return _dist(p, proj)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        proj = [b[i] + w * (c[i] - b[i]) for i in range(3)]
        return _dist(p, proj)

    denom = va + vb + vc
    if abs(denom) <= 1e-18:
        return _dist(p, a)
    v = vb / denom
    w = vc / denom
    proj = [a[i] + v * ab[i] + w * ac[i] for i in range(3)]
    return _dist(p, proj)


def _sample_triangle_points(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> List[List[float]]:
    bary = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    )
    return [[u * a[i] + v * b[i] + w * c[i] for i in range(3)] for u, v, w in bary]


def surface_deviation_m(
    ref_points: Sequence[Sequence[float]],
    ref_faces: Sequence[Sequence[int]],
    cand_points: Sequence[Sequence[float]],
    cand_faces: Sequence[Sequence[int]],
) -> Dict[str, float]:
    """Compute symmetric sampled Hausdorff & mean surface distance in meters."""
    def _one_way(src_pts: Sequence[Sequence[float]], src_faces: Sequence[Sequence[int]],
                 dst_pts: Sequence[Sequence[float]], dst_faces: Sequence[Sequence[int]]) -> Tuple[float, float]:
        max_d = 0.0
        sum_d = 0.0
        count = 0
        for f in src_faces:
            samples = _sample_triangle_points(src_pts[f[0]], src_pts[f[1]], src_pts[f[2]])
            for sp in samples:
                best = float("inf")
                for df in dst_faces:
                    d = _point_to_triangle_dist(sp, dst_pts[df[0]], dst_pts[df[1]], dst_pts[df[2]])
                    if d < best:
                        best = d
                if best > max_d:
                    max_d = best
                sum_d += best
                count += 1
        return max_d, (sum_d / count if count else 0.0)

    fwd_max, fwd_mean = _one_way(ref_points, ref_faces, cand_points, cand_faces)
    bwd_max, bwd_mean = _one_way(cand_points, cand_faces, ref_points, ref_faces)
    return {
        "max_m": max(fwd_max, bwd_max),
        "mean_m": 0.5 * (fwd_mean + bwd_mean),
        "ref_to_cand_max_m": fwd_max,
        "cand_to_ref_max_m": bwd_max,
    }


# ---------------------------------------------------------------------------
# Synthetic rigged + animated + morph fixture
# ---------------------------------------------------------------------------


def build_rigged_fixture(
    object_id: str = "rigged_strip",
    revision: str = "interop-rigged-v1",
    nx: int = 6,
    ny: int = 2,
    target_faces: int = 16,
    max_collapses: int = 10,
    max_deviation_m: float = 0.05,
    max_normal_deg: float = 35.0,
) -> Dict[str, Any]:
    """Build a synthetic rigged, animated, morphed, textured triangulated strip.

    - 2 joints (`root` -> `tip`), parent-first rigid bind transforms.
    - Nontrivial smooth weights blending across the bend region (max 2 influences).
    - 2 named UV sets (`UVMap` shared, `Lightmap` split coincident).
    - 2 materials (`mat_a`, `mat_b`) split along x midline.
    - 2 objective animation poses (rest + bend) + 1 held-out pose (deep bend + twist).
    - 1 sparse component-local morph target (`bend_bulge`) with normal deltas.
    """
    length = 1.2
    width = 0.4
    vertices: List[Dict[str, Any]] = []
    positions: List[Tuple[float, float, float]] = []
    weights: Dict[str, List[float]] = {}
    morph_offsets: Dict[str, List[float]] = {}
    morph_normals: Dict[str, List[float]] = {}

    for j in range(ny + 1):
        v_norm = float(j) / float(ny)
        y = -0.5 * width + width * v_norm
        for i in range(nx + 1):
            u_norm = float(i) / float(nx)
            x = -0.5 * length + length * u_norm
            z = 0.0
            vid = "v{}".format(j * (nx + 1) + i)
            vertices.append({"id": vid, "position": [x, y, z]})
            positions.append((x, y, z))

            # Smooth blend between joint 0 (root) and joint 1 (tip) across center.
            t_blend = max(0.0, min(1.0, (u_norm - 0.15) / 0.70))
            w_tip = round(3.0 * t_blend * t_blend - 2.0 * t_blend * t_blend * t_blend, 6)
            w_root = round(1.0 - w_tip, 6)
            weights[vid] = [w_root, w_tip]

            # Sparse localized morph target around the center bend region.
            bulge = math.sin(math.pi * u_norm) * math.cos(0.5 * math.pi * (v_norm - 0.5))
            dz = 0.04 * (bulge ** 2)
            if abs(dz) > 1e-4:
                morph_offsets[vid] = [0.0, 0.0, round(dz, 6)]
                morph_normals[vid] = [0.0, 0.0, round(0.1 * bulge, 6)]

    faces: List[Dict[str, Any]] = []
    face_materials: Dict[str, str] = {}
    surface_faces: Dict[str, Any] = {}
    n_up = [0.0, 0.0, 1.0]
    t_up = _orthogonal_tangent(n_up, [1.0, 0.0, 0.0], 1.0)
    f_idx = 0
    for j in range(ny):
        for i in range(nx):
            v00 = j * (nx + 1) + i
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            mat_id = "mat_a" if i < nx // 2 else "mat_b"
            for tri in ([v00, v10, v11], [v00, v11, v01]):
                fid = "t{}".format(f_idx)
                f_idx += 1
                faces.append({"id": fid, "vertices": tri})
                face_materials[fid] = mat_id
                corners = []
                for vi in tri:
                    px, py, _ = positions[vi]
                    u0 = (px + 0.5 * length) / length
                    v0 = (py + 0.5 * width) / width
                    u1 = 0.1 + 0.8 * u0
                    v1 = 0.1 + 0.8 * v0
                    corners.append({
                        "uv": [[u0, v0], [u1, v1]],
                        "normal": n_up,
                        "tangent": t_up,
                    })
                surface_faces[fid] = {
                    "charts": ["main", "light"],
                    "corners": corners,
                }

    # Parent-first rigid skeleton
    root_bind = mat3x4_from_rot_y(0.0, (-0.3, 0.0, 0.0))
    tip_bind = mat3x4_from_rot_y(0.0, (0.3, 0.0, 0.0))
    joints = [
        {
            "id": "root",
            "parent": None,
            "bind": root_bind,
            "inverse_bind": mat3x4_rigid_inverse(root_bind),
        },
        {
            "id": "tip",
            "parent": "root",
            "bind": tip_bind,
            "inverse_bind": mat3x4_rigid_inverse(tip_bind),
        },
    ]

    def _pose_world(root_y_deg: float, tip_y_deg: float, tip_x_deg: float = 0.0) -> List[List[List[float]]]:
        r_world = mat3x4_from_rot_y(root_y_deg, (-0.3, 0.0, 0.0))
        local_tip = mat3x4_mul(mat3x4_from_rot_x(tip_x_deg), mat3x4_from_rot_y(tip_y_deg, (0.6, 0.0, 0.0)))
        t_world = mat3x4_mul(r_world, local_tip)
        return [r_world, t_world]

    clip_digest = "a" * 64
    poses = [
        {
            "id": "rest",
            "time_s": 0.0,
            "clip": "bend_test",
            "objective": True,
            "joint_world": _pose_world(0.0, 0.0, 0.0),
        },
        {
            "id": "bend_mid",
            "time_s": 0.5,
            "clip": "bend_test",
            "objective": True,
            "joint_world": _pose_world(5.0, 25.0, 0.0),
        },
        {
            "id": "bend_heldout",
            "time_s": 1.0,
            "clip": "bend_test",
            "objective": False,
            "joint_world": _pose_world(-8.0, 42.0, 12.0),
        },
    ]

    # Time-sampled blend shape weights aligned with pose time_s (24 fps).
    blend_shape_weights_by_time = {
        0.0: 0.0,
        0.5: 1.0,
        1.0: 0.5,
    }

    return {
        "schema_version": 1,
        "revision": revision,
        "unit": "meters",
        "object": {
            "id": object_id,
            "transform_determinant": 1,
            "vertices": vertices,
            "faces": faces,
        },
        "target_faces": target_faces,
        "max_collapses": max_collapses,
        "max_deviation_m": max_deviation_m,
        "feature_angle_deg": 35.0,
        "simplify_boundary": True,
        "protected_edges": [],
        "face_materials": face_materials,
        "attributes": {
            "surface": {
                "sets": [
                    {"name": "UVMap", "size_px": [512, 512]},
                    {"name": "Lightmap", "size_px": [256, 256]},
                ],
                "textures": {
                    "mat_a": [{"id": "albedo_a", "uv_set": "UVMap", "sha256": "1" * 64}],
                    "mat_b": [{"id": "albedo_b", "uv_set": "UVMap", "sha256": "2" * 64}],
                },
                "faces": surface_faces,
                "max_density_change": 0.35,
                "max_normal_deg": max_normal_deg,
                "texel_weight_m": 0.0001,
            },
            "skin": {
                "joints": joints,
                "clips": {"bend_test": clip_digest},
                "poses": poses,
                "weights": weights,
                "locked_vertices": [],
                "max_influences": 2,
                "max_deviation_m": max_deviation_m,
                "pose_weight": 1.0,
                "export_weight_floor": 0.0,
            },
            "morphs": [
                {
                    "id": "bend_bulge",
                    "component_id": object_id,
                    "offsets_m": morph_offsets,
                    "normal_deltas": morph_normals,
                    "max_deviation_m": max_deviation_m,
                    "weight": 1.0,
                }
            ],
        },
        "_interop_meta": {
            "up_axis": "Z",
            "fps": 24.0,
            "uv_sharing_mode": {
                "UVMap": "shared",
                "Lightmap": "split_coincident",
            },
            "blend_shape_weights_by_time": blend_shape_weights_by_time,
        },
    }


# ---------------------------------------------------------------------------
# Joint path helpers
# ---------------------------------------------------------------------------


def _joint_usd_paths(joints: Sequence[Dict[str, Any]]) -> List[str]:
    by_id: Dict[str, str] = {}
    paths: List[str] = []
    for j in joints:
        jid = j["id"]
        parent = j.get("parent")
        if parent is None:
            path = jid
        else:
            if parent not in by_id:
                raise AssetIoError("Joint {!r} references unknown/non-prior parent {!r}.".format(jid, parent))
            path = "{}/{}".format(by_id[parent], jid)
        by_id[jid] = path
        paths.append(path)
    return paths


def _pack_skin_primvars(
    vertex_ids: Sequence[str],
    weights_map: Dict[str, List[float]],
    max_influences: int,
) -> Tuple[List[int], List[float]]:
    indices_flat: List[int] = []
    weights_flat: List[float] = []
    for vid in vertex_ids:
        row = weights_map.get(vid)
        if row is None:
            raise AssetIoError("Missing skin weight row for vertex {!r}.".format(vid))
        nz = [(j_idx, float(w)) for j_idx, w in enumerate(row) if float(w) > 0.0]
        if not nz:
            raise AssetIoError("Vertex {!r} has zero skin influences.".format(vid))
        if len(nz) > max_influences:
            raise AssetIoError(
                "Vertex {!r} has {} influences, exceeding max_influences={}.".format(
                    vid, len(nz), max_influences
                )
            )
        w_sum = sum(w for _, w in nz)
        if not math.isfinite(w_sum) or abs(w_sum - 1.0) > 1e-6:
            raise AssetIoError(
                "Vertex {!r} skin weights are not normalized (sum={:.9f}).".format(vid, w_sum)
            )
        nz.sort(key=lambda item: (-item[1], item[0]))
        while len(nz) < max_influences:
            nz.append((0, 0.0))
        for j_idx, w in nz:
            indices_flat.append(int(j_idx))
            weights_flat.append(float(w))
    return indices_flat, weights_flat


# ---------------------------------------------------------------------------
# Write / read / reauthor rigged USD assets
# ---------------------------------------------------------------------------


def write_rigged_usd_asset(
    request: Dict[str, Any],
    output_path: Path,
    texture_files: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Author a relocatable UsdSkel + BlendShape + textured USD stage."""
    Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel = _require_pxr_skel()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    unit = request.get("unit", "meters")
    meters_per_unit = _unit_scale_to_meters(unit)
    meta = request.get("_interop_meta", {})
    up_axis = meta.get("up_axis", "Z")
    fps = float(meta.get("fps", 24.0))
    uv_sharing_mode = meta.get("uv_sharing_mode", {})
    bs_weights_by_time = meta.get("blend_shape_weights_by_time", {})

    obj = request["object"]
    if obj.get("transform_determinant", 1) <= 0:
        raise AssetIoError("Negative or zero transform determinant refused.")
    surface = request["attributes"]["surface"]
    skin = request["attributes"]["skin"]
    morphs = request["attributes"].get("morphs", [])

    joints = skin["joints"]
    for idx, j in enumerate(joints):
        if (idx == 0) != (j.get("parent") is None):
            raise AssetIoError("Joints must be ordered parent-first with single root.")
        if not is_rigid_transform(j["bind"], 1e-6) or not is_rigid_transform(j["inverse_bind"], 1e-6):
            raise AssetIoError("Non-rigid bind transform refused on joint {!r}.".format(j["id"]))
        if round_trip_error(j["bind"], j["inverse_bind"]) > 1e-6:
            raise AssetIoError("Bind / inverse_bind mismatch on joint {!r}.".format(j["id"]))

    joint_paths = _joint_usd_paths(joints)
    joint_idx_by_id = {j["id"]: i for i, j in enumerate(joints)}

    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up_axis == "Z" else UsdGeom.Tokens.y)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    poses = skin["poses"]
    time_codes = [float(p["time_s"]) * fps for p in poses]
    stage.SetStartTimeCode(min(time_codes))
    stage.SetEndTimeCode(max(time_codes))

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    skel_root = UsdSkel.Root.Define(stage, "/World/Rig")

    # Skeleton
    skeleton = UsdSkel.Skeleton.Define(stage, "/World/Rig/Skeleton")
    skeleton.CreateJointsAttr().Set(joint_paths)
    def _scale_mat_trans(m: Sequence[Sequence[float]], scale: float) -> List[List[float]]:
        return [[m[r][0], m[r][1], m[r][2], m[r][3] / scale] for r in range(3)]

    bind_matrices = [mat3x4_to_usd_matrix4d(_scale_mat_trans(j["bind"], meters_per_unit), Gf) for j in joints]
    rest_matrices = []
    for i, j in enumerate(joints):
        if j["parent"] is None:
            local_m = j["bind"]
        else:
            p_idx = joint_idx_by_id[j["parent"]]
            local_m = mat3x4_mul(joints[p_idx]["inverse_bind"], j["bind"])
        rest_matrices.append(mat3x4_to_usd_matrix4d(_scale_mat_trans(local_m, meters_per_unit), Gf))
    skeleton.CreateBindTransformsAttr().Set(bind_matrices)
    skeleton.CreateRestTransformsAttr().Set(rest_matrices)

    # Animation (time-sampled local TRS + blendShapeWeights)
    anim = UsdSkel.Animation.Define(stage, "/World/Rig/Anim")
    anim.CreateJointsAttr().Set(joint_paths)
    bs_ids = [m["id"] for m in morphs]
    if bs_ids:
        anim.CreateBlendShapesAttr().Set(bs_ids)
    t_attr = anim.CreateTranslationsAttr()
    r_attr = anim.CreateRotationsAttr()
    s_attr = anim.CreateScalesAttr()
    bsw_attr = anim.CreateBlendShapeWeightsAttr() if bs_ids else None

    # Validate pose count and rigid joint_world matrices before authoring
    for pose in poses:
        jw = pose.get("joint_world")
        if not isinstance(jw, list) or len(jw) != len(joints):
            raise AssetIoError(
                "Pose {!r} joint_world count mismatch (expected {}, got {}).".format(
                    pose.get("id", "unknown"), len(joints), len(jw) if isinstance(jw, list) else type(jw).__name__
                )
            )
        for j_idx, mat in enumerate(jw):
            if not is_rigid_transform(mat, 1e-6):
                raise AssetIoError(
                    "Non-rigid joint_world transform refused on pose {!r}, joint {!r}.".format(
                        pose.get("id", "unknown"), joints[j_idx]["id"]
                    )
                )

    for pose in poses:
        tc = float(pose["time_s"]) * fps
        trans_list = []
        rot_list = []
        scale_list = []
        for i, j in enumerate(joints):
            if j["parent"] is None:
                local_m = pose["joint_world"][i]
            else:
                p_idx = joint_idx_by_id[j["parent"]]
                p_inv = mat3x4_rigid_inverse(pose["joint_world"][p_idx])
                local_m = mat3x4_mul(p_inv, pose["joint_world"][i])
            tr, qf, sc = _mat3x4_to_quatf_and_translation(local_m, Gf)
            trans_list.append(Gf.Vec3f(tr[0] / meters_per_unit, tr[1] / meters_per_unit, tr[2] / meters_per_unit))
            rot_list.append(qf)
            scale_list.append(sc)
        t_attr.Set(trans_list, tc)
        r_attr.Set(rot_list, tc)
        s_attr.Set(scale_list, tc)
        if bsw_attr is not None:
            w_val = float(bs_weights_by_time.get(pose["time_s"], bs_weights_by_time.get(str(pose["time_s"]), 0.0)))
            bsw_attr.Set([w_val for _ in bs_ids], tc)

    # Store clip metadata & objective flags on Animation prim
    anim.GetPrim().SetCustomDataByKey("dcc_compute:clips", json.dumps(skin["clips"]))
    anim.GetPrim().SetCustomDataByKey(
        "dcc_compute:poses",
        json.dumps([
            {"id": p["id"], "time_s": p["time_s"], "clip": p["clip"], "objective": bool(p["objective"])}
            for p in poses
        ]),
    )

    # Bind skeleton + animation on SkelRoot so DCC importers find them cleanly
    root_binding = UsdSkel.BindingAPI.Apply(skel_root.GetPrim())
    root_binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
    root_binding.CreateAnimationSourceRel().SetTargets([anim.GetPath()])

    # Mesh
    mesh_path = "/World/Rig/{}".format(obj["id"])
    usd_mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    usd_mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    vertex_ids = [v["id"] for v in obj["vertices"]]
    face_ids = [f["id"] for f in obj["faces"]]
    usd_mesh.GetPointsAttr().Set([
        Gf.Vec3f(
            float(v["position"][0]) / meters_per_unit,
            float(v["position"][1]) / meters_per_unit,
            float(v["position"][2]) / meters_per_unit,
        )
        for v in obj["vertices"]
    ])
    usd_mesh.GetFaceVertexCountsAttr().Set([len(f["vertices"]) for f in obj["faces"]])
    usd_mesh.GetFaceVertexIndicesAttr().Set([idx for f in obj["faces"] for idx in f["vertices"]])

    # Primvars: UVs, normals, tangents
    primvars = UsdGeom.PrimvarsAPI(usd_mesh)
    sets = surface["sets"]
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
        pv.GetAttr().SetCustomDataByKey("dcc_compute:sharing_mode", "split_coincident" if force_split else "shared")

    raw_normals = [tuple(surface["faces"][f["id"]]["corners"][c_idx]["normal"]) for f in obj["faces"] for c_idx in range(3)]
    n_table, n_indices = _dedup_table(raw_normals, force_split=False)
    npv = primvars.CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
    npv.Set([Gf.Vec3f(*n) for n in n_table])
    npv.SetIndices(n_indices)

    raw_tangents = [tuple(surface["faces"][f["id"]]["corners"][c_idx]["tangent"]) for f in obj["faces"] for c_idx in range(3)]
    t_table, t_indices = _dedup_table(raw_tangents, force_split=False)
    tpv = primvars.CreatePrimvar("tangents", Sdf.ValueTypeNames.Float4Array, UsdGeom.Tokens.faceVarying)
    tpv.Set([Gf.Vec4f(*t) for t in t_table])
    tpv.SetIndices(t_indices)

    # Skin binding & weights on mesh
    mesh_binding = UsdSkel.BindingAPI.Apply(usd_mesh.GetPrim())
    mesh_binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
    mesh_binding.CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    mesh_binding.CreateGeomBindTransformAttr().Set(Gf.Matrix4d(1.0))

    max_inf = int(skin["max_influences"])
    ji_flat, jw_flat = _pack_skin_primvars(vertex_ids, skin["weights"], max_inf)
    ji_pv = mesh_binding.CreateJointIndicesPrimvar(constant=False, elementSize=max_inf)
    ji_pv.SetInterpolation(UsdGeom.Tokens.vertex)
    ji_pv.Set(ji_flat)
    jw_pv = mesh_binding.CreateJointWeightsPrimvar(constant=False, elementSize=max_inf)
    jw_pv.SetInterpolation(UsdGeom.Tokens.vertex)
    jw_pv.Set(jw_flat)

    # BlendShape prims & binding
    if morphs:
        bs_targets = []
        for shape in morphs:
            bs_path = "{}/{}".format(mesh_path, shape["id"])
            bs_prim = UsdSkel.BlendShape.Define(stage, bs_path)
            offsets = [
                Gf.Vec3f(
                    float(shape["offsets_m"].get(vid, [0.0, 0.0, 0.0])[0]) / meters_per_unit,
                    float(shape["offsets_m"].get(vid, [0.0, 0.0, 0.0])[1]) / meters_per_unit,
                    float(shape["offsets_m"].get(vid, [0.0, 0.0, 0.0])[2]) / meters_per_unit,
                )
                for vid in vertex_ids
            ]
            bs_prim.CreateOffsetsAttr().Set(offsets)
            if shape.get("normal_deltas"):
                n_offsets = [
                    Gf.Vec3f(*(shape["normal_deltas"].get(vid, [0.0, 0.0, 0.0])))
                    for vid in vertex_ids
                ]
                bs_prim.CreateNormalOffsetsAttr().Set(n_offsets)
            bs_prim.GetPrim().SetCustomDataByKey("dcc_compute:component_id", shape["component_id"])
            bs_prim.GetPrim().SetCustomDataByKey("dcc_compute:max_deviation_m", float(shape["max_deviation_m"]))
            bs_prim.GetPrim().SetCustomDataByKey("dcc_compute:weight", float(shape["weight"]))
            bs_targets.append(bs_prim.GetPath())
        mesh_binding.CreateBlendShapesAttr().Set(bs_ids)
        mesh_binding.CreateBlendShapeTargetsRel().SetTargets(bs_targets)

    # Material subsets & preview textures
    materials_scope = UsdGeom.Scope.Define(stage, "/World/Looks")
    by_material: Dict[str, List[int]] = {}
    for f_idx, f in enumerate(obj["faces"]):
        by_material.setdefault(request["face_materials"][f["id"]], []).append(f_idx)
    if hasattr(UsdGeom.Subset, "SetFamilyType"):
        UsdGeom.Subset.SetFamilyType(usd_mesh, "materialBind", UsdGeom.Tokens.partition)
    tex_map = texture_files or {}
    copied: Dict[Path, str] = {}
    for mat_id in sorted(by_material):
        mat_prim = UsdShade.Material.Define(stage, "{}/{}".format(materials_scope.GetPath(), mat_id))
        mat_prim.GetPrim().SetCustomDataByKey("dcc_compute:material_id", mat_id)
        textures: List[Dict[str, Any]] = []
        bound_preview = False
        for entry in surface["textures"].get(mat_id, []):
            tex_copy = dict(entry)
            src_file = tex_map.get(tex_copy.get("id", ""))
            if src_file is not None:
                src_path = Path(src_file).resolve(strict=True)
                dest_dir = output_path.parent.resolve() / "textures"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = (dest_dir / src_path.name).resolve()
                digest = file_sha256(src_path)
                if dest_path not in copied:
                    if src_path != dest_path:
                        shutil.copy2(str(src_path), str(dest_path))
                    copied[dest_path] = digest
                rel_asset = _relative_posix_asset_path(output_path.parent, dest_path)
                tex_copy["asset_path"] = rel_asset
                tex_copy["sha256"] = digest
                if not bound_preview:
                    _author_preview_texture_network(
                        stage, Sdf, UsdShade, mat_prim,
                        tex_copy.get("uv_set", sets[0]["name"]),
                        rel_asset,
                    )
                    bound_preview = True
            textures.append(tex_copy)
        mat_prim.GetPrim().SetCustomDataByKey("dcc_compute:textures", json.dumps(textures))
        subset = UsdGeom.Subset.CreateGeomSubset(
            usd_mesh, mat_id, UsdGeom.Tokens.face, by_material[mat_id], familyName="materialBind"
        )
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat_prim)

    # Provenance metadata on mesh prim
    prim = usd_mesh.GetPrim()
    prim.SetCustomDataByKey("dcc_compute:revision", request["revision"])
    prim.SetCustomDataByKey("dcc_compute:vertex_ids", json.dumps(vertex_ids))
    prim.SetCustomDataByKey("dcc_compute:face_ids", json.dumps(face_ids))
    prim.SetCustomDataByKey("dcc_compute:uv_sets", json.dumps(sets))
    prim.SetCustomDataByKey("dcc_compute:face_charts", json.dumps({fid: surface["faces"][fid]["charts"] for fid in face_ids}))
    prim.SetCustomDataByKey(
        "dcc_compute:surface_limits",
        json.dumps({
            "max_density_change": surface["max_density_change"],
            "max_normal_deg": surface["max_normal_deg"],
            "texel_weight_m": surface["texel_weight_m"],
        }),
    )
    prim.SetCustomDataByKey(
        "dcc_compute:skin_limits",
        json.dumps({
            "max_influences": int(skin["max_influences"]),
            "max_deviation_m": float(skin["max_deviation_m"]),
            "pose_weight": float(skin["pose_weight"]),
            "export_weight_floor": float(skin.get("export_weight_floor", 0.0)),
        }),
    )

    stage.GetRootLayer().Save()
    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": file_sha256(output_path),
        "joint_count": len(joints),
        "pose_count": len(poses),
        "morph_count": len(morphs),
        "face_count": len(face_ids),
    }


def _find_single_mesh_and_skel(stage: Any, UsdGeom: Any, UsdSkel: Any) -> Tuple[Any, Any, Optional[Any]]:
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    if len(meshes) != 1:
        raise AssetIoError("Expected exactly 1 UsdGeom.Mesh, found {}.".format(len(meshes)))
    skels = [p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
    if len(skels) != 1:
        raise AssetIoError("Expected exactly 1 UsdSkel.Skeleton, found {}.".format(len(skels)))
    mesh_prim = meshes[0]
    binding = UsdSkel.BindingAPI(mesh_prim)
    anim_prim = None
    if hasattr(binding, "GetInheritedAnimationSource"):
        inherited = binding.GetInheritedAnimationSource()
        if inherited and inherited.IsValid():
            anim_prim = inherited
    if anim_prim is None:
        anim_targets = list(binding.GetAnimationSourceRel().GetTargets() or [])
        anim_prim = stage.GetPrimAtPath(anim_targets[0]) if anim_targets else None
    return mesh_prim, skels[0], anim_prim


def read_rigged_usd_snapshot(usd_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Independently read a UsdSkel + BlendShape USD stage into a decimate request."""
    Gf, _, Usd, UsdGeom, UsdShade, UsdSkel = _require_pxr_skel()

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise AssetIoError("Failed to open USD stage: {}".format(usd_path))

    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
        raise AssetIoError("Missing or invalid metersPerUnit on USD stage.")
    fps = float(stage.GetTimeCodesPerSecond() or 24.0)

    mesh_prim, skel_prim, anim_prim = _find_single_mesh_and_skel(stage, UsdGeom, UsdSkel)
    usd_mesh = UsdGeom.Mesh(mesh_prim)
    skel = UsdSkel.Skeleton(skel_prim)

    # Read mesh geometry
    raw_points = list(usd_mesh.GetPointsAttr().Get() or [])
    counts = list(usd_mesh.GetFaceVertexCountsAttr().Get() or [])
    fv_indices = list(usd_mesh.GetFaceVertexIndicesAttr().Get() or [])
    if not raw_points or not counts or any(c != 3 for c in counts):
        raise AssetIoError("Only non-empty triangulated UsdGeom.Mesh inputs are supported.")
    raw_vids = mesh_prim.GetCustomDataByKey("dcc_compute:vertex_ids")
    raw_fids = mesh_prim.GetCustomDataByKey("dcc_compute:face_ids")
    vertex_ids = json.loads(raw_vids) if raw_vids else ["v{}".format(i) for i in range(len(raw_points))]
    face_ids = json.loads(raw_fids) if raw_fids else ["t{}".format(i) for i in range(len(counts))]
    revision = str(mesh_prim.GetCustomDataByKey("dcc_compute:revision") or "usd-rigged-v1")

    # Read skeleton joints & bind matrices
    joint_paths = list(skel.GetJointsAttr().Get() or [])
    bind_mats = list(skel.GetBindTransformsAttr().Get() or [])
    if not joint_paths or len(joint_paths) != len(bind_mats):
        raise AssetIoError("Invalid Skeleton joints or bindTransforms array.")
    seen_paths: Dict[str, str] = {}
    joints: List[Dict[str, Any]] = []
    for idx, (jp, bm) in enumerate(zip(joint_paths, bind_mats)):
        jp_str = str(jp)
        if "/" in jp_str:
            parent_path, jid = jp_str.rsplit("/", 1)
            if parent_path not in seen_paths:
                raise AssetIoError("Non-parent-first joint ordering: {!r}.".format(jp_str))
            parent_id: Optional[str] = seen_paths[parent_path]
        else:
            if idx != 0:
                raise AssetIoError("Multiple root joints not supported: {!r}.".format(jp_str))
            jid = jp_str
            parent_id = None
        seen_paths[jp_str] = jid
        bind_3x4 = usd_matrix4d_to_mat3x4(bm)
        # Convert bind translation from stage units into meters
        for r in range(3):
            bind_3x4[r][3] *= meters_per_unit
        if not is_rigid_transform(bind_3x4, 1e-6):
            raise AssetIoError("Non-rigid bindTransform refused on joint {!r}.".format(jid))
        inv_3x4 = mat3x4_rigid_inverse(bind_3x4)
        joints.append({
            "id": jid,
            "parent": parent_id,
            "bind": bind_3x4,
            "inverse_bind": inv_3x4,
        })

    # Fail closed on unsupported skinningMethod, custom mesh joint palette, or non-identity geomBindTransform
    mesh_binding = UsdSkel.BindingAPI(mesh_prim)
    skin_method_attr = mesh_binding.GetSkinningMethodAttr()
    if skin_method_attr and skin_method_attr.HasAuthoredValue():
        method = str(skin_method_attr.Get())
        if method != "classicLinear":
            raise AssetIoError("Unsupported skinningMethod {!r}; only 'classicLinear' is supported.".format(method))

    geom_bind_attr = mesh_binding.GetGeomBindTransformAttr()
    if geom_bind_attr and geom_bind_attr.HasAuthoredValue():
        gb_mat = usd_matrix4d_to_mat3x4(geom_bind_attr.Get())
        id_mat = mat3x4_identity()
        gb_err = max(abs(gb_mat[r][c] - id_mat[r][c]) for r in range(3) for c in range(4))
        if gb_err > 1e-6:
            raise AssetIoError(
                "Non-identity skel:geomBindTransform refused (max delta={:.3e}).".format(gb_err)
            )

    mesh_xform = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    mesh_det = float(mesh_xform.GetDeterminant())
    if not math.isfinite(mesh_det) or mesh_det <= 0.0:
        raise AssetIoError("Negative or zero mesh transform determinant refused ({}).".format(mesh_det))

    mesh_joints_attr = mesh_binding.GetJointsAttr()
    if mesh_joints_attr and mesh_joints_attr.HasAuthoredValue():
        mesh_joint_paths = [str(jp) for jp in (mesh_joints_attr.Get() or [])]
        skel_joint_paths = [str(jp) for jp in joint_paths]
        if mesh_joint_paths != skel_joint_paths:
            raise AssetIoError(
                "Custom mesh skel:joints palette {} does not match skeleton joints {}; refusing remap.".format(
                    mesh_joint_paths, skel_joint_paths
                )
            )

    # Read skin weights (flatten indexed primvars cleanly)
    ji_pv = mesh_binding.GetJointIndicesPrimvar()
    jw_pv = mesh_binding.GetJointWeightsPrimvar()
    if not ji_pv or not jw_pv:
        raise AssetIoError("Mesh is missing primvars:skel:jointIndices or jointWeights.")
    elem_size = int(ji_pv.GetElementSize())
    if elem_size < 1 or int(jw_pv.GetElementSize()) != elem_size:
        raise AssetIoError("Invalid or mismatched jointIndices/jointWeights elementSize.")
    ji_vals = list(ji_pv.ComputeFlattened() or [])
    jw_vals = list(jw_pv.ComputeFlattened() or [])
    expected_len = len(raw_points) * elem_size
    if len(ji_vals) != expected_len or len(jw_vals) != expected_len:
        raise AssetIoError("Skin weight primvar length mismatch.")

    weights_map: Dict[str, List[float]] = {}
    max_weight_sum_err = 0.0
    for v_idx, vid in enumerate(vertex_ids):
        row = [0.0] * len(joints)
        for k in range(elem_size):
            j_i = int(ji_vals[v_idx * elem_size + k])
            w_v = float(jw_vals[v_idx * elem_size + k])
            if w_v < 0.0 or w_v > 1.0 or not math.isfinite(w_v):
                raise AssetIoError("Out-of-range skin weight on vertex {!r}: {}.".format(vid, w_v))
            if w_v > 0.0:
                if not (0 <= j_i < len(joints)):
                    raise AssetIoError("Out-of-range joint index {} on vertex {!r}.".format(j_i, vid))
                row[j_i] += w_v
        w_sum = sum(row)
        max_weight_sum_err = max(max_weight_sum_err, abs(w_sum - 1.0))
        if abs(w_sum - 1.0) > 1e-5:
            raise AssetIoError("Unnormalized skin weight row on vertex {!r} (sum={:.9f}).".format(vid, w_sum))
        weights_map[vid] = [x / w_sum for x in row]

    # Read time-sampled animation poses & blend shape weights
    poses: List[Dict[str, Any]] = []
    clips: Dict[str, str] = {"default": "0" * 64}
    bs_weights_by_time: Dict[float, float] = {}
    time_codes: List[float] = []
    if anim_prim and anim_prim.IsValid():
        anim = UsdSkel.Animation(anim_prim)
        skel_joint_paths = [str(jp) for jp in joint_paths]
        anim_joints_attr = anim.GetJointsAttr()
        if anim_joints_attr and anim_joints_attr.HasAuthoredValue():
            anim_joint_paths = [str(jp) for jp in (anim_joints_attr.Get() or [])]
            if anim_joint_paths != skel_joint_paths:
                raise AssetIoError(
                    "Animation joints {} do not match skeleton joints {}; refusing remap.".format(
                        anim_joint_paths, skel_joint_paths
                    )
                )
        clips_raw = anim_prim.GetCustomDataByKey("dcc_compute:clips")
        if clips_raw:
            clips = json.loads(clips_raw)
        poses_meta_raw = anim_prim.GetCustomDataByKey("dcc_compute:poses")
        poses_meta = json.loads(poses_meta_raw) if poses_meta_raw else []
        t_attr = anim.GetTranslationsAttr()
        r_attr = anim.GetRotationsAttr()
        s_attr = anim.GetScalesAttr()
        bsw_attr = anim.GetBlendShapeWeightsAttr()
        tc_set = set()
        for attr in (t_attr, r_attr, s_attr, bsw_attr):
            if attr and attr.HasAuthoredValue():
                for tc_val in (attr.GetTimeSamples() or []):
                    tc_set.add(float(tc_val))
        time_codes = sorted(tc_set)
        joint_idx_by_id = {j["id"]: i for i, j in enumerate(joints)}
        for idx, tc in enumerate(time_codes):
            tr_vals = list(t_attr.Get(tc) or [])
            rt_vals = list(r_attr.Get(tc) or [])
            sc_vals = list(s_attr.Get(tc) or [])
            if len(tr_vals) != len(joints) or len(rt_vals) != len(joints) or len(sc_vals) != len(joints):
                raise AssetIoError(
                    "Animation TRS sample count mismatch at timeCode {}.".format(tc)
                )
            world_mats: List[List[List[float]]] = []
            for j_i, j in enumerate(joints):
                tr_m = [
                    float(tr_vals[j_i][0]) * meters_per_unit,
                    float(tr_vals[j_i][1]) * meters_per_unit,
                    float(tr_vals[j_i][2]) * meters_per_unit,
                ]
                local_m = _usd_trs_to_mat3x4(tr_m, rt_vals[j_i], sc_vals[j_i], Gf)
                if j["parent"] is None:
                    world_mats.append(local_m)
                else:
                    p_i = joint_idx_by_id[j["parent"]]
                    world_mats.append(mat3x4_mul(world_mats[p_i], local_m))
            pm = poses_meta[idx] if idx < len(poses_meta) else {}
            time_s = float(pm.get("time_s", tc / fps))
            poses.append({
                "id": pm.get("id", "pose_{}".format(idx)),
                "time_s": time_s,
                "clip": pm.get("clip", next(iter(clips))),
                "objective": bool(pm.get("objective", True)),
                "joint_world": world_mats,
            })
            if bsw_attr and bsw_attr.HasAuthoredValue():
                bw_list = list(bsw_attr.Get(tc) or [])
                if bw_list:
                    bs_weights_by_time[time_s] = float(bw_list[0])

    # Read BlendShape morph targets
    morphs: List[Dict[str, Any]] = []
    bs_names = list(mesh_binding.GetBlendShapesAttr().Get() or [])
    bs_targets = list(mesh_binding.GetBlendShapeTargetsRel().GetTargets() or [])
    for bs_name, bs_path in zip(bs_names, bs_targets):
        bs_prim = stage.GetPrimAtPath(bs_path)
        if not bs_prim or not bs_prim.IsValid():
            raise AssetIoError("Missing BlendShape target prim {!r}.".format(str(bs_path)))
        bs = UsdSkel.BlendShape(bs_prim)
        if hasattr(bs, "GetInbetweens"):
            inbetweens = list(bs.GetInbetweens() or [])
            if inbetweens:
                raise AssetIoError(
                    "BlendShape {!r} has authored inbetweens; refusing unsupported morph semantics.".format(str(bs_name))
                )
        pi_attr = bs.GetPointIndicesAttr()
        if pi_attr and pi_attr.HasAuthoredValue():
            raw_pi = list(pi_attr.Get() or [])
            if raw_pi:
                raise AssetIoError(
                    "BlendShape {!r} uses sparse pointIndices; refusing unsupported morph encoding.".format(str(bs_name))
                )
        raw_offsets = list(bs.GetOffsetsAttr().Get() or [])
        if len(raw_offsets) != len(vertex_ids):
            raise AssetIoError("BlendShape {!r} offsets length mismatch.".format(str(bs_name)))
        offsets_m: Dict[str, List[float]] = {}
        for v_idx, vid in enumerate(vertex_ids):
            off = [float(raw_offsets[v_idx][c]) * meters_per_unit for c in range(3)]
            if any(abs(x) > 1e-8 for x in off):
                offsets_m[vid] = off
        normal_deltas: Dict[str, List[float]] = {}
        n_attr = bs.GetNormalOffsetsAttr()
        if n_attr and n_attr.HasAuthoredValue():
            raw_noffs = list(n_attr.Get() or [])
            if len(raw_noffs) != len(vertex_ids):
                raise AssetIoError("BlendShape {!r} normalOffsets length mismatch.".format(str(bs_name)))
            for v_idx, vid in enumerate(vertex_ids):
                nd = [float(raw_noffs[v_idx][c]) for c in range(3)]
                if any(abs(x) > 1e-8 for x in nd):
                    normal_deltas[vid] = nd
        raw_max_dev = bs_prim.GetCustomDataByKey("dcc_compute:max_deviation_m")
        raw_weight = bs_prim.GetCustomDataByKey("dcc_compute:weight")
        morphs.append({
            "id": str(bs_name),
            "component_id": str(bs_prim.GetCustomDataByKey("dcc_compute:component_id") or mesh_prim.GetName()),
            "offsets_m": offsets_m,
            "normal_deltas": normal_deltas,
            "max_deviation_m": 0.05 if raw_max_dev is None else float(raw_max_dev),
            "weight": 1.0 if raw_weight is None else float(raw_weight),
        })

    # Read surface primvars
    primvars = UsdGeom.PrimvarsAPI(usd_mesh)
    uv_sets_raw = mesh_prim.GetCustomDataByKey("dcc_compute:uv_sets")
    sets = json.loads(uv_sets_raw) if uv_sets_raw else [
        {"name": pv.GetPrimvarName(), "size_px": [512, 512]}
        for pv in primvars.GetPrimvars()
        if str(pv.GetTypeName()) == "texCoord2f[]"
    ]
    if not (1 <= len(sets) <= MAX_UV_SETS):
        raise AssetIoError("Expected 1..{} UV sets.".format(MAX_UV_SETS))
    uv_per_set: List[List[List[float]]] = []
    for uv_set in sets:
        pv = primvars.GetPrimvar(uv_set["name"])
        vals = list(pv.Get() or [])
        idx = list(pv.GetIndices() or []) if pv.IsIndexed() else list(range(len(vals)))
        uv_per_set.append([[float(vals[i][0]), float(vals[i][1])] for i in idx])

    npv = primvars.GetPrimvar("normals")
    n_vals = list(npv.Get() or [])
    n_idx = list(npv.GetIndices() or []) if npv.IsIndexed() else list(range(len(n_vals)))
    normals = [_unit_vec([float(n_vals[i][0]), float(n_vals[i][1]), float(n_vals[i][2])]) for i in n_idx]

    tpv = primvars.GetPrimvar("tangents")
    t_vals = list(tpv.Get() or [])
    t_idx = list(tpv.GetIndices() or []) if tpv.IsIndexed() else list(range(len(t_vals)))
    tangents = [
        _orthogonal_tangent(normals[c], [float(t_vals[i][0]), float(t_vals[i][1]), float(t_vals[i][2])], float(t_vals[i][3]))
        for c, i in enumerate(t_idx)
    ]

    face_materials: Dict[str, str] = {}
    textures: Dict[str, List[Dict[str, str]]] = {}
    for subset in UsdGeom.Subset.GetGeomSubsets(usd_mesh, UsdGeom.Tokens.face, "materialBind"):
        mat_id = subset.GetPrim().GetName()
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
        if binding:
            mat_prim = binding.GetPrim()
            cid = mat_prim.GetCustomDataByKey("dcc_compute:material_id")
            if cid:
                mat_id = str(cid)
            traw = mat_prim.GetCustomDataByKey("dcc_compute:textures")
            if traw:
                textures[mat_id] = [
                    {"id": e["id"], "uv_set": e["uv_set"], "sha256": e["sha256"]}
                    for e in json.loads(traw)
                ]
        for fi in list(subset.GetIndicesAttr().Get() or []):
            face_materials[face_ids[int(fi)]] = mat_id
    for fid in face_ids:
        textures.setdefault(face_materials[fid], [])

    charts_raw = mesh_prim.GetCustomDataByKey("dcc_compute:face_charts")
    charts_by_face = json.loads(charts_raw) if charts_raw else {}
    limits_raw = mesh_prim.GetCustomDataByKey("dcc_compute:surface_limits")
    s_limits = json.loads(limits_raw) if limits_raw else {"max_density_change": 0.35, "max_normal_deg": 35.0, "texel_weight_m": 0.0001}
    skin_limits_raw = mesh_prim.GetCustomDataByKey("dcc_compute:skin_limits")
    k_limits = json.loads(skin_limits_raw) if skin_limits_raw else {
        "max_influences": elem_size,
        "max_deviation_m": 0.05,
        "pose_weight": 1.0,
        "export_weight_floor": 0.0,
    }

    faces_payload = []
    surface_faces: Dict[str, Any] = {}
    cursor = 0
    for fid in face_ids:
        tri = [int(fv_indices[cursor + k]) for k in range(3)]
        corners = [
            {
                "uv": [uv_per_set[s][cursor + k] for s in range(len(sets))],
                "normal": normals[cursor + k],
                "tangent": tangents[cursor + k],
            }
            for k in range(3)
        ]
        faces_payload.append({"id": fid, "vertices": tri})
        surface_faces[fid] = {"charts": charts_by_face.get(fid, ["main", "light"]), "corners": corners}
        cursor += 3

    request: Dict[str, Any] = {
        "schema_version": 1,
        "revision": revision,
        "unit": "meters",
        "object": {
            "id": mesh_prim.GetName(),
            "transform_determinant": 1,
            "vertices": [
                {"id": vertex_ids[i], "position": [float(p[c]) * meters_per_unit for c in range(3)]}
                for i, p in enumerate(raw_points)
            ],
            "faces": faces_payload,
        },
        "target_faces": len(faces_payload),
        "max_collapses": 1,
        "max_deviation_m": 0.05,
        "feature_angle_deg": 35.0,
        "protected_edges": [],
        "face_materials": face_materials,
        "attributes": {
            "surface": {
                "sets": sets,
                "textures": textures,
                "faces": surface_faces,
                "max_density_change": s_limits["max_density_change"],
                "max_normal_deg": s_limits["max_normal_deg"],
                "texel_weight_m": s_limits["texel_weight_m"],
            },
            "skin": {
                "joints": joints,
                "clips": clips,
                "poses": poses,
                "weights": weights_map,
                "locked_vertices": [],
                "max_influences": int(k_limits["max_influences"]),
                "max_deviation_m": float(k_limits["max_deviation_m"]),
                "pose_weight": float(k_limits["pose_weight"]),
                "export_weight_floor": float(k_limits["export_weight_floor"]),
            },
            "morphs": morphs,
        },
    }

    audit = {
        "source_path": str(usd_path),
        "fps": fps,
        "joint_order": [j["id"] for j in joints],
        "joint_paths": [str(jp) for jp in joint_paths],
        "max_bind_round_trip_error": max(round_trip_error(j["bind"], j["inverse_bind"]) for j in joints),
        "max_weight_sum_error": max_weight_sum_err,
        "time_codes": time_codes,
        "pose_count": len(poses),
        "morph_ids": [m["id"] for m in morphs],
        "blend_shape_weights_by_time": bs_weights_by_time,
        "vertex_count": len(vertex_ids),
        "face_count": len(face_ids),
    }
    return request, audit


def write_rigged_usd_result_layer(
    source_path: Path,
    result_report: Dict[str, Any],
    output_layer_path: Path,
) -> Dict[str, Any]:
    """Write a non-mutating editable USD result layer preserving skin, anim, and morphs."""
    Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel = _require_pxr_skel()

    source_path = Path(source_path).resolve()
    output_layer_path = Path(output_layer_path).resolve()
    source_sha_before = file_sha256(source_path)

    source_stage = Usd.Stage.Open(str(source_path))
    if source_stage is None:
        raise AssetIoError("Failed to open source USD stage: {}".format(source_path))

    source_mesh_prim, source_skel_prim, _ = _find_single_mesh_and_skel(source_stage, UsdGeom, UsdSkel)
    source_mesh = UsdGeom.Mesh(source_mesh_prim)
    source_counts = list(source_mesh.GetFaceVertexCountsAttr().Get() or [])

    obj = result_report.get("object")
    if not isinstance(obj, dict):
        raise AssetIoError("Rigged LOD report is missing `object`.")
    fields = (result_report.get("attributes") or {}).get("fields") or {}
    surface = fields.get("surface")
    skin = fields.get("skin")
    morphs = fields.get("morphs") or []
    if not isinstance(surface, dict):
        raise AssetIoError("Rigged LOD report is missing `attributes.fields.surface`.")
    if not isinstance(skin, dict):
        raise AssetIoError("Rigged LOD report is missing `attributes.fields.skin`.")

    vertices = obj["vertices"]
    faces = obj["faces"]
    vertex_ids = [v["id"] for v in vertices]
    face_ids = [f["id"] for f in faces]
    after_faces = len(faces)
    collapses = list(result_report.get("collapses", []) or [])
    is_nonzero_lod = after_faces != len(source_counts) or bool(collapses)
    writer_mode = "rigged_nonzero_lod_reauthor" if is_nonzero_lod else "rigged_points_only_override"

    # Validate vertex/face remaps if present
    vertex_id_set = set(vertex_ids)
    face_id_set = set(face_ids)
    vertex_map = result_report.get("vertex_map")
    if isinstance(vertex_map, dict):
        for src_v, dst_v in vertex_map.items():
            if not isinstance(dst_v, str) or dst_v not in vertex_id_set:
                raise AssetIoError("Unresolved vertex_map entry {!r} -> {!r}.".format(src_v, dst_v))
    face_map = result_report.get("face_map")
    if isinstance(face_map, dict):
        for src_f, dst_f in face_map.items():
            if dst_f is not None and (not isinstance(dst_f, str) or dst_f not in face_id_set):
                raise AssetIoError("Unresolved face_map entry {!r} -> {!r}.".format(src_f, dst_f))

    # Validate joint ordering matches source skeleton
    source_joint_paths = [str(j) for j in (UsdSkel.Skeleton(source_skel_prim).GetJointsAttr().Get() or [])]
    out_joint_paths = _joint_usd_paths(skin["joints"])
    if out_joint_paths != source_joint_paths:
        raise AssetIoError(
            "Output joint ordering {} does not match source skeleton {}.".format(
                out_joint_paths, source_joint_paths
            )
        )

    # Validate skin weights before creating layer
    max_inf = int(skin["max_influences"])
    ji_flat, jw_flat = _pack_skin_primvars(vertex_ids, skin["weights"], max_inf)

    # Validate morph targets match source
    src_binding = UsdSkel.BindingAPI(source_mesh_prim)
    src_bs_names = [str(n) for n in (src_binding.GetBlendShapesAttr().Get() or [])]
    src_bs_targets = list(src_binding.GetBlendShapeTargetsRel().GetTargets() or [])
    morph_by_id = {m["id"]: m for m in morphs}
    missing_morphs = [n for n in src_bs_names if n not in morph_by_id]
    if missing_morphs:
        raise AssetIoError("Rigged LOD report omits source morph targets: {}.".format(", ".join(missing_morphs)))

    # Validate material subsets & UV sets
    src_primvars = UsdGeom.PrimvarsAPI(source_mesh)
    src_uv_names = {pv.GetPrimvarName() for pv in src_primvars.GetPrimvars() if str(pv.GetTypeName()) == "texCoord2f[]"}
    out_sets = surface["sets"]
    missing_uvs = sorted(src_uv_names - {s["name"] for s in out_sets})
    if missing_uvs:
        raise AssetIoError("Rigged LOD report omits source UV sets: {}.".format(", ".join(missing_uvs)))

    face_materials = result_report["face_materials"]
    source_subsets: Dict[str, Any] = {}
    for subset in UsdGeom.Subset.GetGeomSubsets(source_mesh, UsdGeom.Tokens.face, "materialBind"):
        mat_id = subset.GetPrim().GetName()
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
        if binding:
            cid = binding.GetPrim().GetCustomDataByKey("dcc_compute:material_id")
            if cid:
                mat_id = str(cid)
        source_subsets[mat_id] = subset
    by_material: Dict[str, List[int]] = {mat_id: [] for mat_id in source_subsets}
    for f_idx, fid in enumerate(face_ids):
        mat_id = face_materials.get(fid)
        if mat_id not in source_subsets:
            raise AssetIoError("Unknown material {!r} on output face {!r}.".format(mat_id, fid))
        by_material[mat_id].append(f_idx)

    # Create non-mutating sublayer (never overwrite/unlink the immutable source)
    if output_layer_path == source_path:
        raise AssetIoError("Result layer path must not equal source USD path: {}".format(source_path))
    output_layer_path.parent.mkdir(parents=True, exist_ok=True)
    if output_layer_path.exists():
        output_layer_path.unlink()
    rel_sublayer = _relative_posix_asset_path(output_layer_path.parent, source_path)

    source_meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(source_stage))
    if not math.isfinite(source_meters_per_unit) or source_meters_per_unit <= 0.0:
        raise AssetIoError("Missing or invalid metersPerUnit on source USD stage.")

    stage = Usd.Stage.CreateNew(str(output_layer_path))
    root_layer = stage.GetRootLayer()
    root_layer.subLayerPaths.append(rel_sublayer)
    UsdGeom.SetStageMetersPerUnit(stage, source_meters_per_unit)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
    stage.SetTimeCodesPerSecond(source_stage.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(source_stage.GetFramesPerSecond())
    stage.SetStartTimeCode(source_stage.GetStartTimeCode())
    stage.SetEndTimeCode(source_stage.GetEndTimeCode())
    default_prim = source_stage.GetDefaultPrim()
    if default_prim:
        stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
    stage.SetEditTarget(Usd.EditTarget(root_layer))

    mesh_prim = stage.OverridePrim(str(source_mesh_prim.GetPath()))
    usd_mesh = UsdGeom.Mesh(mesh_prim)
    usd_mesh.GetPointsAttr().Set([
        Gf.Vec3f(
            float(v["position"][0]) / source_meters_per_unit,
            float(v["position"][1]) / source_meters_per_unit,
            float(v["position"][2]) / source_meters_per_unit,
        )
        for v in vertices
    ])

    if is_nonzero_lod:
        usd_mesh.GetFaceVertexCountsAttr().Set([3] * after_faces)
        usd_mesh.GetFaceVertexIndicesAttr().Set([idx for f in faces for idx in f["vertices"]])

        primvars = UsdGeom.PrimvarsAPI(usd_mesh)
        for set_idx, uv_set in enumerate(out_sets):
            set_name = uv_set["name"]
            src_pv = src_primvars.GetPrimvar(set_name)
            mode = str(src_pv.GetAttr().GetCustomDataByKey("dcc_compute:sharing_mode") or "shared") if src_pv else "shared"
            force_split = mode == "split_coincident"
            raw_uvs = [tuple(surface["faces"][fid]["corners"][k]["uv"][set_idx]) for fid in face_ids for k in range(3)]
            uv_table, uv_indices = _dedup_table(raw_uvs, force_split=force_split)
            pv = primvars.CreatePrimvar(set_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            pv.Set([Gf.Vec2f(u, v) for u, v in uv_table])
            pv.SetIndices(uv_indices)
            pv.GetAttr().SetCustomDataByKey("dcc_compute:size_px", json.dumps(list(uv_set["size_px"])))
            pv.GetAttr().SetCustomDataByKey("dcc_compute:sharing_mode", "split_coincident" if force_split else "shared")

        raw_normals = [tuple(surface["faces"][fid]["corners"][k]["normal"]) for fid in face_ids for k in range(3)]
        n_table, n_indices = _dedup_table(raw_normals, force_split=False)
        npv = primvars.CreatePrimvar("normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.faceVarying)
        npv.Set([Gf.Vec3f(*n) for n in n_table])
        npv.SetIndices(n_indices)

        raw_tangents = [tuple(surface["faces"][fid]["corners"][k]["tangent"]) for fid in face_ids for k in range(3)]
        t_table, t_indices = _dedup_table(raw_tangents, force_split=False)
        tpv = primvars.CreatePrimvar("tangents", Sdf.ValueTypeNames.Float4Array, UsdGeom.Tokens.faceVarying)
        tpv.Set([Gf.Vec4f(*t) for t in t_table])
        tpv.SetIndices(t_indices)

        for mat_id, src_subset in sorted(source_subsets.items()):
            subset_prim = stage.OverridePrim(str(src_subset.GetPath()))
            UsdGeom.Subset(subset_prim).GetIndicesAttr().Set(by_material.get(mat_id, []))

        # Reauthor editable vertex-interpolated skin weights
        mesh_binding = UsdSkel.BindingAPI(mesh_prim)
        ji_pv = mesh_binding.CreateJointIndicesPrimvar(constant=False, elementSize=max_inf)
        ji_pv.SetInterpolation(UsdGeom.Tokens.vertex)
        ji_pv.Set(ji_flat)
        jw_pv = mesh_binding.CreateJointWeightsPrimvar(constant=False, elementSize=max_inf)
        jw_pv.SetInterpolation(UsdGeom.Tokens.vertex)
        jw_pv.Set(jw_flat)

        # Reauthor editable dense BlendShape offsets & normalOffsets matching output topology.
        # Block any inherited sparse pointIndices and stale-length normalOffsets.
        for bs_name, bs_target in zip(src_bs_names, src_bs_targets):
            shape = morph_by_id[bs_name]
            bs_prim = stage.OverridePrim(str(bs_target))
            bs = UsdSkel.BlendShape(bs_prim)
            bs.CreatePointIndicesAttr().Block()
            bs.GetOffsetsAttr().Set([
                Gf.Vec3f(
                    float(shape["offsets_m"].get(vid, [0.0, 0.0, 0.0])[0]) / source_meters_per_unit,
                    float(shape["offsets_m"].get(vid, [0.0, 0.0, 0.0])[1]) / source_meters_per_unit,
                    float(shape["offsets_m"].get(vid, [0.0, 0.0, 0.0])[2]) / source_meters_per_unit,
                )
                for vid in vertex_ids
            ])
            n_deltas = shape.get("normal_deltas")
            if n_deltas:
                bs.GetNormalOffsetsAttr().Set([
                    Gf.Vec3f(*(n_deltas.get(vid, [0.0, 0.0, 0.0])))
                    for vid in vertex_ids
                ])
            else:
                bs.CreateNormalOffsetsAttr().Block()

    mesh_prim.SetCustomDataByKey("dcc_compute:writer_mode", writer_mode)
    mesh_prim.SetCustomDataByKey("dcc_compute:source_sha256", source_sha_before)
    mesh_prim.SetCustomDataByKey("dcc_compute:source_sublayer_rel", rel_sublayer)
    mesh_prim.SetCustomDataByKey("dcc_compute:stop_reason", str(result_report.get("stop_reason", "unknown")))
    mesh_prim.SetCustomDataByKey("dcc_compute:before_faces", len(source_counts))
    mesh_prim.SetCustomDataByKey("dcc_compute:after_faces", after_faces)
    mesh_prim.SetCustomDataByKey("dcc_compute:collapse_count", len(collapses))
    mesh_prim.SetCustomDataByKey("dcc_compute:vertex_ids", json.dumps(vertex_ids))
    mesh_prim.SetCustomDataByKey("dcc_compute:face_ids", json.dumps(face_ids))
    if vertex_map is not None:
        mesh_prim.SetCustomDataByKey("dcc_compute:vertex_map", json.dumps(vertex_map))
    if face_map is not None:
        mesh_prim.SetCustomDataByKey("dcc_compute:face_map", json.dumps(face_map))
    mesh_prim.SetCustomDataByKey("dcc_compute:uv_sets", json.dumps(out_sets))
    mesh_prim.SetCustomDataByKey("dcc_compute:face_charts", json.dumps({fid: surface["faces"][fid]["charts"] for fid in face_ids}))

    root_layer.Save()

    source_sha_after = file_sha256(source_path)
    if source_sha_before != source_sha_after:
        raise AssetIoError("Source USD asset was unexpectedly mutated during rigged result layer write.")

    return {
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
        "joint_count": len(out_joint_paths),
        "morph_count": len(src_bs_names),
        "material_face_counts": {k: len(v) for k, v in sorted(by_material.items())},
    }
