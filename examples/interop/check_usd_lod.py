"""Verify nonzero LOD USD result-layer authoring, remapping, refusals, and host parity.

Usage:
  python examples/interop/check_usd_lod.py <dcc-compute-exe> [--work-dir DIR] [--blender EXE] [--maya-py EXE]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from usd_asset_io import (  # noqa: E402
    DEFAULT_GRID_TEXTURE_PATH,
    DEFAULT_GRID_TEXTURE_SHA256,
    AssetIoError,
    _orthogonal_tangent,
    _unit_vec,
    compare_corner_equivalence,
    file_sha256,
    read_usd_snapshot,
    run_cli_identity_solve,
    validate_usd_dependencies,
    write_usd_asset,
    write_usd_result_layer,
)


def _make_alt_png_bytes() -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    rows = bytes([
        0, 220, 40, 40, 255,   40, 220, 40, 255,
        0, 40, 40, 220, 255,   220, 220, 40, 255,
    ])
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows, level=9)) + chunk(b"IEND", b"")


def _build_grid_lod_fixture(
    object_id: str,
    revision: str,
    nx: int,
    ny: int,
    target_faces: int,
    max_collapses: int,
    asymmetric: bool = False,
    max_deviation_m: float = 0.005,
    max_normal_deg: float = 15.0,
) -> Dict[str, Any]:
    """Build a synthetic triangulated grid mesh with 2 UV sets, normals, tangents, and 2 materials."""
    vertices: List[Dict[str, Any]] = []
    positions: List[Tuple[float, float, float]] = []
    vert_normals: List[List[float]] = []
    for j in range(ny + 1):
        v_norm = float(j) / float(ny)
        for i in range(nx + 1):
            u_norm = float(i) / float(nx)
            if asymmetric:
                x = -0.5 + 1.15 * (u_norm ** 1.18)
                y = -0.4 + 0.95 * (v_norm ** 0.88)
                z = 0.015 * math.sin(math.pi * u_norm) * math.cos(0.5 * math.pi * (v_norm - 0.5))
                # Analytic smooth normal for the curved heightfield so edges are collapsible.
                dz_du = 0.015 * math.pi * math.cos(math.pi * u_norm) * math.cos(0.5 * math.pi * (v_norm - 0.5))
                dz_dv = -0.015 * 0.5 * math.pi * math.sin(math.pi * u_norm) * math.sin(0.5 * math.pi * (v_norm - 0.5))
                dx_du = max(1e-6, 1.15 * 1.18 * (max(u_norm, 1e-4) ** 0.18))
                dy_dv = max(1e-6, 0.95 * 0.88 * (max(v_norm, 1e-4) ** -0.12))
                vert_normals.append(_unit_vec([-dz_du / dx_du, -dz_dv / dy_dv, 1.0]))
            else:
                x = -0.5 + u_norm
                y = -0.5 + v_norm
                z = 0.0
                vert_normals.append([0.0, 0.0, 1.0])
            vertices.append({"id": "v{}".format(j * (nx + 1) + i), "position": [x, y, z]})
            positions.append((x, y, z))

    faces: List[Dict[str, Any]] = []
    face_materials: Dict[str, str] = {}
    surface_faces: Dict[str, Any] = {}
    f_idx = 0
    for j in range(ny):
        for i in range(nx):
            v00 = j * (nx + 1) + i
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            # Two materials split along x midline for multi-subset validation.
            mat_id = "mat_a" if i < max(1, nx // 2) else "mat_b"
            for tri in ([v00, v10, v11], [v00, v11, v01]):
                fid = "t{}".format(f_idx)
                f_idx += 1
                faces.append({"id": fid, "vertices": tri})
                face_materials[fid] = mat_id

                corners = []
                for vi in tri:
                    px, py, _ = positions[vi]
                    n_vec = vert_normals[vi]
                    t_vec = _orthogonal_tangent(n_vec, [1.0, 0.0, 0.0], 1.0)
                    if asymmetric:
                        u0 = 0.05 + 0.85 * ((px + 0.5) / 1.15)
                        v0 = 0.08 + 0.80 * ((py + 0.4) / 0.95)
                        u1 = 0.10 + 0.72 * u0 + 0.04 * v0
                        v1 = 0.12 + 0.70 * v0
                    else:
                        u0 = px + 0.5
                        v0 = py + 0.5
                        u1 = 0.125 + 0.75 * u0
                        v1 = 0.125 + 0.75 * v0
                    corners.append({
                        "uv": [[u0, v0], [u1, v1]],
                        "normal": n_vec,
                        "tangent": t_vec,
                    })
                surface_faces[fid] = {
                    "charts": ["main", "light"],
                    "corners": corners,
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
                "faces": surface_faces,
                "max_density_change": 0.25 if asymmetric else 0.05,
                "max_normal_deg": max_normal_deg,
                "texel_weight_m": 0.0001,
            }
        },
        "_interop_meta": {
            "up_axis": "Z",
            "uv_sharing_mode": {
                "UVMap": "shared",
                "Lightmap": "split_coincident",
            },
        },
    }


def _run_fresh_dependency_probe(result_usd: Path, consumer_root: Path, unrelated_cwd: Path) -> Dict[str, Any]:
    probe = (
        "import json, sys; from pathlib import Path; "
        "sys.path.insert(0, sys.argv[1]); "
        "from usd_asset_io import validate_usd_dependencies; "
        "print(json.dumps(validate_usd_dependencies(Path(sys.argv[2]), root_dir=Path(sys.argv[3]))))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(SCRIPT_DIR), str(result_usd), str(consumer_root)],
        cwd=str(unrelated_cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def _check_blender_lod(
    blender_exe: Path,
    result_usd: Path,
    work_dir: Path,
    expected_faces: int,
    expected_sha256: str,
    consumer_root: Path,
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_blender_usd_identity.py"
    blend_path = work_dir / "reopened_lod.blend"
    out_json = work_dir / "blender_lod_snapshot.json"
    proc = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(helper),
            "--",
            str(result_usd),
            str(blend_path),
            str(out_json),
            expected_sha256,
            str(consumer_root),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": proc.stderr.decode("utf-8", errors="replace")[-1200:],
        }
    native_data = json.loads(out_json.read_text(encoding="utf-8"))
    ref_req, _ = read_usd_snapshot(result_usd)
    # Blender quantizes custom corner normals on USD import/save/reopen (~5e-5 max delta on curved meshes).
    cmp_no_tangent = compare_corner_equivalence(
        ref_req,
        native_data["snapshot"],
        tol_digits=3,
        ignore_tangent=True,
    )
    tc = native_data.get("texture_check", {})
    tex_ok = bool(
        tc.get("has_image_texture")
        and tc.get("exists")
        and tc.get("under_consumer_root")
        and tc.get("digest_matches")
    )
    face_count = len(native_data["snapshot"]["object"]["faces"])
    return {
        "blender_version": native_data["blender_version"],
        "blend_file_bytes": native_data["blend_bytes"],
        "save_reopen_verified": native_data["save_reopen_verified"],
        "editable_property_value": native_data.get("editable_property_value"),
        "face_count": face_count,
        "expected_faces": expected_faces,
        "uv_layers": native_data["uv_layers"],
        "material_slots": native_data["material_slots"],
        "texture_check": tc,
        "comparison_without_custom_tangent": cmp_no_tangent,
        "passed": (
            native_data["save_reopen_verified"]
            and face_count == expected_faces
            and cmp_no_tangent["passed"]
            and tex_ok
        ),
    }


def _check_maya_lod(
    mayapy_exe: Path,
    result_usd: Path,
    work_dir: Path,
    expected_faces: int,
    expected_sha256: str,
    consumer_root: Path,
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_maya_usd_identity.py"
    maya_scene = work_dir / "reopened_lod.ma"
    out_json = work_dir / "maya_lod_snapshot.json"
    proc = subprocess.run(
        [
            str(mayapy_exe),
            str(helper),
            str(result_usd),
            str(maya_scene),
            str(out_json),
            expected_sha256,
            str(consumer_root),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": (proc.stderr.decode("utf-8", errors="replace") + proc.stdout.decode("utf-8", errors="replace"))[-1200:],
        }
    native_data = json.loads(out_json.read_text(encoding="utf-8"))
    tc = native_data.get("texture_check", {})
    tex_ok = bool(
        tc.get("exists")
        and tc.get("under_consumer_root")
        and tc.get("digest_matches")
        and tc.get("connected_to")
        and tc.get("bound_shading_engines")
    )
    uv_ok = {"Lightmap", "UVMap"}.issubset(set(native_data.get("uv_sets", [])))
    return {
        **native_data,
        "expected_faces": expected_faces,
        "passed": (
            native_data.get("save_reopen_verified", False)
            and native_data.get("face_count") == expected_faces
            and uv_ok
            and tex_ok
        ),
    }


def _run_lod_case(
    name: str,
    fixture: Dict[str, Any],
    cli_binary: Path,
    work_dir: Path,
    texture_path: Path,
    expected_sha256: str,
    blender_exe: Optional[Path] = None,
    mayapy_exe: Optional[Path] = None,
) -> Dict[str, Any]:
    case_dir = work_dir / name
    producer_root = case_dir / "producer_tree"
    consumer_root = case_dir / "consumer_tree"
    unrelated_cwd = case_dir / "unrelated_cwd"
    for p in (producer_root, consumer_root, unrelated_cwd):
        if p.exists():
            shutil.rmtree(str(p))
    unrelated_cwd.mkdir(parents=True, exist_ok=True)

    source_usd = producer_root / "source" / "{}_source.usda".format(name)
    result_usd = producer_root / "{}_lod_result_layer.usda".format(name)

    t0 = time.perf_counter()
    source_info = write_usd_asset(fixture, source_usd, texture_files={"albedo_a": texture_path})
    write_source_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    decoded_req, source_loss = read_usd_snapshot(source_usd)
    decode_ms = (time.perf_counter() - t1) * 1000.0

    decoded_req["target_faces"] = fixture["target_faces"]
    decoded_req["max_collapses"] = fixture["max_collapses"]
    decoded_req["max_deviation_m"] = fixture["max_deviation_m"]
    decoded_req["simplify_boundary"] = bool(fixture.get("simplify_boundary", False))
    decoded_req["attributes"]["surface"]["max_density_change"] = fixture["attributes"]["surface"]["max_density_change"]
    decoded_req["attributes"]["surface"]["max_normal_deg"] = fixture["attributes"]["surface"]["max_normal_deg"]

    envelope, solve_metrics = run_cli_identity_solve(cli_binary, decoded_req)
    report = envelope["report"]

    t2 = time.perf_counter()
    result_info = write_usd_result_layer(source_usd, report, result_usd)
    write_result_ms = (time.perf_counter() - t2) * 1000.0

    # Compare solver reduced output vs independently reopened USD result layer.
    solver_snapshot = {
        "unit": report.get("unit", decoded_req["unit"]),
        "object": report["object"],
        "face_materials": report["face_materials"],
        "attributes": report["attributes"]["fields"],
    }
    reopened_req, reopened_loss = read_usd_snapshot(result_usd)
    equiv = compare_corner_equivalence(solver_snapshot, reopened_req, tol_digits=5)

    # Relocate unflattened tree and delete producer_root.
    shutil.move(str(producer_root), str(consumer_root))
    producer_absent = not producer_root.exists()
    cons_result = consumer_root / result_usd.name
    dep_pos = _run_fresh_dependency_probe(cons_result, consumer_root, unrelated_cwd)

    before_faces = len(fixture["object"]["faces"])
    after_faces = int(report["after"]["faces"])
    collapse_count = len(report.get("collapses", []))
    max_dev_m = float(report.get("sampled_deviation", {}).get("max_m", 0.0))

    summary: Dict[str, Any] = {
        "name": name,
        "input_revision": fixture["revision"],
        "output_revision": report.get("revision"),
        "before_faces": before_faces,
        "after_faces": after_faces,
        "collapse_count": collapse_count,
        "stop_reason": report["stop_reason"],
        "max_deviation_m": max_dev_m,
        "writer_mode": result_info["writer_mode"],
        "source_unchanged": result_info["source_unchanged"],
        "source_sha256": result_info["source_sha256"],
        "source_sublayer_path": result_info["source_sublayer_path"],
        "material_face_counts": result_info.get("material_face_counts"),
        "uv_topology_source": {k: v["unique_table_entries"] for k, v in source_loss["uv_topology"].items()},
        "uv_topology_result": {k: v["unique_table_entries"] for k, v in reopened_loss["uv_topology"].items()},
        "solver_vs_result_layer": equiv,
        "producer_absent": producer_absent,
        "relocated_dependencies": {
            "passed": dep_pos["passed"],
            "layers": len(dep_pos["layers"]),
            "resolved_assets": len(dep_pos["resolved_assets"]),
            "missing_assets": len(dep_pos["missing_assets"]),
            "digest_mismatches": len(dep_pos["digest_mismatches"]),
        },
        "metrics": {
            "write_source_ms": round(write_source_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "write_result_ms": round(write_result_ms, 3),
            **solve_metrics,
        },
    }

    passed = (
        after_faces < before_faces
        and collapse_count > 0
        and result_info["writer_mode"] == "nonzero_lod_reauthor"
        and result_info["source_unchanged"]
        and equiv["passed"]
        and producer_absent
        and dep_pos["passed"]
        and reopened_loss["uv_topology"]["Lightmap"]["unique_table_entries"] == after_faces * 3
        and solve_metrics["within_abi_limits"]
    )

    if blender_exe is not None:
        blender_res = _check_blender_lod(
            blender_exe,
            cons_result,
            case_dir,
            expected_faces=after_faces,
            expected_sha256=expected_sha256,
            consumer_root=consumer_root,
        )
        summary["blender_native"] = blender_res
        passed = passed and blender_res["passed"]
    if mayapy_exe is not None:
        maya_res = _check_maya_lod(
            mayapy_exe,
            cons_result,
            case_dir,
            expected_faces=after_faces,
            expected_sha256=expected_sha256,
            consumer_root=consumer_root,
        )
        summary["maya_native"] = maya_res
        passed = passed and maya_res["passed"]

    summary["passed"] = passed
    return summary


def _check_negative_refusals(work_dir: Path, source_fixture: Dict[str, Any], cli_binary: Path) -> Dict[str, Any]:
    neg_dir = work_dir / "negatives"
    if neg_dir.exists():
        shutil.rmtree(str(neg_dir))
    neg_dir.mkdir(parents=True, exist_ok=True)
    source_usd = neg_dir / "source.usda"
    write_usd_asset(source_fixture, source_usd, texture_files={"albedo_a": DEFAULT_GRID_TEXTURE_PATH})
    decoded_req, _ = read_usd_snapshot(source_usd)
    decoded_req["target_faces"] = source_fixture["target_faces"]
    decoded_req["max_collapses"] = source_fixture["max_collapses"]
    decoded_req["max_deviation_m"] = source_fixture["max_deviation_m"]
    decoded_req["simplify_boundary"] = bool(source_fixture.get("simplify_boundary", False))
    decoded_req["attributes"]["surface"]["max_density_change"] = source_fixture["attributes"]["surface"]["max_density_change"]
    decoded_req["attributes"]["surface"]["max_normal_deg"] = source_fixture["attributes"]["surface"]["max_normal_deg"]
    envelope, _ = run_cli_identity_solve(cli_binary, decoded_req)
    valid_report = envelope["report"]

    def _expect_refused(label: str, mutator: Any, expected_substr: str) -> Tuple[str, Dict[str, Any]]:
        bad = copy.deepcopy(valid_report)
        mutator(bad)
        refused = False
        reason = ""
        try:
            write_usd_result_layer(source_usd, bad, neg_dir / "{}.usda".format(label))
        except AssetIoError as exc:
            refused = True
            reason = str(exc)
        return label, {
            "refused": refused,
            "reason": reason,
            "passed": refused and expected_substr.lower() in reason.lower(),
        }

    cases = [
        _expect_refused("missing_surface", lambda r: r["attributes"]["fields"].pop("surface", None), "surface"),
        _expect_refused("unsupported_skin", lambda r: r["attributes"]["fields"].update({"skin": {"joints": []}}), "skin"),
        _expect_refused("unsupported_morphs", lambda r: r["attributes"]["fields"].update({"morphs": [{"id": "smile"}]}), "morph"),
        _expect_refused("unresolved_vertex_map", lambda r: r["vertex_map"].update({"v0": "missing_vertex"}), "vertex_map"),
        _expect_refused("unresolved_face_map", lambda r: r["face_map"].update({"t0": "missing_face"}), "face_map"),
        _expect_refused(
            "unknown_material",
            lambda r: r["face_materials"].update({r["object"]["faces"][0]["id"]: "nonexistent_mat"}),
            "material",
        ),
        _expect_refused(
            "missing_surface_face",
            lambda r: r["attributes"]["fields"]["surface"]["faces"].pop(r["object"]["faces"][0]["id"], None),
            "surface.faces",
        ),
        _expect_refused(
            "omitted_uv_set",
            lambda r: r["attributes"]["fields"]["surface"]["sets"].pop(),
            "uv",
        ),
    ]
    results = {label: info for label, info in cases}
    return {
        "cases": results,
        "passed": all(info["passed"] for info in results.values()),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli_binary", type=Path, help="Path to dcc-compute executable")
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory for temporary USD/host files")
    parser.add_argument("--blender", type=Path, default=None, help="Optional Blender executable for native verification")
    parser.add_argument("--maya-py", type=Path, default=None, help="Optional mayapy executable for native verification")
    args = parser.parse_args(argv)

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="dcc-compute-usd-lod-")
        work_dir = Path(temp_ctx.name)

    try:
        alt_png = work_dir / "asymmetric_alt.png"
        alt_png_bytes = _make_alt_png_bytes()
        alt_png.write_bytes(alt_png_bytes)
        alt_png_sha = file_sha256(alt_png)

        # Case 1: 32 -> 16 faces synthetic grid with 2 UV sets and 2 materials.
        grid_32_fixture = _build_grid_lod_fixture(
            object_id="lod_grid_32",
            revision="lod-grid-32to16-v1",
            nx=4,
            ny=4,
            target_faces=16,
            max_collapses=16,
            asymmetric=False,
        )
        case_grid = _run_lod_case(
            "grid_32_to_16",
            grid_32_fixture,
            args.cli_binary,
            work_dir,
            DEFAULT_GRID_TEXTURE_PATH,
            DEFAULT_GRID_TEXTURE_SHA256,
            blender_exe=args.blender,
            mayapy_exe=args.maya_py,
        )

        # Case 2: held-out asymmetric textured curved patch.
        asym_fixture = _build_grid_lod_fixture(
            object_id="lod_asym_patch",
            revision="lod-asym-heldout-v1",
            nx=4,
            ny=3,
            target_faces=12,
            max_collapses=12,
            asymmetric=True,
            max_deviation_m=0.05,
            max_normal_deg=45.0,
        )
        case_asym = _run_lod_case(
            "asymmetric_heldout",
            asym_fixture,
            args.cli_binary,
            work_dir,
            alt_png,
            alt_png_sha,
            blender_exe=args.blender,
            mayapy_exe=args.maya_py,
        )

        negatives = _check_negative_refusals(work_dir, grid_32_fixture, args.cli_binary)

        summary = {
            "grid_32_to_16": case_grid,
            "asymmetric_heldout": case_asym,
            "negatives": negatives,
            "all_passed": case_grid["passed"] and case_asym["passed"] and negatives["passed"],
        }
        print(json.dumps(summary, indent=2))
        return 0 if summary["all_passed"] else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
