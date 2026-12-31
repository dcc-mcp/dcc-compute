"""Verify zero-reduction USD identity round-trip, refusals, and host parity.

Usage:
  python examples/interop/check_usd_identity.py <dcc-compute-exe> [--work-dir DIR] [--blender EXE]
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from usd_asset_io import (  # noqa: E402
    DEFAULT_GRID_TEXTURE_PATH,
    DEFAULT_GRID_TEXTURE_SHA256,
    AssetIoError,
    build_identity_fixture,
    compare_corner_equivalence,
    file_sha256,
    measure_identity_roundtrip,
    read_usd_snapshot,
    validate_usd_dependencies,
    write_usd_asset,
    write_usd_result_layer,
)


def _check_renumbering_invariance() -> Dict[str, Any]:
    ref = build_identity_fixture()
    reordered = copy.deepcopy(ref)

    # Reverse vertex table and remap face vertex indices
    verts = reordered["object"]["vertices"]
    n_verts = len(verts)
    reordered["object"]["vertices"] = [
        {"id": "renamed_{}".format(i), "position": v["position"]}
        for i, v in enumerate(reversed(verts))
    ]
    faces = reordered["object"]["faces"]
    new_faces = []
    new_materials = {}
    new_surface_faces = {}
    for fi, face in enumerate(reversed(faces)):
        new_fid = "face_renum_{}".format(fi)
        # Rotate corner order cyclically (preserves winding!) and remap vertex indices
        old_vi = face["vertices"]
        remapped = [n_verts - 1 - idx for idx in (old_vi[1], old_vi[2], old_vi[0])]
        new_faces.append({"id": new_fid, "vertices": remapped})
        new_materials[new_fid] = ref["face_materials"][face["id"]]
        old_sf = ref["attributes"]["surface"]["faces"][face["id"]]
        c = old_sf["corners"]
        new_surface_faces[new_fid] = {
            "charts": old_sf["charts"],
            "corners": [c[1], c[2], c[0]],
        }
    reordered["object"]["faces"] = new_faces
    reordered["face_materials"] = new_materials
    reordered["attributes"]["surface"]["faces"] = new_surface_faces

    pos_result = compare_corner_equivalence(ref, reordered)

    # Negative check: perturb one corner normal on the shared edge
    tampered = copy.deepcopy(reordered)
    tampered["attributes"]["surface"]["faces"]["face_renum_0"]["corners"][0]["normal"] = [1.0, 0.0, 0.0]
    neg_normal = compare_corner_equivalence(ref, tampered)

    # Negative check: perturb one UV coordinate
    tampered_uv = copy.deepcopy(reordered)
    tampered_uv["attributes"]["surface"]["faces"]["face_renum_0"]["corners"][0]["uv"][1][0] += 0.01
    neg_uv = compare_corner_equivalence(ref, tampered_uv)

    passed = pos_result["passed"] and not neg_normal["passed"] and not neg_uv["passed"]
    return {
        "renumbered_matches": pos_result["passed"],
        "tampered_normal_rejected": not neg_normal["passed"],
        "tampered_uv_rejected": not neg_uv["passed"],
        "passed": passed,
    }


def _check_morph_refusal(work_dir: Path) -> Dict[str, Any]:
    from pxr import Usd, UsdGeom, UsdSkel  # type: ignore

    morph_usd = work_dir / "morph_refusal.usda"
    if morph_usd.exists():
        morph_usd.unlink()
    stage = Usd.Stage.CreateNew(str(morph_usd))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Mesh.Define(stage, "/World/mesh")
    UsdSkel.BlendShape.Define(stage, "/World/mesh/smile")
    stage.GetRootLayer().Save()

    refused = False
    reason = ""
    try:
        read_usd_snapshot(morph_usd)
    except AssetIoError as exc:
        refused = True
        reason = str(exc)

    return {
        "refused": refused,
        "reason": reason,
        "passed": refused and "morph_target_prim" in reason,
    }


def _check_openusd_package(source_usd: Path, result_usd: Path) -> Dict[str, Any]:
    if importlib.util.find_spec("dcc_mcp_openusd") is None:
        return {"available": False, "passed": True, "note": "dcc-mcp-openusd not installed in this Python env"}
    import dcc_mcp_openusd  # type: ignore

    source_val = dcc_mcp_openusd.validate_stage(str(source_usd))
    result_val = dcc_mcp_openusd.validate_stage(str(result_usd))
    source_valid = bool(source_val.get("valid", source_val.get("success", False))) if isinstance(source_val, dict) else bool(source_val)
    result_valid = bool(result_val.get("valid", result_val.get("success", False))) if isinstance(result_val, dict) else bool(result_val)
    return {
        "available": True,
        "version": getattr(dcc_mcp_openusd, "__version__", "unknown"),
        "source_valid": source_valid,
        "result_valid": result_valid,
        "source_summary": source_val.get("summary") if isinstance(source_val, dict) else None,
        "result_summary": result_val.get("summary") if isinstance(result_val, dict) else None,
        "passed": source_valid and result_valid,
    }


def _make_alt_png_bytes() -> bytes:
    """Return a valid deterministic 2x2 RGBA PNG distinct from the fixture PNG."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    rows = bytes([
        0, 20, 20, 20, 255,   20, 20, 20, 255,
        0, 20, 20, 20, 255,   20, 20, 20, 255,
    ])
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows, level=9)) + chunk(b"IEND", b"")


def _run_fresh_dependency_probe(result_usd: Path, consumer_root: Path, unrelated_cwd: Path) -> Dict[str, Any]:
    """Open `result_usd` in a fresh Python subprocess from an unrelated cwd."""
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


def _check_relocatable_dependencies(work_dir: Path, roundtrip: Dict[str, Any]) -> Dict[str, Any]:
    """Move an unflattened SDK-authored USD tree and verify fresh-process reopen & negatives."""
    producer_root = work_dir / "producer_tree"
    consumer_root = work_dir / "consumer_tree"
    unrelated_cwd = work_dir / "unrelated_cwd"
    for p in (producer_root, consumer_root, unrelated_cwd):
        if p.exists():
            shutil.rmtree(str(p))
    unrelated_cwd.mkdir(parents=True, exist_ok=True)

    # Copy the SDK-authored unflattened tree from roundtrip into producer_root
    src_root = Path(roundtrip["result_layer_usd"]["path"]).resolve().parent
    shutil.copytree(str(src_root), str(producer_root))

    prod_source = producer_root / "source" / "identity_source.usda"
    prod_result = producer_root / "identity_result_layer.usda"
    prod_png = producer_root / "source" / "textures" / DEFAULT_GRID_TEXTURE_PATH.name

    source_sha_before = file_sha256(prod_source)
    result_sha_before = file_sha256(prod_result)
    png_sha_before = file_sha256(prod_png)

    # Relocate the entire tree and delete producer_root completely.
    shutil.move(str(producer_root), str(consumer_root))
    producer_absent = not producer_root.exists()

    cons_source = consumer_root / "source" / "identity_source.usda"
    cons_result = consumer_root / "identity_result_layer.usda"
    cons_png = consumer_root / "source" / "textures" / DEFAULT_GRID_TEXTURE_PATH.name

    # Positive fresh-process check from an unrelated working directory.
    pos = _run_fresh_dependency_probe(cons_result, consumer_root, unrelated_cwd)
    bytes_preserved = (
        file_sha256(cons_source) == source_sha_before
        and file_sha256(cons_result) == result_sha_before
        and file_sha256(cons_png) == png_sha_before
        and png_sha_before == DEFAULT_GRID_TEXTURE_SHA256
    )

    # Negative 1: missing PNG (stage still opens, dependency validation MUST fail).
    orig_png_bytes = cons_png.read_bytes()
    cons_png.unlink()
    neg_missing = _run_fresh_dependency_probe(cons_result, consumer_root, unrelated_cwd)

    # Negative 2: substituted PNG with different bytes (stage opens & file exists, digest MUST fail).
    cons_png.write_bytes(_make_alt_png_bytes())
    neg_substituted = _run_fresh_dependency_probe(cons_result, consumer_root, unrelated_cwd)

    # Restore exact fixture PNG and confirm recovery.
    cons_png.write_bytes(orig_png_bytes)
    restored = _run_fresh_dependency_probe(cons_result, consumer_root, unrelated_cwd)

    # Negative 3: absolute sublayer path MUST be rejected as non-relocatable.
    from pxr import Usd  # type: ignore

    abs_layer_path = work_dir / "abs_sublayer_negative.usda"
    if abs_layer_path.exists():
        abs_layer_path.unlink()
    abs_stage = Usd.Stage.CreateNew(str(abs_layer_path))
    abs_stage.GetRootLayer().subLayerPaths.append(str(cons_source.resolve()))
    abs_stage.GetRootLayer().Save()
    neg_absolute = validate_usd_dependencies(abs_layer_path, root_dir=consumer_root)

    # Negative 4: incomplete non-zero LOD report (missing surface attributes) MUST be refused.
    fake_lod_report = {
        "object": {"id": "identity_patch", "vertices": [{"id": "v0", "position": [0.0, 0.0, 0.0]}], "faces": [{"id": "t0", "vertices": [0, 0, 0]}]},
        "after": {"faces": 1},
        "collapses": [{"kept": "v0", "removed": "v1"}],
        "stop_reason": "target_reached",
    }
    lod_refused = False
    lod_reason = ""
    try:
        write_usd_result_layer(cons_source, fake_lod_report, work_dir / "refused_lod.usda")
    except AssetIoError as exc:
        lod_refused = True
        lod_reason = str(exc)

    # Negative 5: duplicate destination texture filename with distinct content MUST be refused.
    alt_dir_a = work_dir / "dup_src_a"
    alt_dir_b = work_dir / "dup_src_b"
    alt_dir_a.mkdir(parents=True, exist_ok=True)
    alt_dir_b.mkdir(parents=True, exist_ok=True)
    dup_a = alt_dir_a / "grid.png"
    dup_b = alt_dir_b / "grid.png"
    dup_a.write_bytes(DEFAULT_GRID_TEXTURE_PATH.read_bytes())
    dup_b.write_bytes(_make_alt_png_bytes())
    dup_fix = build_identity_fixture()
    dup_fix["attributes"]["surface"]["textures"]["mat_a"].append(
        {"id": "albedo_a_extra", "uv_set": "UVMap", "sha256": "3" * 64}
    )
    collision_refused = False
    try:
        write_usd_asset(
            dup_fix,
            work_dir / "dup_collision.usda",
            texture_files={"albedo_a": dup_a, "albedo_a_extra": dup_b},
        )
    except AssetIoError as exc:
        collision_refused = "collision" in str(exc).lower()

    # Negative 6: broken USD reference MUST fail via composition_errors.
    ref_layer_path = work_dir / "broken_ref_negative.usda"
    if ref_layer_path.exists():
        ref_layer_path.unlink()
    ref_stage = Usd.Stage.CreateNew(str(ref_layer_path))
    broken_prim = ref_stage.DefinePrim("/World/BrokenRef")
    broken_prim.GetReferences().AddReference("./does_not_exist.usda")
    ref_stage.GetRootLayer().Save()
    neg_broken_ref = validate_usd_dependencies(ref_layer_path, root_dir=work_dir)

    # Negative 7: unbound second metadata texture copied onto mat_a MUST fail when removed.
    extra_dir = work_dir / "unbound_meta_tree"
    if extra_dir.exists():
        shutil.rmtree(str(extra_dir))
    extra_tex_path = alt_dir_b / "secondary.png"
    extra_tex_path.write_bytes(_make_alt_png_bytes())
    extra_fix = build_identity_fixture()
    extra_fix["attributes"]["surface"]["textures"]["mat_a"].append(
        {"id": "albedo_a_secondary", "uv_set": "UVMap", "sha256": "4" * 64}
    )
    extra_usd = extra_dir / "source" / "mesh.usda"
    write_usd_asset(
        extra_fix,
        extra_usd,
        texture_files={"albedo_a": DEFAULT_GRID_TEXTURE_PATH, "albedo_a_secondary": extra_tex_path},
    )
    (extra_dir / "source" / "textures" / "secondary.png").unlink()
    neg_unbound_meta = validate_usd_dependencies(extra_usd, root_dir=extra_dir)

    unique_resolved_files = {item["relative_to_root"] for item in pos["resolved_assets"]}
    passed = (
        producer_absent
        and bytes_preserved
        and pos["passed"]
        and len(pos["layers"]) == 2
        and len(unique_resolved_files) == 1
        and len(pos["composition_errors"]) == 0
        and neg_missing["stage_open"]
        and not neg_missing["passed"]
        and len(neg_missing["missing_assets"]) >= 1
        and neg_substituted["stage_open"]
        and not neg_substituted["passed"]
        and len(neg_substituted["digest_mismatches"]) >= 1
        and restored["passed"]
        and not neg_absolute["passed"]
        and len(neg_absolute["absolute_dependencies"]) >= 1
        and lod_refused
        and "attributes.fields.surface" in lod_reason
        and collision_refused
        and not neg_broken_ref["passed"]
        and len(neg_broken_ref["composition_errors"]) >= 1
        and not neg_unbound_meta["passed"]
        and len(neg_unbound_meta["missing_assets"]) >= 1
    )
    return {
        "producer_absent": producer_absent,
        "consumer_result_usd": str(cons_result),
        "consumer_root": str(consumer_root),
        "bytes_preserved": bytes_preserved,
        "fixture_png_sha256": png_sha_before,
        "positive_fresh_process": {
            "passed": pos["passed"],
            "layers": len(pos["layers"]),
            "resolved_refs": len(pos["resolved_assets"]),
            "unique_resolved_files": len(unique_resolved_files),
            "unverified_assets": len(pos["unverified_assets"]),
            "composition_errors": len(pos["composition_errors"]),
            "missing_assets": len(pos["missing_assets"]),
            "absolute_dependencies": len(pos["absolute_dependencies"]),
            "digest_mismatches": len(pos["digest_mismatches"]),
        },
        "negative_missing_png": {
            "stage_open": neg_missing["stage_open"],
            "passed": neg_missing["passed"],
            "missing_assets": len(neg_missing["missing_assets"]),
        },
        "negative_substituted_png": {
            "stage_open": neg_substituted["stage_open"],
            "passed": neg_substituted["passed"],
            "digest_mismatches": len(neg_substituted["digest_mismatches"]),
        },
        "restored_after_negatives": restored["passed"],
        "negative_absolute_sublayer": {
            "passed": neg_absolute["passed"],
            "absolute_dependencies": len(neg_absolute["absolute_dependencies"]),
        },
        "negative_nonzero_lod_writer_refusal": {
            "refused": lod_refused,
            "reason": lod_reason,
        },
        "negative_texture_filename_collision": {
            "refused": collision_refused,
        },
        "negative_broken_reference_composition_error": {
            "passed": neg_broken_ref["passed"],
            "composition_errors": len(neg_broken_ref["composition_errors"]),
        },
        "negative_unbound_metadata_texture_missing": {
            "passed": neg_unbound_meta["passed"],
            "missing_assets": len(neg_unbound_meta["missing_assets"]),
        },
        "passed": passed,
    }


def _check_blender_roundtrip(
    blender_exe: Path,
    source_usd: Path,
    work_dir: Path,
    expected_sha256: Optional[str] = None,
    consumer_root: Optional[Path] = None,
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_blender_usd_identity.py"
    blend_path = work_dir / "reopened_identity.blend"
    out_json = work_dir / "blender_snapshot.json"
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(helper),
        "--",
        str(source_usd),
        str(blend_path),
        str(out_json),
        expected_sha256 or "",
        str(consumer_root) if consumer_root is not None else "",
    ]
    proc = subprocess.run(
        cmd,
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
    ref_req, _ = read_usd_snapshot(source_usd)
    # Blender does not author dcc-compute's custom float4 primvars:tangents during
    # native USD import/save/reopen, so compare positions, winding, corner normals,
    # both named UV sets, and material IDs explicitly and report tangents separately.
    cmp_no_tangent = compare_corner_equivalence(
        ref_req,
        native_data["snapshot"],
        tol_digits=4,
        ignore_tangent=True,
    )
    tex_ok = True
    if expected_sha256:
        tc = native_data.get("texture_check", {})
        tex_ok = bool(
            tc.get("has_image_texture")
            and tc.get("exists")
            and tc.get("under_consumer_root")
            and tc.get("digest_matches")
        )
    return {
        "blender_version": native_data["blender_version"],
        "blend_file_bytes": native_data["blend_bytes"],
        "save_reopen_verified": native_data["save_reopen_verified"],
        "editable_property_value": native_data.get("editable_property_value"),
        "uv_layers": native_data["uv_layers"],
        "material_slots": native_data["material_slots"],
        "texture_check": native_data.get("texture_check"),
        "comparison_without_custom_tangent": cmp_no_tangent,
        "passed": native_data["save_reopen_verified"] and cmp_no_tangent["passed"] and tex_ok,
    }


def _check_maya_roundtrip(
    mayapy_exe: Path,
    source_usd: Path,
    work_dir: Path,
    expected_sha256: Optional[str] = None,
    consumer_root: Optional[Path] = None,
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_maya_usd_identity.py"
    maya_scene = work_dir / "reopened_identity.ma"
    out_json = work_dir / "maya_snapshot.json"
    proc = subprocess.run(
        [
            str(mayapy_exe),
            str(helper),
            str(source_usd),
            str(maya_scene),
            str(out_json),
            expected_sha256 or "",
            str(consumer_root) if consumer_root is not None else "",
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
        "passed": (
            native_data.get("save_reopen_verified", False)
            and native_data.get("face_count") == 2
            and uv_ok
            and tex_ok
        ),
    }


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli_binary", type=Path, help="Path to dcc-compute executable")
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory for temporary USD/blend files")
    parser.add_argument("--blender", type=Path, default=None, help="Optional Blender executable for native save/reopen")
    parser.add_argument("--maya-py", type=Path, default=None, help="Optional mayapy executable for native save/reopen")
    args = parser.parse_args(argv)

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="dcc-compute-usd-identity-")
        work_dir = Path(temp_ctx.name)

    try:
        roundtrip_dir = work_dir / "roundtrip_tree"
        roundtrip = measure_identity_roundtrip(
            args.cli_binary,
            roundtrip_dir,
            texture_files={"albedo_a": DEFAULT_GRID_TEXTURE_PATH},
        )
        relocation = _check_relocatable_dependencies(work_dir, roundtrip)
        renum = _check_renumbering_invariance()
        morph = _check_morph_refusal(work_dir)
        openusd_pkg = _check_openusd_package(
            Path(roundtrip["source_usd"]["path"]),
            Path(roundtrip["result_layer_usd"]["path"]),
        )
        summary: Dict[str, Any] = {
            "roundtrip": roundtrip,
            "relocation_and_negatives": relocation,
            "renumbering_invariance": renum,
            "morph_refusal": morph,
            "dcc_mcp_openusd": openusd_pkg,
        }
        all_passed = (
            roundtrip["passed"]
            and relocation["passed"]
            and renum["passed"]
            and morph["passed"]
            and openusd_pkg["passed"]
        )
        consumer_result = Path(relocation["consumer_result_usd"])
        consumer_root = Path(relocation["consumer_root"])
        if args.blender is not None:
            blender_res = _check_blender_roundtrip(
                args.blender,
                consumer_result,
                work_dir,
                expected_sha256=DEFAULT_GRID_TEXTURE_SHA256,
                consumer_root=consumer_root,
            )
            summary["blender_native_roundtrip"] = blender_res
            all_passed = all_passed and blender_res["passed"]
        if args.maya_py is not None:
            maya_res = _check_maya_roundtrip(
                args.maya_py,
                consumer_result,
                work_dir,
                expected_sha256=DEFAULT_GRID_TEXTURE_SHA256,
                consumer_root=consumer_root,
            )
            summary["maya_native_roundtrip"] = maya_res
            all_passed = all_passed and maya_res["passed"]
        summary["all_passed"] = all_passed
        print(json.dumps(summary, indent=2))
        return 0 if all_passed else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
