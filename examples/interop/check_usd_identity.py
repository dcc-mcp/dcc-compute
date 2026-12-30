"""Verify zero-reduction USD identity round-trip, refusals, and host parity.

Usage:
  python examples/interop/check_usd_identity.py <dcc-compute-exe> [--work-dir DIR] [--blender EXE]
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from usd_asset_io import (  # noqa: E402
    AssetIoError,
    build_identity_fixture,
    compare_corner_equivalence,
    measure_identity_roundtrip,
    read_usd_snapshot,
    write_usd_asset,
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


def _check_blender_roundtrip(blender_exe: Path, source_usd: Path, work_dir: Path) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_blender_usd_identity.py"
    blend_path = work_dir / "reopened_identity.blend"
    out_json = work_dir / "blender_snapshot.json"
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
            str(source_usd),
            str(blend_path),
            str(out_json),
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
    return {
        "blender_version": native_data["blender_version"],
        "blend_file_bytes": native_data["blend_bytes"],
        "save_reopen_verified": native_data["save_reopen_verified"],
        "uv_layers": native_data["uv_layers"],
        "material_slots": native_data["material_slots"],
        "comparison_without_custom_tangent": cmp_no_tangent,
        "passed": native_data["save_reopen_verified"] and cmp_no_tangent["passed"],
    }


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli_binary", type=Path, help="Path to dcc-compute executable")
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory for temporary USD/blend files")
    parser.add_argument("--blender", type=Path, default=None, help="Optional Blender executable for native save/reopen")
    args = parser.parse_args(argv)

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="dcc-compute-usd-identity-")
        work_dir = Path(temp_ctx.name)

    try:
        roundtrip = measure_identity_roundtrip(args.cli_binary, work_dir)
        renum = _check_renumbering_invariance()
        morph = _check_morph_refusal(work_dir)
        openusd_pkg = _check_openusd_package(
            Path(roundtrip["source_usd"]["path"]),
            Path(roundtrip["result_layer_usd"]["path"]),
        )
        summary: Dict[str, Any] = {
            "roundtrip": roundtrip,
            "renumbering_invariance": renum,
            "morph_refusal": morph,
            "dcc_mcp_openusd": openusd_pkg,
        }
        all_passed = roundtrip["passed"] and renum["passed"] and morph["passed"] and openusd_pkg["passed"]
        if args.blender is not None:
            blender_res = _check_blender_roundtrip(
                args.blender,
                Path(roundtrip["source_usd"]["path"]),
                work_dir,
            )
            summary["blender_native_roundtrip"] = blender_res
            all_passed = all_passed and blender_res["passed"]
        summary["all_passed"] = all_passed
        print(json.dumps(summary, indent=2))
        return 0 if all_passed else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
