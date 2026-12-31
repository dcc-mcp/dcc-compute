"""Verify editable rigged, animated, and morphed USD LOD result layers.

Usage:
  python examples/interop/check_usd_rig_lod.py <dcc-compute-exe> [--work-dir DIR] [--blender EXE] [--maya-py EXE]
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from usd_asset_io import (  # noqa: E402
    DEFAULT_GRID_TEXTURE_PATH,
    DEFAULT_GRID_TEXTURE_SHA256,
    AssetIoError,
    run_cli_identity_solve,
    validate_usd_dependencies,
)
from usd_skel_io import (  # noqa: E402
    build_rigged_fixture,
    evaluate_lbs_points,
    read_rigged_usd_snapshot,
    surface_deviation_m,
    write_rigged_usd_asset,
    write_rigged_usd_result_layer,
)


def _eval_pose_and_morph_errors(
    ref_req: Dict[str, Any],
    cand_req: Dict[str, Any],
    budget_m: float,
) -> Dict[str, Any]:
    ref_faces = [f["vertices"] for f in ref_req["object"]["faces"]]
    cand_faces = [f["vertices"] for f in cand_req["object"]["faces"]]
    morph_id = ref_req["attributes"]["morphs"][0]["id"] if ref_req["attributes"].get("morphs") else None
    results: List[Dict[str, Any]] = []
    all_ok = True
    for pose in ref_req["attributes"]["skin"]["poses"]:
        jw = pose["joint_world"]
        for m_label, m_weight in (("morph_0", 0.0), ("morph_half", 0.5), ("morph_full", 1.0)):
            mw = {morph_id: m_weight} if morph_id else {}
            ref_pts = evaluate_lbs_points(ref_req, jw, mw)
            cand_pts = evaluate_lbs_points(cand_req, jw, mw)
            stats = surface_deviation_m(ref_pts, ref_faces, cand_pts, cand_faces)
            passed = stats["max_m"] <= budget_m
            all_ok = all_ok and passed
            results.append({
                "pose_id": pose["id"],
                "objective": bool(pose["objective"]),
                "morph_state": m_label,
                "morph_weight": m_weight,
                "max_m": round(stats["max_m"], 6),
                "mean_m": round(stats["mean_m"], 6),
                "budget_m": budget_m,
                "passed": passed,
            })
    return {
        "cases": results,
        "max_error_m": max(r["max_m"] for r in results) if results else 0.0,
        "heldout_max_error_m": max((r["max_m"] for r in results if not r["objective"]), default=0.0),
        "all_within_budget": all_ok,
    }


def _check_fresh_dependencies(result_usd: Path, consumer_root: Path, unrelated_cwd: Path) -> Dict[str, Any]:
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


def _check_blender_rig(
    blender_exe: Path,
    result_usd: Path,
    work_dir: Path,
    expected_faces: int,
    expected_sha256: str,
    consumer_root: Path,
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_blender_usd_rig.py"
    blend_path = work_dir / "reopened_rig.blend"
    out_json = work_dir / "blender_rig_snapshot.json"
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
        return {"passed": False, "error": proc.stderr.decode("utf-8", errors="replace")[-1200:]}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    tc = data.get("texture_check", {})
    tex_ok = bool(tc.get("has_image_texture") and tc.get("exists") and tc.get("under_consumer_root") and tc.get("digest_matches"))
    data["expected_faces"] = expected_faces
    data["passed"] = bool(
        data.get("save_reopen_verified")
        and data.get("face_count") == expected_faces
        and data.get("has_armature")
        and data.get("has_armature_modifier")
        and not data.get("has_mesh_sequence_cache_modifier")
        and data.get("bone_edit_verified")
        and data.get("shape_keys", {}).get("has_shape_keys")
        and data.get("shape_key_edit_verified")
        and tex_ok
    )
    return data


def _check_maya_rig(
    mayapy_exe: Path,
    result_usd: Path,
    work_dir: Path,
    expected_faces: int,
    expected_sha256: str,
    consumer_root: Path,
) -> Dict[str, Any]:
    helper = SCRIPT_DIR / "check_maya_usd_rig.py"
    maya_scene = work_dir / "reopened_rig.ma"
    out_json = work_dir / "maya_rig_snapshot.json"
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
        return {"passed": False, "error": (proc.stderr.decode("utf-8", errors="replace") + proc.stdout.decode("utf-8", errors="replace"))[-1200:]}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    tc = data.get("texture_check", {})
    tex_ok = bool(tc.get("exists") and tc.get("under_consumer_root") and tc.get("digest_matches") and tc.get("connected_to"))
    data["expected_faces"] = expected_faces
    data["passed"] = bool(
        data.get("save_reopen_verified")
        and data.get("face_count") == expected_faces
        and len(data.get("joints", [])) >= 2
        and data.get("skin_cluster", {}).get("has_skin_cluster")
        and data.get("joint_edit_verified")
        and data.get("blend_shape", {}).get("has_blend_shape")
        and data.get("blend_shape_edit_verified")
        and tex_ok
    )
    return data


def _check_negative_refusals(source_usd: Path, valid_report: Dict[str, Any], work_dir: Path) -> Dict[str, Any]:
    neg_dir = work_dir / "negatives"
    neg_dir.mkdir(parents=True, exist_ok=True)

    def _expect(label: str, mutator: Any, substr: str) -> Tuple[str, Dict[str, Any]]:
        bad = copy.deepcopy(valid_report)
        mutator(bad)
        refused = False
        reason = ""
        try:
            write_rigged_usd_result_layer(source_usd, bad, neg_dir / "{}.usda".format(label))
        except AssetIoError as exc:
            refused = True
            reason = str(exc)
        return label, {"refused": refused, "reason": reason, "passed": refused and substr.lower() in reason.lower()}

    cases = [
        _expect("missing_skin", lambda r: r["attributes"]["fields"].pop("skin", None), "skin"),
        _expect("missing_morph", lambda r: r["attributes"]["fields"].pop("morphs", None), "morph"),
        _expect("reordered_joints", lambda r: r["attributes"]["fields"]["skin"]["joints"].reverse(), "parent"),
        _expect(
            "unnormalized_weights",
            lambda r: r["attributes"]["fields"]["skin"]["weights"].update(
                {r["object"]["vertices"][0]["id"]: [0.5, 0.2]}
            ),
            "normalized",
        ),
        _expect(
            "unresolved_vertex_map",
            lambda r: r["vertex_map"].update({"v0": "missing_vertex"}),
            "vertex_map",
        ),
    ]
    res = {k: v for k, v in cases}
    return {"cases": res, "passed": all(v["passed"] for v in res.values())}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli_binary", type=Path, help="Path to dcc-compute executable")
    parser.add_argument("--work-dir", type=Path, default=None, help="Directory for temporary USD/host files")
    parser.add_argument("--blender", type=Path, default=None, help="Optional Blender executable")
    parser.add_argument("--maya-py", type=Path, default=None, help="Optional mayapy executable")
    args = parser.parse_args(argv)

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        temp_ctx = None
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="dcc-compute-usd-rig-")
        work_dir = Path(temp_ctx.name)

    try:
        producer_root = work_dir / "producer_tree"
        consumer_root = work_dir / "consumer_tree"
        unrelated_cwd = work_dir / "unrelated_cwd"
        for p in (producer_root, consumer_root, unrelated_cwd):
            if p.exists():
                shutil.rmtree(str(p))
        unrelated_cwd.mkdir(parents=True, exist_ok=True)

        source_usd = producer_root / "source" / "rigged_source.usda"
        identity_usd = producer_root / "rigged_identity_layer.usda"
        reduced_usd = producer_root / "rigged_lod_result_layer.usda"

        fixture = build_rigged_fixture()
        t0 = time.perf_counter()
        source_info = write_rigged_usd_asset(fixture, source_usd, texture_files={"albedo_a": DEFAULT_GRID_TEXTURE_PATH})
        write_source_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        decoded_req, source_audit = read_rigged_usd_snapshot(source_usd)
        decode_ms = (time.perf_counter() - t1) * 1000.0

        # 1. No-reduction (identity) round trip
        id_req = copy.deepcopy(decoded_req)
        id_req["target_faces"] = len(fixture["object"]["faces"])
        id_req["max_collapses"] = 1
        id_req["max_deviation_m"] = fixture["max_deviation_m"]
        id_env, id_metrics = run_cli_identity_solve(args.cli_binary, id_req)
        id_report = id_env["report"]
        id_layer_info = write_rigged_usd_result_layer(source_usd, id_report, identity_usd)
        id_reopened_req, id_audit = read_rigged_usd_snapshot(identity_usd)

        # 2. Nonzero-reduction LOD round trip
        lod_req = copy.deepcopy(decoded_req)
        lod_req["target_faces"] = fixture["target_faces"]
        lod_req["max_collapses"] = fixture["max_collapses"]
        lod_req["max_deviation_m"] = fixture["max_deviation_m"]
        lod_req["simplify_boundary"] = True
        lod_req["attributes"]["surface"]["max_density_change"] = fixture["attributes"]["surface"]["max_density_change"]
        lod_req["attributes"]["surface"]["max_normal_deg"] = fixture["attributes"]["surface"]["max_normal_deg"]
        lod_req["attributes"]["skin"]["max_deviation_m"] = fixture["attributes"]["skin"]["max_deviation_m"]
        lod_req["attributes"]["morphs"][0]["max_deviation_m"] = fixture["attributes"]["morphs"][0]["max_deviation_m"]

        lod_env, lod_metrics = run_cli_identity_solve(args.cli_binary, lod_req)
        lod_report = lod_env["report"]
        t2 = time.perf_counter()
        lod_layer_info = write_rigged_usd_result_layer(source_usd, lod_report, reduced_usd)
        write_result_ms = (time.perf_counter() - t2) * 1000.0
        lod_reopened_req, lod_audit = read_rigged_usd_snapshot(reduced_usd)

        # Compare source vs no-reduction vs nonzero-reduction
        budget_m = fixture["max_deviation_m"]
        id_err = _eval_pose_and_morph_errors(decoded_req, id_reopened_req, budget_m=1e-4)
        lod_err = _eval_pose_and_morph_errors(decoded_req, lod_reopened_req, budget_m=budget_m)

        # Negative refusal checks
        negatives = _check_negative_refusals(source_usd, lod_report, work_dir)

        # Relocate tree and validate dependencies from unrelated CWD
        shutil.move(str(producer_root), str(consumer_root))
        cons_reduced = consumer_root / reduced_usd.name
        dep_res = _check_fresh_dependencies(cons_reduced, consumer_root, unrelated_cwd)

        before_faces = len(fixture["object"]["faces"])
        after_faces = int(lod_report["after"]["faces"])
        collapse_count = len(lod_report.get("collapses", []))

        summary: Dict[str, Any] = {
            "source_audit": source_audit,
            "identity": {
                "layer": id_layer_info,
                "audit": id_audit,
                "metrics": id_metrics,
                "pose_morph_errors": id_err,
            },
            "nonzero_lod": {
                "before_faces": before_faces,
                "after_faces": after_faces,
                "collapse_count": collapse_count,
                "stop_reason": lod_report["stop_reason"],
                "layer": lod_layer_info,
                "audit": lod_audit,
                "metrics": {
                    "write_source_ms": round(write_source_ms, 3),
                    "decode_ms": round(decode_ms, 3),
                    "write_result_ms": round(write_result_ms, 3),
                    **lod_metrics,
                },
                "solver_quality": lod_report.get("attributes", {}).get("quality"),
                "pose_morph_errors": lod_err,
            },
            "relocated_dependencies": {
                "passed": dep_res["passed"],
                "layers": len(dep_res["layers"]),
                "resolved_assets": len(dep_res["resolved_assets"]),
                "missing_assets": len(dep_res["missing_assets"]),
                "digest_mismatches": len(dep_res["digest_mismatches"]),
            },
            "negatives": negatives,
        }

        passed = (
            after_faces < before_faces
            and collapse_count > 0
            and id_layer_info["writer_mode"] == "rigged_points_only_override"
            and lod_layer_info["writer_mode"] == "rigged_nonzero_lod_reauthor"
            and id_layer_info["source_unchanged"]
            and lod_layer_info["source_unchanged"]
            and source_audit["joint_order"] == id_audit["joint_order"] == lod_audit["joint_order"]
            and source_audit["morph_ids"] == id_audit["morph_ids"] == lod_audit["morph_ids"]
            and source_audit["time_codes"] == id_audit["time_codes"] == lod_audit["time_codes"]
            and id_err["all_within_budget"]
            and lod_err["all_within_budget"]
            and dep_res["passed"]
            and negatives["passed"]
        )

        if args.blender is not None:
            b_res = _check_blender_rig(
                args.blender, cons_reduced, work_dir, after_faces, DEFAULT_GRID_TEXTURE_SHA256, consumer_root
            )
            summary["blender_native"] = b_res
            passed = passed and b_res["passed"]

        if args.maya_py is not None:
            m_res = _check_maya_rig(
                args.maya_py, cons_reduced, work_dir, after_faces, DEFAULT_GRID_TEXTURE_SHA256, consumer_root
            )
            summary["maya_native"] = m_res
            passed = passed and m_res["passed"]

        summary["all_passed"] = passed
        print(json.dumps(summary, indent=2))
        return 0 if passed else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
