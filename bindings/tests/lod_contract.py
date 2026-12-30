"""Exercise an unpacked SDK with a synthetic, deforming panel in a fresh process."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parents[1] / "examples"))
import smoke


def job(fixture):
    request = json.loads(fixture.read_bytes())
    request.update(
        revision="panel-animated-v1",
        character={"parts": {"hinge": {"role": "garment"}}},
        topology_guides={
            "joint_loops": [{"vertices": ["v1", "v5", "v9"], "weight": 1.0}],
            "joint_loop_weight": 0.25, "symmetry_weight": 0.1,
            "global_flow_weight": 0.2, "singularity_weight": 0.5,
        },
        layer_scope="islands", layer_crossing_tolerance_m=1e-7,
        quad_materials=["plate"], topology_min_angle_deg=5.0,
        review={"sampling": {"max_poses": 4, "tolerance_m": 0.001},
                "max_uv_p95_texels": 1.0, "max_mask_error": 0.01,
                "signals": {"plate": {"width": 2, "height": 2,
                                      "rgb": [0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 255, 0]}},
                "texture_weight_m": 0.00002, "max_color_p95": 0.01},
    )
    fields = request["attributes"]
    fields["morphs"] = [{"id": "lift", "component_id": "hinge", "weight": 1.0,
                         "offsets_m": {"v5": [0, 0, 0.001]}, "max_deviation_m": 0.02}]
    # More than twelve supplied times must travel through the adaptive path.
    poses = fields["skin"]["poses"]
    poses[:] = [dict(poses[0], id="frame-{}".format(i), time_s=i / 24)
                for i in range(13)] + [poses[1]]
    return request


class InstalledLod(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="review job ")
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "panel.json"
        self.target = Path(temp.name) / "review.json"
        self.request = job(root / "examples/mesh/decimate-attributes.json")

    def write(self):
        self.source.write_text(json.dumps(self.request, allow_nan=False), encoding="utf-8")

    def run_worker(self):
        return dcc_lod_job.execute(worker, self.source, self.target, timeout=60)

    def test_reviewed_mesh_matches_all_installed_transports(self):
        self.write()
        summary = self.run_worker()
        report = json.loads(self.target.read_bytes())
        self.assertTrue(summary["accepted"])
        self.assertEqual(summary["faces"], 16)
        self.assertGreater(summary["quad_candidates"], 0)
        self.assertEqual(report["revision"], self.request["revision"])
        self.assertEqual(report["stop_reason"], "target_reached")
        self.assertEqual(report["topology_audit"]["symmetric_pairs"], 8)
        self.assertEqual(report["topology_audit"]["singularities"], 4)
        self.assertEqual(report["topology_audit"]["joint_loops"], 1)
        after = report["attributes"]["fields"]
        before = self.request["attributes"]
        self.assertEqual(after["surface"]["sets"], before["surface"]["sets"])
        self.assertEqual(len(after["surface"]["faces"]), 16)
        self.assertEqual(after["skin"]["weights"]["v5"], before["skin"]["weights"]["v5"])
        self.assertEqual(after["morphs"][0]["offsets_m"]["v5"], [0, 0, 0.001])
        frames = report["review"]["frames"]
        self.assertEqual([f["id"] for f in frames], [p["id"] for p in before["skin"]["poses"]])
        self.assertTrue(all(f["orientation_ok"] and not f["layers"]["new_island_pairs"]
                            for f in frames))
        self.assertIn("twist", report["review"]["selected"])
        self.assertLess(len(report["review"]["selected"]), len(frames))
        self.assertEqual(json.loads(self.source.read_bytes()), self.request)

        expected = smoke.cli(cli, ["mesh", "decimate", "-"], self.request)
        self.assertTrue(expected["ok"])
        self.assertEqual(report, expected["report"])
        self.assertEqual(expected, runtime.invoke("mesh", "decimate", self.request))
        native_request = dict(domain="mesh", command="decimate", arguments=self.request)
        for cmd, payload in [([cpp], native_request),
                             (["node", TESTS / "consumer.mjs", root / "node/dcc_compute.mjs",
                               cli, "mesh", "decimate"], self.request)]:
            data = subprocess.check_output(cmd, input=json.dumps(payload).encode(), timeout=60)
            self.assertEqual(json.loads(data), expected)

        tool = next(op["tool"] for op in runtime.capabilities()["operations"]
                    if (op["domain"], op["command"]) == ("mesh", "decimate"))
        calls = [smoke.call("initialize", {"protocolVersion": smoke.PROTOCOL, "capabilities": {},
                                          "clientInfo": {"name": "panel", "version": "1"}}, 1),
                 smoke.call("notifications/initialized", {}),
                 smoke.call("tools/call", {"name": tool, "arguments": self.request}, 2)]
        data = subprocess.check_output([cli, "mcp-serve"], input=b"".join(calls), timeout=60)
        replies = [json.loads(line) for line in data.splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, 2])
        if "sdk_version" in manifest:
            self.assertEqual(replies[0]["result"]["serverInfo"]["version"], manifest["sdk_version"])
        self.assertFalse(replies[1]["result"]["isError"])
        self.assertEqual(replies[1]["result"]["structuredContent"], expected)

    def test_unreachable_budget_is_diagnostic_only(self):
        self.request["target_faces"] = 10
        self.write()
        with self.assertRaisesRegex(RuntimeError, "diagnostic only"):
            self.run_worker()
        report = json.loads(self.target.read_bytes())
        self.assertFalse(report["review"]["accepted"])
        self.assertIn("face_target", report["review"]["failures"])
        self.assertEqual(report, runtime.invoke("mesh", "decimate", self.request)["report"])

    def test_invalid_jobs_do_not_create_output(self):
        valid = self.request
        for case in ("unreviewed", "non_edge", "duplicate_time", "invalid_signal"):
            with self.subTest(case=case):
                self.request = copy.deepcopy(valid)
                if case == "unreviewed":
                    del self.request["review"]
                elif case == "non_edge":
                    self.request["topology_guides"]["joint_loops"][0]["vertices"] = ["v0", "v15"]
                elif case == "duplicate_time":
                    self.request["attributes"]["skin"]["poses"][1]["time_s"] = 0
                else:
                    self.request["review"]["signals"]["plate"]["rgb"].pop()
                self.write()
                with self.assertRaises(RuntimeError):
                    self.run_worker()
                self.assertFalse(self.target.exists())

    def test_existing_report_is_untouched(self):
        self.write()
        previous = b"existing report"
        self.target.write_bytes(previous)
        with self.assertRaises(ValueError):
            self.run_worker()
        result = subprocess.run([worker, self.source, self.target], capture_output=True, timeout=60)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.target.read_bytes(), previous)

    def test_timeout_is_reported_as_a_host_error(self):
        # The standard interpreter stands in for an unresponsive program.
        script = self.source.with_suffix(".py")
        script.write_text("import time\ntime.sleep(30)\n", encoding="ascii")
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            dcc_lod_job.execute(sys.executable, script, self.target, timeout=0.1)
        self.assertFalse(self.target.exists())

    def test_host_face_slots_match_effective_component_ids(self):
        spec = importlib.util.spec_from_file_location("lod_roundtrip", root / "examples/maya/lod_roundtrip.py")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        self.write()
        self.run_worker()
        report = json.loads(self.target.read_bytes())
        obj = report["object"]
        slots = adapter.component_slots(obj)
        self.assertEqual(slots, {"hinge": list(range(len(obj["faces"])))})
        pairs = adapter.component_pairs(report, slots["hinge"], {"plate"})
        self.assertEqual(len(pairs), len(report["quad_candidates"]))
        obj = dict(id="base", faces=[{}, {"component_id": "tip"}, {"component_id": None},
                                     {"component_id": "base"}, {"component_id": "tip"}])
        self.assertEqual(adapter.component_slots(obj), {"base": [0, 2, 3], "tip": [1, 4]})

    def test_large_file_bypasses_only_the_transport_size_limit(self):
        self.write()
        with self.source.open("ab") as stream:
            stream.write(b" " * (16 * 1024 * 1024))
        result = subprocess.run([cli, "mesh", "decimate", self.source], capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(json.loads(result.stderr)["ok"])
        self.assertTrue(self.run_worker()["accepted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("cpp", type=Path)
    args = parser.parse_args()
    root = args.sdk.resolve(strict=True)
    cpp = args.cpp.resolve(strict=True)
    manifest = json.loads((root / "bundle.json").read_bytes())
    cli, worker = (root / manifest[key] for key in ("cli", "lod_worker"))
    sys.path.insert(0, str(root / "python"))
    import dcc_compute
    import dcc_lod_job

    for module in (dcc_compute, dcc_lod_job):
        if Path(module.__file__).resolve().parent != root / "python":
            raise RuntimeError("Client was not loaded from the unpacked SDK")
    runtime = dcc_compute.Compute(root / manifest["library"])
    unittest.main(argv=[sys.argv[0]], verbosity=2)
