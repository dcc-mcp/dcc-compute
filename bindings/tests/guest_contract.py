"""Invoke local Node and native extensions on real kernel output."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXTENSIONS = ROOT / "examples" / "extensions"
sys.path.insert(0, str(EXTENSIONS))
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import extension
from stage_card import install

NODE = shutil.which("node")
PIN = "856f73bbcb192ff844622fee5d8b2c364322b67de40bf697e4421c2d4c5992a8"
CLI = Path(sys.argv.pop(1)).resolve()
CARD_REVIEW = Path(sys.argv.pop(1)).resolve()


def report(domain, name):
    path = ROOT / "examples" / domain / (name + ".json")
    result = subprocess.check_output([str(CLI), domain, name, str(path)], timeout=30)
    return json.loads(result)["report"]


def run_cli(manifest, pin, command, arguments, *flags):
    argv = [sys.executable, str(Path(extension.__file__).resolve()),
            str(manifest), pin, command] + list(flags)
    data = json.dumps(arguments).encode("utf-8")
    return json.loads(subprocess.check_output(argv, input=data, timeout=30))["report"]


class Guests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        shutil.copytree(str(EXTENSIONS / "weight-review"), str(self.home / "node guest"))
        self.js = self.home / "node guest" / "manifest.json"
        self.card = self.home / "native guest" / "manifest.json"
        self.pin = install(CARD_REVIEW, self.card.parent)

    def test_node_decisions(self):
        self.assertIsNotNone(NODE)
        desc = extension.discover(self.js, PIN)
        self.assertEqual(desc["operation"], "review_fit")
        r = report("rig", "fit-skin")
        rows = [v for v in r["rows"] if v["proposal"] is not None]
        args = dict(revision=r["revision"], ids=[v["vertex_id"] for v in rows],
                    before_m=[v["original"]["rms_m"] for v in rows],
                    after_m=[v["fitted"]["rms_m"] for v in rows],
                    peak_m=[v["fitted"]["max_m"] for v in rows], limit_m=0.001)
        result = extension.invoke(self.js, PIN, "review_fit", args, node=NODE)
        self.assertEqual(result, dict(revision=r["revision"], improved=["fold"],
                                      unchanged=["tip"], review=[]))
        self.assertEqual(run_cli(self.js, PIN, "review_fit", args, "--node", NODE), result)
        with self.assertRaises(ValueError):
            extension.invoke(self.js, PIN, "review_fit", args)
        with self.assertRaises(ValueError):
            extension.invoke(self.js, PIN, "review_fit", args, node="node")
        with self.assertRaises(ValueError):
            extension.invoke(self.js, PIN, "review_fit", args, allow_native=True)
        for bad in (dict(limit_m=-1), dict(limit_m=2**53), dict(ids=["a","a"]),
                    dict(peak_m=[]), dict(before_m=[0.1, float("nan")])):
            with self.assertRaises(ValueError):
                extension.invoke(self.js, PIN, "review_fit", dict(args, **bad), node=NODE)
        sensitive = extension.invoke(self.js, PIN, "review_fit", dict(args, limit_m=0), node=NODE)
        self.assertEqual(sensitive["review"], ["fold"])

    def test_native_report_and_explicit_enablement(self):
        desc = extension.discover(self.card, self.pin)
        self.assertEqual(desc["operation"], "review_twist")
        r = report("hair", "ribbon")
        args = dict(revision=r["revision"], times_s=[s["time_s"] for s in r["samples"]],
                    errors_deg=[s["max_twist_error_deg"] for s in r["samples"]], limit_deg=0.)
        result = extension.invoke(self.card, self.pin, "review_twist", args, allow_native=True)
        self.assertEqual(result, run_cli(self.card, self.pin, "review_twist", args, "--native"))
        self.assertEqual(result["revision"], args["revision"])
        self.assertAlmostEqual(result["peak_deg"], max(args["errors_deg"]))
        self.assertEqual(result["flagged"], sum(k > 0 for k in args["errors_deg"]))
        self.assertAlmostEqual(result["peak_time_s"],
                               args["times_s"][args["errors_deg"].index(max(args["errors_deg"]))])
        with self.assertRaises(ValueError):
            extension.invoke(self.card, self.pin, "review_twist", args)
        with self.assertRaises(ValueError):
            extension.invoke(self.card, self.pin, "review_twist", args, node=NODE)
        with self.assertRaises(ValueError):
            extension.invoke(self.card, self.pin, "review_twist",
                             dict(args, times_s=args["times_s"][::-1]), allow_native=True)
        with self.assertRaises(FileExistsError):
            install(CARD_REVIEW, self.card.parent)

    def test_discovery_and_integrity_do_not_run_guests(self):
        for path, pin in ((self.js, PIN), (self.card, self.pin)):
            desc = extension.discover(path, pin)
            guest = path.with_name(desc["entry"])
            guest.write_bytes(guest.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                extension.discover(path, pin)
            for patch in (dict(entry="../main.mjs"), dict(entry="main.py"), dict(version=1),
                          dict(protocol=["dcc-compute/stdio-2"]), dict(read_only=False)):
                path.write_text(json.dumps(dict(desc, **patch)), encoding="utf-8")
                digest = extension.package_pin(path.read_bytes(), guest.read_bytes())
                with self.assertRaises(ValueError):
                    extension.discover(path, digest)


if __name__ == "__main__":
    unittest.main()
