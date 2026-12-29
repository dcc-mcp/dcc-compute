"""Use an installed, explicitly trusted copy in every test."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings/python"))
import extension

PIN = "5e733c1bde193443c12cf14fa5ad59eb22f8a31fc36789051487648fca05d201"
COMMAND = "route_for_review"
EXE = Path(sys.argv.pop(1)).resolve()
ARGS = dict(revision="r1", query_ids=["a"], statuses=["matched"])


class ExtensionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name) / "my extension"
        shutil.copytree(str(ROOT / "examples/extensions/surface-review"), str(folder))
        self.manifest = folder / "manifest.json"
        self.entry = folder / "main.py"

    def replace(self, content):
        self.entry.write_bytes(content)
        raw = self.manifest.read_bytes()
        return hashlib.sha256(len(raw).to_bytes(8, "big") + raw + content).hexdigest()

    def test_review(self):
        desc = extension.discover(self.manifest, PIN)
        self.assertEqual(desc["operation"], COMMAND)
        file = ROOT / "examples/mesh/correspondence.json"
        raw = subprocess.check_output([str(EXE), "mesh", "correspondence", str(file)], timeout=30)
        report = json.loads(raw)["report"]
        args = dict(revision=report["revision"],
                    query_ids=[r["id"] for r in report["results"]],
                    statuses=[r["status"] for r in report["results"]])
        result = extension.invoke(self.manifest, PIN, COMMAND, args)
        self.assertEqual(result, dict(revision=report["revision"], accepted=["body-center"],
                                      review=["seam"], unmapped=["outside"]))

    def test_refused_inputs(self):
        for args in ({}, dict(ARGS, statuses=["bogus"]), dict(ARGS, query_ids=[1]),
                     dict(ARGS, statuses=[]), dict(ARGS, extra=0)):
            with self.assertRaises(ValueError):
                extension.invoke(self.manifest, PIN, COMMAND, args)
        with self.assertRaises(ValueError):
            extension.invoke(self.manifest, PIN, "missing", ARGS)
        with self.assertRaises(ValueError):
            extension.discover(self.manifest, "not-approved")
        self.replace(b"raise SystemExit(1)")
        with self.assertRaises(ValueError):
            extension.invoke(self.manifest, PIN, COMMAND, ARGS)
        self.entry.unlink()
        with self.assertRaises(OSError):
            extension.discover(self.manifest, PIN)

    def test_unavailable_version_port_and_entry(self):
        original = json.loads(self.manifest.read_bytes())
        for change in (dict(version=True), dict(version=2), dict(entry="../main.py"),
                       dict(read_only=False), dict(input={"script": "code"})):
            self.manifest.write_text(json.dumps(dict(original, **change)), encoding="utf-8")
            with self.assertRaises(ValueError):
                extension.discover(self.manifest, self.replace(b"print(0)"))

    @unittest.skipUnless(sys.platform == "win32", "Windows interpreter redirector")
    def test_virtual_environment_owns_the_running_interpreter(self):
        import venv
        env = self.manifest.parent.parent / "isolated host"
        venv.EnvBuilder(with_pip=False).create(str(env))
        python = str(env / "Scripts" / "python.exe")
        probe = self.manifest.with_name("probe.py")
        probe.write_text("import os\nprint(os.getpid())\n", encoding="utf-8")
        script = """
import subprocess, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import extension
cmd = extension.launch_command(Path("main.py"), None, False)
cmd[-1] = sys.argv[2]
with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
    stdout, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and p.pid == int(stdout), (p.pid, stdout)
"""
        subprocess.run([python, "-I", "-c", script, str(ROOT / "bindings/python"), str(probe)],
                       timeout=60, check=True)
        subprocess.run([python, str(Path(__file__).resolve()), str(EXE),
                        "ExtensionTest.test_failed_outputs"], timeout=60, check=True)

    def test_failed_outputs(self):
        for bad in [b"print(123)", b"print('not JSON')", b"print('x'*1100000)",
                    b"print('{\\\"x\\\":1,\\\"x\\\":2}')", b"raise SystemExit(3)"]:
            with self.assertRaises(ValueError):
                extension.invoke(self.manifest, self.replace(bad), COMMAND, ARGS)
        pin = self.replace(b"import time;time.sleep(2)")
        with self.assertRaisesRegex(ValueError, "timed out"):
            extension.invoke(self.manifest, pin, COMMAND, ARGS, timeout=0.1)


if __name__ == "__main__":
    unittest.main()
