"""Run the standalone C++ guest on two real follow reports from a synthetic patch."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXTENSIONS = ROOT / "examples" / "extensions"
sys.path.insert(0, str(EXTENSIONS))
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import extension
from stage_native import install

CLI = Path(sys.argv.pop(1)).resolve(strict=True)
GUEST = Path(sys.argv.pop(1)).resolve(strict=True)
TEMPLATE = EXTENSIONS / "anchor-review" / "manifest.json"


def follow(frame):
    out = subprocess.run([str(CLI), "mesh", "follow", "-"], timeout=30, check=True,
                         input=json.dumps(frame).encode(), stdout=subprocess.PIPE)
    return json.loads(out.stdout)["report"]


def inputs():
    before = json.loads((ROOT / "examples/mesh/follow.json").read_bytes())
    obj = before["object"]
    obj["vertices"].append(dict(id="D", position=[100, 100, 20]))
    obj["faces"].append(dict(id="neighbor", vertices=[2, 3, 0]))
    anchors = before["binding"]["anchors"]
    anchors[1].update(face_id="neighbor", vertex_ids=["D", "C", "B"])
    anchors.append(dict(anchors[1], id="pin-\u4e09", face_id="absent"))
    after = copy.deepcopy(before)
    before["object"]["faces"][1]["vertices"].reverse()
    after["object"]["faces"][0]["vertices"].reverse()
    after.update(revision="sleeve-frame-13", time_s=0.55)
    after["binding"]["anchors"].reverse()
    data = {}
    for prefix, report in [("before_", follow(before)), ("", follow(after))]:
        for name in ("object_id", "bind_revision", "topology_revision", "revision"):
            data[prefix + name] = report[name]
        data[prefix + "ids"] = [row["id"] for row in report["rows"]]
        data[prefix + "states"] = [row["status"] for row in report["rows"]]
    return data


class NativeGuest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.target = Path(work.name) / "native \u9644\u4ef6"
        # This disposable test controls both the source and the executable.
        self.pin = install(GUEST, self.target, TEMPLATE)
        self.manifest = self.target / "manifest.json"

    def invoke(self, **changes):
        return extension.invoke(self.manifest, self.pin, "compare_anchors",
                                dict(self.data, **changes), allow_native=True)

    def test_matches_ids_across_reordered_rows(self):
        expected = dict(revision="sleeve-frame-13", before_revision="sleeve-frame-12",
                        lost=["sticker"], restored=["root"], still_blocked=["pin-\u4e09"])
        self.assertEqual(self.invoke(), expected)
        self.assertEqual(self.invoke(states=["attached"] * 3)["restored"], ["pin-\u4e09", "root"])

    def test_rejects_different_bindings_missing_ids_and_unknown_states(self):
        for changes in [dict(object_id="new"), dict(before_bind_revision="old"),
                        dict(topology_revision="new"), dict(ids=["a", "b", "c"]),
                        dict(ids=["root"] * 3), dict(before_ids=["root"] * 3),
                        dict(before_states=[]), dict(states=["unknown"] * 3)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.invoke(**changes)

    def test_no_implicit_trust_or_replacement(self):
        with self.assertRaises(ValueError):
            extension.invoke(self.manifest, self.pin, "compare_anchors", self.data)
        with self.assertRaises(ValueError):
            extension.invoke(self.manifest, "0" * 64, "compare_anchors", self.data, allow_native=True)
        with self.assertRaises(FileExistsError):
            install(GUEST, self.target, TEMPLATE)
        for name in ("surface-review", "weight-review"):
            rejected = self.target.parent / "rejected"
            with self.assertRaises(ValueError):
                install(GUEST, rejected, EXTENSIONS / name / "manifest.json")
            self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
