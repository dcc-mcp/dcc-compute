"""Comparison tests contain only synthetic values, no recorded traces."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import trajectory_results
from platform_results import compare


def sample():
    return dict(format=1, platform="linux", machine="x86_64", abi_version=1,
                source_revision="a", catalogue="abc", features=["mesh"], results={
                    "mesh.fixture": dict(descriptor="profile", fixture="same", success=dict(ok=True, report=dict(
                        position=[1.25, 0.5], count=2, ids=[1, 3], digest="example")),
                        refusal=dict(ok=False, error_code="invalid_or_unsupported_input"))})


class TestComparison(unittest.TestCase):
    def test_generated_motion_is_identical_for_independent_archive_builds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.json"
            trajectory_results.prepare(path)
            motion = json.loads(path.read_bytes())
        # Freeze the synthetic owner inputs, never the solver's output.
        self.assertEqual(trajectory_results.digest(motion),
                         "3d2115145b4d86c975c398f1262d5b468f188e219a2294f8c7fa58081725ff82")
        changed = copy.deepcopy(motion)
        changed["owner_motion"]["120"][0][0][3] += 1e-15
        self.assertNotEqual(trajectory_results.digest(changed), trajectory_results.digest(motion))

    def test_subset_checks_every_smaller_profile_descriptor(self):
        left, right = sample(), sample()
        right["features"].append("hair")
        right["catalogue"] = "full"
        right["results"]["hair.other"] = {"descriptor": "another"}
        with self.assertRaises(ValueError):
            compare(left, right)
        with self.assertRaises(ValueError):
            compare(right, left, subset=True)
        self.assertEqual(compare(left, right, subset=True)["failures"], 0)
        right["results"]["mesh.fixture"]["descriptor"] = "changed"
        self.assertEqual(compare(left, right, subset=True)["failures"], 1)
        del left["results"]["mesh.fixture"]["descriptor"]
        with self.assertRaises(ValueError):
            compare(left, right, subset=True)

    def test_defaults_are_exact(self):
        left = sample()
        right = copy.deepcopy(left)
        right.update(platform="win32", machine="AMD64")
        self.assertEqual(compare(left, right)["failures"], 0)
        right["results"]["mesh.fixture"]["success"]["report"]["position"][0] += 1e-13
        exact = compare(left, right)
        self.assertEqual(exact["floating_changes"], 1)
        self.assertEqual(exact["failures"], 1)
        near = compare(left, right, absolute=1e-12)
        self.assertEqual(near["failures"], 0)
        self.assertGreater(near["max_absolute_difference"], 0)

    def test_tolerance_does_not_relax_ids_types_or_digests(self):
        left = sample()
        for key, value in (("ids", [3, 1]), ("digest", "different"), ("count", 2.0),
                           ("count", True), ("ids", [1])):
            right = sample()
            right["results"]["mesh.fixture"]["success"]["report"][key] = value
            self.assertGreater(compare(left, right, absolute=1e6)["failures"], 0)
        for field in ("source_revision", "abi_version", "catalogue", "features"):
            with self.assertRaises(ValueError):
                compare(left, dict(left, **{field: None}))
        with self.assertRaises(ValueError):
            compare(left, left, relative=float("nan"))
        with self.assertRaises(ValueError):
            compare(left, dict(left, results={}))


if __name__ == "__main__":
    unittest.main()
