"""Comparison tests contain only synthetic values, no recorded traces."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import trajectory_results
import verify_delivery
from platform_results import compare, compare_archive, digest, receipt


def sample():
    return dict(format=1, platform="linux", machine="x86_64", abi_version=1,
                source_revision="a", catalogue="abc", features=["mesh"], results={
                    "mesh.fixture": dict(descriptor="profile", fixture="same", success=dict(ok=True, report=dict(
                        position=[1.25, 0.5], count=2, ids=[1, 3], digest="example")),
                        refusal=dict(ok=False, error_code="invalid_or_unsupported_input"))})


class TestComparison(unittest.TestCase):
    def test_delivery_compares_outcomes_independently_of_native_archive_bytes(self):
        left = {"full": receipt(sample()), "mesh": receipt(sample())}
        right = copy.deepcopy(left)
        right["mesh"].update(archive="other.tar.gz", bytes=20)
        verify_delivery.compare_profiles(left, right)
        for field in ("catalogue", "results", "checks"):
            changed = copy.deepcopy(right)
            changed["mesh"][field] = {} if field == "checks" else "different"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mesh"):
                verify_delivery.compare_profiles(left, changed)

    def test_delivery_binds_control_checks_to_packaged_examples(self):
        op = dict(domain="mesh", command="fixture", example="panel.json")
        catalogue = dict(operations=[op])
        inputs = {"capabilities.json": catalogue, "examples/panel.json": {"size": 1}}
        record = sample()
        record["catalogue"] = digest(catalogue)
        record["results"]["mesh.fixture"].update(descriptor=digest(op), fixture=digest(inputs["examples/panel.json"]))
        item = receipt(record)

        def read(path):
            return json.dumps(inputs[path]).encode()

        verify_delivery.check_catalogue(item, read)
        inputs["examples/panel.json"]["size"] += 1
        with self.assertRaisesRegex(ValueError, "mesh.fixture"):
            verify_delivery.check_catalogue(item, read)
        with self.assertRaisesRegex(ValueError, "catalogue"):
            verify_delivery.check_catalogue(dict(item, checks={}), read)

    def test_delivery_rejects_changed_missing_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            archive = directory / "sdk.zip"
            archive.write_bytes(b"test")
            sha = verify_delivery.file_record(archive)["sha256"]
            (directory / "SHA256SUMS").write_bytes((sha + "  sdk.zip\n").encode())
            verify_delivery.check_files(directory, {"sdk.zip"})
            archive.write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError, "checksums"):
                verify_delivery.check_files(directory, {"sdk.zip"})
            archive.unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                verify_delivery.check_files(directory, {"sdk.zip"})
            archive.write_bytes(b"test")
            (directory / "extra").touch()
            with self.assertRaisesRegex(ValueError, "unexpected"):
                verify_delivery.check_files(directory, {"sdk.zip"})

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

    def test_receipts_localize_changes_without_exporting_payloads(self):
        first = sample()
        other = copy.deepcopy(first)
        other["results"]["mesh.fixture"]["success"]["report"]["position"][1] += 1e-13
        report = receipt(first)
        self.assertEqual(report["results"], digest(first["results"]))
        self.assertNotIn("example", json.dumps(report))
        self.assertNotIn("position", report)
        remote = dict(format=1, source_revision="a", profiles={"full": report})
        self.assertEqual(compare_archive(first, remote, "full")["failures"], 0)
        mismatch = compare_archive(other, remote, "full")
        self.assertFalse(mismatch["aggregate_match"])
        self.assertEqual(mismatch["changed"], {"mesh.fixture": ["report.position"]})
        other = sample()
        other["results"]["mesh.fixture"]["refusal"]["error_code"] = "changed"
        self.assertEqual(compare_archive(other, remote, "full")["changed"],
                         {"mesh.fixture": ["refusal"]})

    def test_archive_comparison_rejects_a_stale_or_inconsistent_receipt(self):
        local = sample()
        output = receipt(local)
        remote = dict(format=1, source_revision="a", profiles={"mesh": output})
        with self.assertRaises(ValueError):
            compare_archive(local, dict(remote, source_revision="old"), "mesh")
        with self.assertRaises(ValueError):
            compare_archive(local, remote, "full")
        with self.assertRaises(ValueError):
            compare_archive(dict(local, catalogue="changed"), remote, "mesh")
        output["results"] = "wrong"
        self.assertGreater(compare_archive(local, remote, "mesh")["failures"], 0)
        del output["checks"]["mesh.fixture"]
        with self.assertRaises(ValueError):
            compare_archive(local, remote, "mesh")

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
