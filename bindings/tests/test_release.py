"""Exercise release packaging and publication without a network or credentials."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import release_sdk as sdk
import bundle


TAG = "v2.10.3"
REVISION = "a" * 40


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.folder = self.root / "release"
        self.archives = {}
        for name in sdk.asset_names(TAG):
            path = self.root / name
            path.write_bytes(("synthetic " + name).encode())
            self.archives[name] = path
        with patch.object(sdk.verify_delivery, "verify", return_value=self.archives) as verify:
            self.files = sdk.stage(self.root, self.folder, TAG, REVISION)
            verify.assert_called_once_with(self.root, REVISION, "2.10.3")

    def test_version_and_allowlist(self):
        with patch.dict(os.environ, DCC_COMPUTE_SDK_VERSION="2.10.3"):
            self.assertEqual(bundle.sdk_version(), sdk.version(TAG))
        for tag in ("v1.0", "v01.0.1", "v1.0.0-rc.1", "v1.0.0+meta", "1.0.0", "v1.2.3\n", "../v1.0.0"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                sdk.asset_names(tag)
        self.assertEqual(len(self.files), 6)
        self.assertIn("dcc-compute-sdk-v2.10.3-windows-x86_64-mesh.tar.gz", self.files)
        self.assertIn("dcc-compute-sdk-v2.10.3-source-offline.zip", self.files)
        for key, name in sdk.asset_names(TAG).items():
            self.assertEqual(self.archives[key].read_bytes(), (self.folder / name).read_bytes())
        self.archives.pop("source-offline.zip")
        with patch.object(sdk.verify_delivery, "verify", return_value=self.archives):
            with self.assertRaisesRegex(ValueError, "archives"):
                sdk.stage(self.root, self.root / "other", TAG, REVISION)

    def test_replaced_checksum_list_and_corrupt_download_fail(self):
        with self.assertRaisesRegex(ValueError, "checksum list"):
            sdk.check_assets(self.folder, TAG, "0" * 64)
        (self.folder / sdk.asset_names(TAG)["source-offline.zip"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksums"):
            sdk.check_assets(self.folder, TAG, self.files["SHA256SUMS"]["sha256"])

    def test_resolve_lightweight_and_annotated_tags(self):
        commit = dict(type="commit", sha=REVISION)
        annotated = dict(type="tag", sha="b" * 40)
        for objects in ([commit], [annotated, commit]):
            with patch.object(sdk, "api", side_effect=[{"object": obj} for obj in objects]):
                sdk.check_tag(TAG, REVISION)
        with patch.object(sdk, "api", return_value={"object": commit}):
            with self.assertRaisesRegex(ValueError, "Remote tag"):
                sdk.check_tag(TAG, "c" * 40)

    def test_publish_only_after_verification_and_retry_without_overwrite(self):
        api = FakeGitHub()
        with patch.object(sdk, "gh", api):
            api.interrupt = True
            with self.assertRaises(InterruptedError):
                sdk.publish(self.folder, TAG, REVISION, self.files)
            self.assertTrue(api.release["draft"])
            self.assertEqual(len(api.uploads), 1)
            sdk.publish(self.folder, TAG, REVISION, self.files)
            self.assertFalse(api.release["draft"])
            self.assertEqual(set(api.uploads), set(self.files))
            sdk.publish(self.folder, TAG, REVISION, self.files)
            self.assertEqual(api.writes, ["create", "upload", "upload", "edit"])
            api.release["assets"].pop()
            with self.assertRaisesRegex(ValueError, "published release"):
                sdk.publish(self.folder, TAG, REVISION, self.files)
            self.assertEqual(len(api.writes), 4)

    def test_changed_tag_or_corrupt_asset_keeps_release_private(self):
        for condition in ("moved", "corrupt"):
            api = FakeGitHub()
            api.fault = condition
            with self.subTest(fault=condition), patch.object(sdk, "gh", api):
                with self.assertRaises(ValueError):
                    sdk.publish(self.folder, TAG, REVISION, self.files)
                self.assertTrue(api.release["draft"])
                self.assertNotIn("edit", api.writes)


class FakeGitHub:
    """Model a partial upload and enforce the same no-overwrite rule as the CLI."""
    def __init__(self):
        self.release = None
        self.writes = []
        self.uploads = {}
        self.interrupt = False
        self.fault = None

    def __call__(self, command, *args):
        if command == "api":
            if "--paginate" in args:
                value = [[self.release]] if self.release else [[]]
            elif "/git/ref/tags/" in args[0]:
                moved = self.uploads and self.fault == "moved"
                value = {"object": {"type": "commit", "sha": "b" * 40 if moved else REVISION}}
            elif "/releases/assets/" in args[0]:
                name = args[0].rsplit("/", 1)[1]
                return b"corrupt" if self.fault == "corrupt" else self.uploads[name]
            else:
                value = self.release
            return json.dumps(value).encode()
        action, tag, *options = args
        if command != "release" or tag != TAG:
            raise AssertionError("Unexpected release command")
        self.writes.append(action)
        if action == "create" and "--draft" in options and "--verify-tag" in options:
            self.release = dict(id=1, tag_name=tag, draft=True, prerelease=False, assets=[],
                                name=options[options.index("--title") + 1],
                                body=options[options.index("--notes") + 1], html_url="synthetic")
        elif action == "upload" and self.release["draft"]:
            for path in map(Path, options):
                if path.name in self.uploads:
                    raise AssertionError("Duplicate upload")
                self.uploads[path.name] = path.read_bytes()
                self.release["assets"].append(dict(id=path.name, state="uploaded", name=path.name,
                                                   size=path.stat().st_size))
                if self.interrupt:
                    self.interrupt = False
                    raise InterruptedError()
        elif action == "edit" and "--draft=false" in options:
            self.release["draft"] = False
        else:
            raise AssertionError("Unexpected mutation")


if __name__ == "__main__":
    unittest.main()
