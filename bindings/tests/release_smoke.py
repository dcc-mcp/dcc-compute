"""Run the installed SDK checks against assets downloaded from a public release."""
import argparse
from pathlib import Path
import sys
import tarfile
import tempfile

import archive_profiles
import release_sdk
import source_contract
from bundle_contract import bundle
from verify_delivery import FULL_FEATURES


def verify(directory, tag, revision, checksum):
    if not __debug__:
        raise RuntimeError("Release checks require Python assertions")
    release_sdk.check_assets(directory, tag, checksum)
    names = release_sdk.asset_names(tag)
    version = release_sdk.version(tag)
    kit = source_contract.verify(directory / names["source-offline.zip"], compile_tests=True)
    if kit["source_revision"] != revision or kit.get("sdk_version") != version:
        raise ValueError("Wrong offline kit version or source revision")
    system = {"linux": "linux", "win32": "windows"}[sys.platform]
    for kind, features in (("full", sorted(FULL_FEATURES)), ("mesh", ["mesh"])):
        archive = directory / names[f"{system}-x86_64-{kind}.tar.gz"]
        with tempfile.TemporaryDirectory(prefix="release client ") as tmp:
            work = Path(tmp)
            install = work / "installed SDK"
            with tarfile.open(archive, "r:gz") as package:
                if any(not item.isfile() for item in package):
                    raise ValueError("Unexpected native archive member")
                package.extractall(install, filter="data")
            root, = install.iterdir()
            manifest = bundle.verify(root)
            if (manifest["source_revision"] != revision or manifest.get("sdk_version") != version
                    or manifest["features"] != features or not manifest.get("lod_worker")):
                raise ValueError("Incorrect installed SDK identity or contents")
            archive_profiles.exercise_clients(root, manifest, work, ["cmake"])
            bundle.verify(root)
            print("Verified published SDK", archive.name, manifest["operations"], "operations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checksum", required=True, help="Trusted SHA-256 of SHA256SUMS")
    args = parser.parse_args()
    verify(args.directory, args.tag, args.revision, args.checksum)
