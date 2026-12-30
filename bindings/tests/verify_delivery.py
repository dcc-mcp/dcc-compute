"""Verify downloaded SDK artifacts without executing their binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bundle import file_record, relative_name


def check_files(directory, expected):
    """Check the exact file set, including files that might be absent from the checksum list."""
    if {p.name for p in directory.iterdir()} != expected | {"SHA256SUMS"}:
        raise ValueError("Incomplete or unexpected SDK delivery")
    files = {}
    for name in sorted(expected):
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError("Missing or empty SDK file: " + name)
        files[name] = file_record(path)
    checks = (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if checks != [entry["sha256"] + "  " + name for name, entry in files.items()]:
        raise ValueError("SDK checksums do not match")
    return files


def check_inventory(manifest, names, read):
    files = manifest["files"]
    if len(names) != len(files) or set(names) != files.keys():
        raise ValueError("Incorrect archive inventory")
    for path, entry in files.items():
        relative_name(path)
        data = read(path)
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Changed SDK member: " + path)


def check_source(directory, revision):
    name = "dcc-compute-source.zip"
    check_files(directory, {name})
    with ZipFile(directory / name) as kit:
        prefix = "dcc-compute/"
        manifest = json.loads(kit.read(prefix + "source-kit.json"))
        if (manifest["format"] != 1 or manifest["source_revision"] != revision
                or not manifest["dependencies"] or "Cargo.lock" not in manifest["files"]):
            raise ValueError("Unexpected source kit")
        names = kit.namelist()
        names.remove(prefix + "source-kit.json")
        if any(not name.startswith(prefix) for name in names):
            raise ValueError("Unexpected source root")
        check_inventory(manifest, [name[len(prefix):] for name in names], lambda n: kit.read(prefix + n))


def check_native(directory, revision, platform, machine):
    prefix = f"dcc-compute-{platform}-{machine}"
    profiles = {"full": prefix, "mesh": prefix + "-mesh"}
    expected = {name + ".tar.gz" for name in profiles.values()}
    files = check_files(directory, expected | {"verification.json", "owner-motion.json", "trajectories.json"})
    receipt = json.loads((directory / "verification.json").read_bytes())
    if (receipt["format"] != 1 or receipt["source_revision"] != revision
            or receipt["platform"] != platform or receipt["machine"] != machine
            or receipt["profiles"].keys() != profiles.keys()
            or receipt["controls"] != files["owner-motion.json"]
            or receipt["trajectories"] != files["trajectories.json"]):
        raise ValueError("Wrong platform, revision, profiles or controls")
    for kind, name in profiles.items():
        item = receipt["profiles"][kind]
        archive = name + ".tar.gz"
        if item["archive"] != archive or any(item[k] != v for k, v in files[archive].items()):
            raise ValueError("Wrong SDK archive digest or size")
        with tarfile.open(directory / archive, "r:gz") as package:
            def read(path):
                with package.extractfile(name + "/" + path) as stream:
                    return stream.read()

            members = package.getmembers()
            if any(not member.isfile() or not member.name.startswith(name + "/") for member in members):
                raise ValueError("Unexpected SDK archive entry")
            names = [member.name[len(name) + 1:] for member in members]
            names.remove("bundle.json")
            manifest = json.loads(read("bundle.json"))
            check_inventory(manifest, names, read)
            if (manifest["format"] != 1 or manifest["source_revision"] != revision
                    or manifest["platform"] != platform or manifest["machine"] != machine
                    or manifest["abi_version"] != 1 or manifest["operations"] != item["operations"]
                    or manifest["features"] != (["mesh"] if kind == "mesh" else sorted(FULL_FEATURES))
                    or set(manifest["clients"]) != {"cli", "cpp", "node", "python"}
                    or not {manifest["cli"], manifest["library"], manifest["lod_worker"],
                            "python/dcc_lod_job.py", "examples/mesh/decimate-attributes.json",
                            "include/dcc_compute.h", "include/dcc_compute.hpp", "node/dcc_compute.mjs",
                            "python/dcc_compute.py", "capabilities.json", "LICENSE"} <= set(names)):
                raise ValueError("Incomplete SDK or incompatible build metadata")
            print(name, revision, item["operations"], "operations verified")


FULL_FEATURES = "mesh particles texture scene motion render media cloth soft-body rigid volume".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    for runner, platform, machine in (("Linux", "linux", "x86_64"), ("Windows", "win32", "AMD64")):
        check_native(args.directory / f"dcc-compute-sdk-{runner}-X64-{args.revision}",
                     args.revision, platform, machine)
    check_source(args.directory / f"dcc-compute-sdk-source-{args.revision}", args.revision)
    print("Both native profiles on both platforms and the offline source kit verified")


if __name__ == "__main__":
    main()
