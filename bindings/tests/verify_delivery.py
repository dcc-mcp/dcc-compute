"""Verify downloaded SDK artifacts without executing their binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

import trajectory_results
from platform_results import digest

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
    sums = directory / "SHA256SUMS"
    if sums.is_symlink() or not sums.is_file():
        raise ValueError("Expected a regular checksum file")
    checks = sums.read_text(encoding="ascii").splitlines()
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


def check_source(directory, revision, version=None):
    name = "dcc-compute-source.zip"
    check_files(directory, {name})
    with ZipFile(directory / name) as kit:
        prefix = "dcc-compute/"
        manifest = json.loads(kit.read(prefix + "source-kit.json"))
        if (manifest["format"] != 1 or manifest["source_revision"] != revision
                or (version is not None and manifest.get("sdk_version") != version)
                or not manifest["dependencies"] or "Cargo.lock" not in manifest["files"]):
            raise ValueError("Unexpected source kit")
        names = kit.namelist()
        names.remove(prefix + "source-kit.json")
        if any(not name.startswith(prefix) for name in names):
            raise ValueError("Unexpected source root")
        check_inventory(manifest, [name[len(prefix):] for name in names], lambda n: kit.read(prefix + n))


def check_catalogue(item, read):
    catalogue = json.loads(read("capabilities.json"))
    operations = catalogue["operations"]
    checks = item["checks"]
    keys = {op["domain"] + "." + op["command"] for op in operations}
    if (not keys or len(keys) != len(operations) or len(keys) != item["operations"]
            or keys != checks.keys() or digest(catalogue) != item["catalogue"]):
        raise ValueError("Verification checks do not match the packaged catalogue")
    for op in operations:
        key = op["domain"] + "." + op["command"]
        fixture = json.loads(read("examples/" + relative_name(op["example"]).as_posix()))
        if checks[key]["descriptor"] != digest(op) or checks[key]["fixture"] != digest(fixture):
            raise ValueError("Packaged operation or example changed: " + key)


def compare_profiles(left, right):
    """Only compare the stable results of the shared synthetic controls."""
    for kind in ("full", "mesh"):
        for field in ("catalogue", "checks", "results"):
            if left[kind][field] != right[kind][field]:
                raise ValueError(f"Cross-platform mismatch in {kind} profile {field}")


def check_native(directory, revision, platform, machine, version=None):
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
                    or (version is not None and manifest.get("sdk_version") != version)
                    or manifest["platform"] != platform or manifest["machine"] != machine
                    or manifest["abi_version"] != 1 or manifest["operations"] != item["operations"]
                    or manifest["features"] != (["mesh"] if kind == "mesh" else sorted(FULL_FEATURES))
                    or set(manifest["clients"]) != {"cli", "cpp", "node", "python"}
                    or not {manifest["cli"], manifest["library"], manifest["lod_worker"],
                            "python/dcc_lod_job.py", "examples/mesh/decimate-attributes.json",
                            "examples/maya/lod_command.py", "examples/maya/lod_roundtrip.py",
                            "examples/blender/lod_operator.py",
                            "include/dcc_compute.h", "include/dcc_compute.hpp", "node/dcc_compute.mjs",
                            "python/dcc_compute.py", "capabilities.json", "LICENSE"} <= set(names)):
                raise ValueError("Incomplete SDK or incompatible build metadata")
            for tool in (manifest["cli"], manifest["lod_worker"]):
                if not package.getmember(name + "/" + tool).mode & 0o111:
                    raise ValueError("Missing executable mode for " + tool)
            check_catalogue(item, read)
            print(name, revision, item["operations"], "operations verified")
    trace = json.loads((directory / "trajectories.json").read_bytes())
    controls = json.loads((directory / "owner-motion.json").read_bytes())
    if trace["controls"] != digest(controls) or trace["catalogue"] != receipt["profiles"]["full"]["catalogue"]:
        raise ValueError("Simulation trace does not match the packaged controls or catalogue")
    return receipt["profiles"]


FULL_FEATURES = "mesh particles texture scene motion render media cloth soft-body rigid volume".split()


def verify(root, revision, version=None):
    """Return only the five archives covered by the delivery checks."""
    profiles, trajectories = [], []
    archives = {}
    for runner, platform, machine in (("Linux", "linux", "x86_64"), ("Windows", "win32", "AMD64")):
        directory = root / f"dcc-compute-sdk-{runner}-X64-{revision}"
        checked = check_native(directory, revision, platform, machine, version)
        profiles.append(checked)
        for kind, entry in checked.items():
            archives[f"{runner.lower()}-x86_64-{kind}.tar.gz"] = directory / entry["archive"]
        trajectories.append(directory / "trajectories.json")
    compare_profiles(*profiles)
    trajectory_results.compare(*trajectories)
    source = root / f"dcc-compute-sdk-source-{revision}"
    check_source(source, revision, version)
    archives["source-offline.zip"] = source / "dcc-compute-source.zip"
    print("Both native profiles on both platforms and the offline source kit verified")
    return archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    verify(args.directory, args.revision)


if __name__ == "__main__":
    main()
