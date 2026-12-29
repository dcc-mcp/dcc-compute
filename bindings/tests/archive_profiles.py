"""Package trusted native builds and test their relocated contents with Python 3.12."""
import argparse
import json
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import bundle_contract
import platform_results
import trajectory_results
from bundle_contract import bundle

TESTS = Path(__file__).resolve().parent


def pack(directory, manifest, target):
    """Use only the manifest allowlist. Keep CLI permissions across artifact storage."""
    with tarfile.open(target, "x:gz") as tar:
        for name in sorted(set(manifest["files"]) | {"bundle.json"}):
            path = directory / bundle.relative_name(name)
            info = tar.gettarinfo(str(path), arcname=directory.name + "/" + name)
            if not info.isfile():
                raise ValueError("Expected a regular SDK file")
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as source:
                tar.addfile(info, source)


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                   check=True, timeout=600)


def exercise(build, name, features, revision, work, output, cmake):
    stage = work / "stage" / name
    original = bundle.assemble(build, stage, bundle.CLIENTS, features, revision)
    archive = output / (name + ".tar.gz")
    pack(stage, original, archive)
    moved = work / "relocated SDK" / name
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(moved.parent, filter="data")
    if bundle.verify(moved) != original:
        raise ValueError("Relocated SDK differs from original")
    manifest = json.loads((moved / "capabilities.json").read_bytes())
    cli, library = moved / original["cli"], moved / original["library"]
    consumers = bundle_contract.native(cmake, moved, work, manifest)
    run(TESTS / "parity.py", library, cli, consumers["example_cpp"])
    run(bundle.ROOT / "examples" / "smoke.py", cli, "--features", *features)
    record = platform_results.record(moved)
    summary = dict(archive=archive.name, operations=len(record["results"]),
                   catalogue=record["catalogue"], results=platform_results.digest(record["results"]),
                   **bundle.file_record(archive))
    return summary, record, library


def assemble(full, mesh, output, revision, features, cmake):
    if not __debug__:
        raise RuntimeError("Archive checks require Python assertions")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if full.resolve(strict=True) == mesh.resolve(strict=True):
        raise ValueError("Use separate full and mesh builds")
    output.parent.mkdir(parents=True, exist_ok=True)
    machine = platform.machine()
    prefix = "dcc-compute-{}-{}".format(sys.platform, machine)
    bundle.relative_name(prefix)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp).resolve()
        ready = work / "verified"
        ready.mkdir()
        profiles = {}
        profiles["full"], complete, library = exercise(
            full, prefix, features, revision, work / "full", ready, cmake)
        profiles["mesh"], subset, _ = exercise(
            mesh, prefix + "-mesh", ["mesh"], revision, work / "mesh", ready, cmake)
        if platform_results.compare(subset, complete, subset=True)["failures"]:
            raise ValueError("Common operations disagree across profiles")
        controls = ready / "owner-motion.json"
        trace = ready / "trajectories.json"
        trajectory_results.prepare(controls)
        run(TESTS / "trajectory_results.py", "record", library, controls, trace)
        receipt = dict(format=1, source_revision=revision, platform=sys.platform,
                       machine=machine, profiles=profiles, controls=bundle.file_record(controls),
                       trajectories=bundle.file_record(trace))
        bundle.write_json(ready / "verification.json", receipt)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        ready.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--cmake", nargs="+", default=["cmake"])
    args = parser.parse_args()
    assemble(args.full, args.mesh, args.output, args.revision, args.features, args.cmake)


if __name__ == "__main__":
    main()
