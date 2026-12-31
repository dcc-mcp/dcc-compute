"""Assemble a local, relocatable Compute SDK from a trusted native build."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .python.dcc_compute import Compute
else:
    from python.dcc_compute import Compute

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = ("cli", "cpp", "python", "node")
LIBRARIES = {"win32": "dcc_compute_cli.dll", "linux": "libdcc_compute_cli.so",
             "darwin": "libdcc_compute_cli.dylib"}
BINARY = "dcc-compute.exe" if sys.platform == "win32" else "dcc-compute"
LOD_BINARY = "bin/lod_worker" + (".exe" if sys.platform == "win32" else "")
LOD_CLIENT = "python/dcc_lod_job.py"
LOD_EXAMPLES = ("examples/maya/lod_command.py", "examples/maya/lod_roundtrip.py",
                "examples/blender/lod_operator.py")


def stable_version(value):
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
        raise ValueError("Expected a stable SDK version")
    return value


def sdk_version():
    """Use the tag version for distribution builds, including offline rebuilds."""
    value = os.environ.get("DCC_COMPUTE_SDK_VERSION")
    kit = ROOT / "source-kit.json"
    if value is None and kit.is_file():
        value = json.loads(kit.read_bytes()).get("sdk_version")
    return stable_version(value) if value is not None else None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, sort_keys=True, ensure_ascii=False,
                                 indent=2, allow_nan=False) + "\n").encode("utf-8"))


def file_record(path):
    hash_value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hash_value.update(chunk)
    return {"sha256": hash_value.hexdigest(), "bytes": path.stat().st_size}


def relative_name(text):
    # The catalogue is produced by the build. Never use host-absolute paths.
    name = PurePosixPath(text)
    if (not re.fullmatch(r"[a-zA-Z0-9._+/-]+", text) or name.is_absolute()
            or name.as_posix() != text or any(p in (".", "..") for p in name.parts)
            or not name.parts):
        raise ValueError("Expected a portable relative path")
    return name


def verify(directory):
    """Check every recorded file. This is an integrity check on a trusted manifest."""
    root = directory.resolve(strict=True)
    manifest = json.loads((root / "bundle.json").read_bytes())
    if manifest.get("format") != 1 or not manifest.get("files"):
        raise ValueError("Unsupported or empty bundle")
    for name, expected in manifest["files"].items():
        path = root.joinpath(relative_name(name))
        if (path.resolve(strict=True) != path or not path.is_file()
                or file_record(path) != expected):
            raise ValueError("Bundle file mismatch: " + name)
    if manifest["platform"] != sys.platform or manifest["machine"] != platform.machine():
        raise ValueError("Bundle targets a different platform")
    for key in ("cli", "library"):
        if manifest[key] and manifest[key] not in manifest["files"]:
            raise ValueError("Missing bundled " + key)
    worker = manifest.get("lod_worker")
    if worker is not None:
        if (worker != LOD_BINARY or "mesh" not in manifest["features"]
                or "python" not in manifest["clients"]
                or not {LOD_BINARY, LOD_CLIENT, *LOD_EXAMPLES} <= manifest["files"].keys()):
            raise ValueError("Incomplete LOD worker installation")
    for program in (manifest["cli"], worker):
        if program and not os.access(root / relative_name(program), os.X_OK):
            raise ValueError("Bundled program needs execute permission: " + program)
    return manifest


def inspect_build(artifacts, expected):
    library = LIBRARIES[sys.platform]
    cli = artifacts / BINARY
    result = subprocess.run([str(cli), "capabilities"], check=True, timeout=30,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    from_cli = json.loads(result.stdout)["report"]
    from_library = Compute(artifacts / library).capabilities()
    if from_cli != from_library or from_cli.get("abi_version") != 1:
        raise ValueError("CLI/library capability mismatch")
    entries = from_cli["operations"]
    features = sorted({op["feature"] for op in entries})
    if features != sorted(set(expected)):
        raise ValueError("Backend feature mismatch. Found {}".format(features))
    if not entries or len({(op["domain"], op["command"]) for op in entries}) != len(entries):
        raise ValueError("Empty or duplicate operation catalogue")
    return from_cli, features


def collect(artifacts, root, clients, catalogue, lod_worker):
    def copy(path, name):
        target = root / relative_name(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    library = LIBRARIES[sys.platform]
    implib = library + ".lib"
    has_cli = bool(clients & {"cli", "node"})
    has_library = bool(clients & {"cpp", "python"})
    if has_cli:
        copy(artifacts / BINARY, "bin/" + BINARY)
    if has_library:
        copy(artifacts / library, "lib/" + library)
    if "cpp" in clients:
        copy(ROOT / "crates/dcc-compute-cli/include/dcc_compute.h", "include/dcc_compute.h")
        copy(ROOT / "bindings/cpp/dcc_compute.hpp", "include/dcc_compute.hpp")
        copy(ROOT / "bindings/cmake/DccComputeConfig.cmake", "lib/cmake/DccCompute/DccComputeConfig.cmake")
        if sys.platform == "win32":
            copy(artifacts / implib, "lib/" + implib)
    if "python" in clients:
        for module in ("dcc_compute.py", "dcc_nodes.py", "extension.py"):
            copy(ROOT / "bindings/python" / module, "python/" + module)
    if lod_worker is not None:
        copy(lod_worker, LOD_BINARY)
        copy(ROOT / "bindings" / LOD_CLIENT, LOD_CLIENT)
        for path in LOD_EXAMPLES:
            copy(ROOT / path, path)
    if "node" in clients:
        copy(ROOT / "bindings/node/dcc_compute.mjs", "node/dcc_compute.mjs")
    copy(ROOT / "LICENSE", "LICENSE")
    copy(ROOT / "bindings/USAGE.md", "USAGE.md")
    for name in sorted({op["example"] for op in catalogue["operations"]}):
        if relative_name(name).suffix != ".json":
            raise ValueError("Expected a JSON fixture")
        copy(ROOT / "examples" / name, "examples/" + name)
    write_json(root / "capabilities.json", catalogue)
    return ("bin/" + BINARY if has_cli else None,
            "lib/" + library if has_library else None)


def assemble(artifacts, target, clients, features, revision, lod_worker=None):
    if not clients or not set(clients).issubset(CLIENTS):
        raise ValueError("Select a supported client")
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision):
        raise ValueError("Supply the full source commit ID")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if lod_worker is not None and ("mesh" not in features or "python" not in clients):
        raise ValueError("The LOD worker requires the mesh profile and Python client")
    artifacts = artifacts.resolve(strict=True)
    catalogue, available = inspect_build(artifacts, features)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as temp:
        root = Path(temp) / "sdk"
        cli, library = collect(artifacts, root, set(clients), catalogue, lod_worker)
        records = {p.relative_to(root).as_posix(): file_record(p)
                   for p in sorted(root.rglob("*")) if p.is_file()}
        manifest = dict(format=1, source_revision=revision, platform=sys.platform,
                        machine=platform.machine(), clients=sorted(set(clients)),
                        features=available, abi_version=catalogue["abi_version"],
                        operations=len(catalogue["operations"]), cli=cli,
                        library=library, files=records)
        if lod_worker is not None:
            manifest["lod_worker"] = LOD_BINARY
        if version := sdk_version():
            manifest["sdk_version"] = version
        write_json(root / "bundle.json", manifest)
        verify(root)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        root.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("build")
    build.add_argument("artifacts", type=Path)
    build.add_argument("target", type=Path)
    build.add_argument("--clients", nargs="+", choices=CLIENTS, default=CLIENTS)
    build.add_argument("--features", nargs="+", required=True)
    build.add_argument("--revision", required=True)
    build.add_argument("--lod-worker", type=Path, help="Include a trusted mesh worker and host examples")
    check = commands.add_parser("verify")
    check.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        result = assemble(args.artifacts, args.target, args.clients, args.features, args.revision,
                          args.lod_worker)
    else:
        result = verify(args.target)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, sort_keys=True))


if __name__ == "__main__":
    main()
