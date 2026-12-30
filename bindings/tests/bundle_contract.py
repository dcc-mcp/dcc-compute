"""Relocate installed clients and exercise real consumers outside the checkout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
import bundle


def check(command, cwd, request=None):
    data = None if request is None else json.dumps(request).encode()
    child = subprocess.run(command, cwd=str(cwd), input=data, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=180)
    if child.returncode:
        raise RuntimeError((child.stdout + child.stderr).decode(errors="replace"))
    return child.stdout


def rejects(*args):
    try:
        args[0](*args[1:])
    except (ValueError, FileExistsError):
        return
    raise AssertionError("Expected refusal")


def native(cmake, package, work, manifest):
    build = work / "consumer"
    check(cmake + ["-S", str(TESTS / "cmake"), "-B", str(build),
                   "-DCMAKE_PREFIX_PATH=" + str(package), "-DCMAKE_BUILD_TYPE=Release"], work)
    check(cmake + ["--build", str(build), "--config", "Release"], work)
    consumers = {}
    for target in ("example_c", "example_cpp"):
        name = target + (".exe" if sys.platform == "win32" else "")
        exe = build / "bin" / "Release" / target / name
        consumers[target] = exe
        for _ in range(3):
            raw = check([str(exe)], work, {"command": "capabilities"})
            try:
                result = json.loads(raw)
            except ValueError as exc:
                raise AssertionError("{} returned incomplete JSON ({} bytes)".format(
                    target, len(raw))) from exc
            assert result["ok"] is True and result["report"] == manifest
        if target == "example_cpp":
            payload = json.loads((package / "examples/mesh/distance.json").read_bytes())
            request = dict(domain="mesh", command="distance", arguments=payload)
            assert json.loads(check([str(exe)], work, request))["report"]["reachable"] == 12
    return consumers


def exercise(build, revision, cmake):
    features = sorted({op["feature"] for op in bundle.Compute(
        build / bundle.LIBRARIES[sys.platform]).capabilities()["operations"]})
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        scratch = work / "staged"
        rejects(bundle.assemble, build, scratch, ["python"], ["wrong"], revision)
        assert not scratch.exists()
        rejects(bundle.assemble, build, scratch, ["cli"], features, revision, build / "unused")
        rejects(bundle.assemble, build, scratch, ["python"], ["other"], revision, build / "unused")
        assert not scratch.exists()
        for kind in ("python", "node", "cpp", "cli"):
            bundle.assemble(build, scratch, [kind], features, revision)
            rejects(bundle.assemble, build, scratch, [kind], features, revision)
            # Copy to a directory whose name contains spaces and non-ASCII text.
            package = work / ("SDK \u79fb\u52a8 " + kind)
            scratch.rename(package)
            metadata = bundle.verify(package)
            manifest = json.loads((package / "capabilities.json").read_bytes())
            assert metadata["features"] == features
            assert metadata["operations"] == len(manifest["operations"])
            assert bool(metadata["cli"]) == (kind in ("node", "cli"))
            assert bool(metadata["library"]) == (kind in ("python", "cpp"))
            assert "lod_worker" not in metadata and bundle.LOD_CLIENT not in metadata["files"]
            assert not (package / "target").exists()
            if kind == "cli":
                exe = package / metadata["cli"]
                assert json.loads(check([exe, "capabilities"], package))["report"] == manifest
                answer = json.loads(check([exe, "mesh", "distance", "examples/mesh/distance.json"],
                                          package))
                assert answer["report"]["reachable"] == 12
            elif kind == "cpp":
                native(cmake, package, work, manifest)
            else:
                example = (package / "USAGE.md").read_text(encoding="utf-8")
                tag = "python" if kind == "python" else "js"
                body = example.split("```" + tag + "\n")[1].split("```")[0]
                path = package / ("test.py" if kind == "python" else "test.mjs")
                path.write_bytes(body.encode())
                command = [sys.executable, "-B"] if kind == "python" else ["node"]
                assert json.loads(check(command + [str(path)], package))["ok"] is True
            copied = package / "examples/mesh/distance.json"
            copied.write_text("{}", encoding="utf-8")
            rejects(bundle.verify, package)
            print(kind, "relocation, invocation and integrity checks passed")
        for bad in ("../x", "C:/x", "/x", "a//b", "x/../../a", "x\\y"):
            rejects(bundle.relative_name, bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--cmake", nargs="+", default=["cmake"])
    args = parser.parse_args()
    exercise(args.build.resolve(strict=True), args.revision, args.cmake)
