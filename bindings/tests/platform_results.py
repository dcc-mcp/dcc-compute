"""Record or compare the actual fixture results of two relocated SDKs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples"))
import bundle
import smoke


def digest(obj):
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def record(directory):
    directory = directory.resolve(strict=True)
    manifest = bundle.verify(directory)
    if not manifest["cli"] or manifest["platform"] != sys.platform:
        raise ValueError("Use a trusted CLI bundle for the local platform")
    exe = str(directory / manifest["cli"])
    catalogue = smoke.cli(exe, ["capabilities"])["report"]
    if catalogue != json.loads((directory / "capabilities.json").read_bytes()):
        raise ValueError("Installed CLI disagrees with its catalogue")
    results = {}
    for op in catalogue["operations"]:
        code = op["domain"] + "." + op["command"]
        fixture = directory / "examples" / bundle.relative_name(op["example"])
        if fixture.relative_to(directory).as_posix() not in manifest["files"]:
            raise ValueError("Example is outside the verified bundle")
        payload = json.loads(fixture.read_bytes())
        command = [op["domain"], op["command"], "-"]
        good = smoke.stable(smoke.cli(exe, command, payload), op)
        bad = smoke.cli(exe, command, {})
        if not good["ok"] or bad["ok"] or code in results:
            raise ValueError("Unexpected dispatch result for " + code)
        results[code] = dict(descriptor=digest(op), fixture=digest(payload),
                             success=good, refusal=bad)
    if not results or len(results) != manifest["operations"]:
        raise ValueError("Operation count mismatch")
    return dict(format=1, platform=manifest["platform"], machine=manifest["machine"],
                source_revision=manifest["source_revision"], catalogue=digest(catalogue),
                features=manifest["features"], abi_version=manifest["abi_version"],
                results=results)


def compare(a, b, absolute=0., relative=0., subset=False):
    if not all(math.isfinite(t) and t >= 0. for t in (absolute, relative)):
        raise ValueError("Expected non-negative finite comparison tolerances")
    metadata = ("format", "source_revision", "abi_version")
    if not subset:
        metadata += ("catalogue", "features")
    if a["format"] != 1 or any(a[key] != b[key] for key in metadata):
        raise ValueError("Source, ABI, build features or catalogue differ")
    names = a["results"].keys()
    other = b["results"]
    if subset:
        if not set(a["features"]).issubset(b["features"]) or not names <= other.keys():
            raise ValueError("The first profile must be a subset of the second")
        if not all(row.get("descriptor") for row in a["results"].values()):
            raise ValueError("Per-operation descriptors are required")
        other = {key: other[key] for key in names}
    if not names or names != other.keys():
        raise ValueError("Mismatched operation set")
    changes = 0
    failures = 0
    first = []
    worst = 0.

    def visit(x, y, path):
        nonlocal changes, failures, worst
        if type(x) is type(y):
            if isinstance(x, dict) and x.keys() == y.keys():
                for key in sorted(x):
                    visit(x[key], y[key], path + "/" + key)
                return
            if isinstance(x, list) and len(x) == len(y):
                for i, (left, right) in enumerate(zip(x, y)):
                    visit(left, right, path + "/" + str(i))
                return
            if type(x) is float:
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError("Non-finite result at " + path)
                if x != y:
                    changes += 1
                    worst = max(worst, abs(x-y))
                if math.isclose(x, y, abs_tol=absolute, rel_tol=relative):
                    return
            elif x == y:
                return
        failures += 1
        if len(first) < 12:
            first.append(path)

    visit(a["results"], other, "")
    return dict(operations=len(a["results"]), floating_changes=changes,
                max_absolute_difference=worst, failures=failures, first_failures=first,
                absolute_tolerance=absolute, relative_tolerance=relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    capture = cmds.add_parser("record")
    capture.add_argument("directory", type=Path)
    capture.add_argument("output", type=Path)
    check = cmds.add_parser("compare")
    check.add_argument("left", type=Path)
    check.add_argument("right", type=Path)
    check.add_argument("--absolute", type=float, default=0.)
    check.add_argument("--relative", type=float, default=0.)
    check.add_argument("--subset", action="store_true",
                       help="Compare every operation of the first profile against the second")
    args = parser.parse_args()
    if args.command == "record":
        data = record(args.directory)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(data, out, sort_keys=True, allow_nan=False)
        print("Checked", len(data["results"]), "operations on", data["platform"])
    else:
        summary = compare(json.loads(args.left.read_bytes()), json.loads(args.right.read_bytes()),
                          args.absolute, args.relative, args.subset)
        print(json.dumps(summary, sort_keys=True))
        if summary["failures"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
