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


def receipt(record):
    """Summarize the public controls without retaining input or response values."""
    results = record["results"]
    if record["format"] != 1 or not results:
        raise ValueError("Unsupported or empty control record")
    checks = {}
    for name, row in results.items():
        success = row["success"]
        fields = dict(descriptor=row["descriptor"], fixture=row["fixture"],
                      refusal=digest(row["refusal"]),
                      envelope=digest({k: v for k, v in success.items() if k != "report"}))
        report = success["report"]
        if isinstance(report, dict):
            fields.update({"report." + k: digest(v) for k, v in report.items()})
        else:
            fields["report"] = digest(report)
        checks[name] = fields
    return dict(catalogue=record["catalogue"], operations=len(results),
                results=digest(results), checks=checks)


def compare_archive(record, archive, profile):
    """Locate differences even when a remote host provides only fingerprints."""
    local = receipt(record)
    remote = archive.get("profiles", {}).get(profile)
    if (archive.get("format") != 1 or archive.get("source_revision") != record["source_revision"]
            or not isinstance(remote, dict) or remote.get("catalogue") != local["catalogue"]
            or remote.get("operations") != local["operations"]):
        raise ValueError("Incompatible archive, profile, source revision or catalogue")
    checks = remote.get("checks")
    if not isinstance(checks, dict) or checks.keys() != local["checks"].keys():
        raise ValueError("Missing or incompatible per-operation checks")
    changed = {}
    for name, fields in local["checks"].items():
        other = checks[name]
        if not isinstance(other, dict):
            raise ValueError("Expected field fingerprints")
        if fields != other:
            changed[name] = sorted(k for k in fields.keys() | other.keys()
                                   if k not in fields or k not in other or fields[k] != other[k])
    same = local["results"] == remote.get("results")
    return dict(operations=local["operations"], changed=changed, aggregate_match=same,
                failures=len(changed) or int(not same))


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
    archived = cmds.add_parser("compare-archive")
    archived.add_argument("record", type=Path)
    archived.add_argument("receipt", type=Path)
    archived.add_argument("profile", choices=("full", "mesh"))
    args = parser.parse_args()
    if args.command == "record":
        data = record(args.directory)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(data, out, sort_keys=True, allow_nan=False)
        print("Checked", len(data["results"]), "operations on", data["platform"])
        return 0
    if args.command == "compare-archive":
        summary = compare_archive(json.loads(args.record.read_bytes()),
                                  json.loads(args.receipt.read_bytes()), args.profile)
    else:
        summary = compare(json.loads(args.left.read_bytes()), json.loads(args.right.read_bytes()),
                          args.absolute, args.relative, args.subset)
    print(json.dumps(summary, sort_keys=True))
    return int(bool(summary["failures"]))


if __name__ == "__main__":
    sys.exit(main())
