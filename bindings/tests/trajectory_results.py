"""Compare the same bounded simulation controls across installed full profiles."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
from dcc_compute import Compute

RATES = (120, 240)


def example(name):
    return runpy.run_path(str(ROOT / "examples" / name))


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def write(path, data):
    with path.open("xb") as f:
        f.write(encode(data) + b"\n")


def prepare(path):
    # Only the generated test transforms use a decimal grid. Normalize signed
    # zero too, so independent runners start with identical JSON. The recorder
    # never rounds a supplied transform or a result.
    ribbon = example("hair/ribbon_control.py")
    motion = {}
    for hz in RATES:
        frames = ribbon["request"](hz, True)["root_frames"]
        motion[str(hz)] = [
            [[round(value, 11) or 0.0 for value in row] for row in frame]
            for frame in frames
        ]
    write(path, dict(format=1, owner_motion=motion))


class Trace:
    def __init__(self, sdk):
        self.sdk = sdk
        self.calls = []

    def invoke(self, domain, command, request):
        result = self.sdk.invoke(domain, command, request)
        if not result["ok"]:
            raise ValueError(result["message"])
        self.calls.append(dict(operation=domain + "." + command,
                               request=digest(request), result=digest(result)))
        return result


def record(library, source, output):
    inputs = json.loads(source.read_bytes())
    if inputs["format"] != 1:
        raise ValueError("Unexpected controls")
    sdk = Compute(library)
    required = {"mesh", "cloth", "soft-body", "rigid", "volume"}
    catalog = sdk.capabilities()
    if not required.issubset({item["feature"] for item in catalog["operations"]}):
        raise ValueError("Use a build with mesh, cloth, soft-body, rigid and volume")
    scenarios = {}

    def run(key, action, *args):
        recorder = Trace(sdk)
        with contextlib.redirect_stdout(io.StringIO()):
            action(recorder, *args)
        if not recorder.calls or key in scenarios:
            raise ValueError("Empty or duplicate scenario")
        scenarios[key] = recorder.calls

    drape = example("cloth/drape.py")
    for layers in (1, 2):
        for dt in (0.00025, 0.000125):
            for stitched in (False, True):
                run(f"cloth-{layers}-{dt}-{stitched}", drape["simulate"], stitched, dt, layers)
    block = example("soft-body/block.py")
    for material in (6000, 16000):
        for dt in (0.0005, 0.00025):
            run(f"solid-{material}-{dt}", block["run"], material, dt)
    chain = example("rigid/chain.py")
    for dt in (0.001, 0.0005):
        for strength in (0.05, 0.55):
            run(f"rigid-{dt}-{strength}", chain["run"], strength, dt)
    plume = example("volume/plume.py")
    for pressure in (False, True):
        run(f"volume-{pressure}", plume["compare"], pressure)
    ribbon = example("hair/ribbon_control.py")
    for rate in RATES:
        for twist in (False, True):
            request = ribbon["request"](rate, twist)
            motion = inputs["owner_motion"][str(rate)]
            if len(motion) != len(request["root_frames"]):
                raise ValueError("Inconsistent owner sample count")
            request["root_frames"] = motion
            run(f"ribbon-{rate}-{twist}", ribbon["solve"], request)
    write(output, dict(format=1, controls=digest(inputs), catalogue=digest(catalog), scenarios=scenarios))
    print("Recorded", len(scenarios), "cases and", sum(map(len, scenarios.values())), "calls")


def compare(first, second):
    a, b = (json.loads(path.read_bytes()) for path in (first, second))
    if a["format"] != 1 or any(a[k] != b[k] for k in ("format", "catalogue", "controls")):
        raise ValueError("Different controls or backend catalogues")
    if not a["scenarios"] or a["scenarios"].keys() != b["scenarios"].keys():
        raise ValueError("Different or missing scenarios")
    calls = 0
    for name, left in a["scenarios"].items():
        right = b["scenarios"][name]
        if not left or len(left) != len(right):
            raise ValueError("Call count mismatch in " + name)
        for index, (x, y) in enumerate(zip(left, right)):
            for field in ("operation", "request", "result"):
                if x[field] != y[field]:
                    raise ValueError(f"{name}, call {index+1}, mismatched {field}")
            calls += 1
    print("Matched", calls, "calls in", len(a["scenarios"]), "cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generator = commands.add_parser("prepare")
    generator.add_argument("output", type=Path)
    record_cmd = commands.add_parser("record")
    record_cmd.add_argument("library", type=Path)
    record_cmd.add_argument("source", type=Path)
    record_cmd.add_argument("output", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("left", type=Path)
    check.add_argument("right", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "record":
        record(args.library, args.source, args.output)
    else:
        compare(args.left, args.right)


if __name__ == "__main__":
    main()
