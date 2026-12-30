"""Check source clients or an explicitly selected, unpacked SDK."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
for name in ("library", "cli", "cpp"):
    parser.add_argument(name, type=Path)
parser.add_argument("--sdk", type=Path, help="Read both client modules and examples from this SDK")
options = parser.parse_args()
clients = options.sdk.resolve(strict=True) if options.sdk else here.parent
examples = (clients if options.sdk else here.parents[1]) / "examples"
sys.path.insert(0, str(clients / "python"))
import dcc_compute

if Path(dcc_compute.__file__).resolve() != clients / "python/dcc_compute.py":
    raise RuntimeError("Loaded a Python client outside the selected SDK")
cli, cpp = (str(p.resolve(strict=True)) for p in (options.cli, options.cpp))
sdk = dcc_compute.Compute(options.library)


def run(cmd, payload=None, status=0):
    data = None if payload is None else json.dumps(payload).encode()
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=30)
    if p.returncode != status:
        raise RuntimeError((p.returncode, p.stderr))
    return json.loads(p.stdout or p.stderr)


node = ["node", str(here / "consumer.mjs"), str(clients / "node/dcc_compute.mjs"), cli]
manifest = run([cli, "capabilities"])["report"]
assert sdk.capabilities() == manifest == run(node)
assert run([cpp], {"command": "capabilities"})["report"] == manifest
names = [(op["domain"], op["command"]) for op in manifest["operations"]]
assert len(set(names)) == len(names)
for op in manifest["operations"]:
    domain, command = op["domain"], op["command"]
    path = examples / op["example"]
    source = path.read_bytes()
    for args, ok in [(json.loads(source), True), ({}, False)]:
        expected = run([cli, domain, command, "-"], args, 0 if ok else 2)
        assert expected["ok"] is ok, (domain, command)
        results = [expected, sdk.invoke(domain, command, args),
                   run(node + [domain, command], args),
                   run([cpp], dict(domain=domain, command=command, arguments=args),
                       0 if ok else 4)]
        if ok:
            for result in results:
                for pointer in op["node"]["cache_exclude"]:
                    assert pointer == "/report/timings_ms"
                    observed = result["report"].pop("timings_ms")
                    assert all(value >= 0 for value in observed.values())
        assert all(item == expected for item in results), (path, ok)
    assert path.read_bytes() == source
    print(domain, command, "positive and negative envelopes agree")
assert sdk.invoke("missing", "op", {})["ok"] is False
print("ABI 1, {} compiled commands".format(len(names)))
