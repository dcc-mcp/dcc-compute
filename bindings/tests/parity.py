"""Run after compiling the native library, CLI and consumer.cpp."""
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "python"))
from dcc_compute import Compute

library, cli, cpp = (str(Path(p).resolve(strict=True)) for p in sys.argv[1:4])
sdk = Compute(library)


def run(cmd, payload=None, status=0):
    data = None if payload is None else json.dumps(payload).encode()
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=30)
    if p.returncode != status:
        raise RuntimeError((p.returncode, p.stderr))
    return json.loads(p.stdout or p.stderr)


node = ["node", str(here / "consumer.mjs"), cli]
manifest = run([cli, "capabilities"])["report"]
assert sdk.capabilities() == manifest == run(node)
assert run([cpp], {"command": "capabilities"})["report"] == manifest
names = [(op["domain"], op["command"]) for op in manifest["operations"]]
assert len(set(names)) == len(names)
for path, domain, command in [
    ("mesh/static-crossing.json", "mesh", "inspect"),
    ("mesh/correspondence.json", "mesh", "correspondence"),
    ("particles/neighbor-query.json", "particles", "neighbors"),
]:
    if (domain, command) not in names:
        continue
    source = (here.parents[1] / "examples" / path).read_bytes()
    for args, ok in [(json.loads(source), True), ({"schema_version": 99}, False)]:
        expected = run([cli, domain, command, "-"], args, 0 if ok else 2)
        assert expected["ok"] is ok
        assert expected == sdk.invoke(domain, command, args)
        assert expected == run(node + [domain, command], args)
        assert expected == run([cpp], dict(domain=domain, command=command, arguments=args),
                               0 if ok else 4)
    print(domain, command, "full positive and negative envelopes agree")
assert sdk.invoke("missing", "op", {})["ok"] is False
print("ABI 1, {} compiled commands".format(len(names)))
