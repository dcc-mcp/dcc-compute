"""Exercise node selection, error handling and cache key semantics."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "python"))
from dcc_nodes import Node


def raises(expected, fn, *args):
    try:
        fn(*args)
    except expected:
        return
    raise AssertionError("expected {}".format(expected))


library = sys.argv[1]
raises(LookupError, Node, library, "invalid", "unknown")
node = Node(library, "mesh", "distance")
args = json.loads((here.parents[1] / "examples/mesh/distance.json").read_bytes())
baseline = node.cache_key(args)
assert node.cache_key(dict(reversed(list(args.items())))) == baseline
assert node.cache_key(dict(args, radius_m=0.4)) != baseline
assert node.cache_key(dict(args, revision="later")) != baseline
assert node.descriptor["source_port"] == "object"
assert node.descriptor["live_cook"] is False
assert node.compute(args)["vertices"][0]["weight"] == 1.0
assert node.cache_key(args) == baseline
raises(ValueError, node.compute, dict(args, radius_m=-1))
raises(ValueError, node.cache_key, dict(args, radius_m=float("nan")))
print("Distance node revision, parameter and backend checks passed")
