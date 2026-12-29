"""Control values and installed SDK selection for the folded-strip studies."""
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings"))
import bundle

# Known edge paths on examples/mesh/distance.json. The source and rear tip
# are 1 cm apart in space but 4.01 m apart along this particular edge graph.
PATH_M = {"a0": 0., "a1": 1., "b0": 1., "b1": 2., "c0": 2., "c1": 3.,
          "k0": 2.01, "k1": 3.01, "d0": 3.01, "d1": 4.01, "e0": 4.01, "e1": 5.01}
RADII = (1.2, 2.4)
HEIGHTS = (-0.30, -0.05, -0.30)


def backend(directory):
    directory = Path(directory).resolve(strict=True)
    info = bundle.verify(directory)
    if (info["platform"] != sys.platform or "python" not in info["clients"]
            or "mesh" not in info["features"]):
        raise ValueError("Use a matching Python SDK with the mesh feature")
    sys.path.insert(0, str(directory / "python"))
    import dcc_nodes
    if Path(dcc_nodes.__file__).resolve().parent != (directory / "python").resolve():
        raise RuntimeError("A different node client was already loaded")
    node = dcc_nodes.Node(directory / info["library"], "mesh", "distance")
    spec = json.loads((directory / "examples/mesh/distance.json").read_bytes())
    if spec["unit"] != "meters" or spec["object"]["id"] != "fold":
        raise ValueError("Expected the supplied folded strip in metres")
    return node, spec


def check(args, result, height, assigned, evaluated):
    assert result["revision"] == args["revision"]
    assert result["object_id"] == args["object"]["id"]
    assert result["radius_m"] == args["radius_m"]
    points = args["object"]["vertices"]
    values = {row["id"]: row["weight"] for row in result["vertices"]}
    ids = [v["id"] for v in points]
    assert len(set(ids)) == len(ids) == len(values) == len(assigned) == len(evaluated)
    assert set(ids) == set(values) == set(PATH_M)
    errors, offsets = [], {}
    for v, weight, actual in zip(points, assigned, evaluated):
        key = v["id"]
        expected = max(0., 1.-PATH_M[key]/args["radius_m"])
        assert abs(expected - values[key]) < 1e-6 and abs(weight-values[key]) < 1e-6
        x, y, z = v["position"]
        offsets[key] = actual[2] - z
        errors.append(math.dist(actual, (x, y, z + height*expected)))
    assert max(errors) < 2e-6 and abs(offsets["e0"]) < 1e-8
    return dict(radius_m=args["radius_m"], height_m=height, weighted=sum(w > 0 for w in values.values()),
                max_error_m=max(errors), offsets_m=offsets)


def compare(first, second):
    reports = [json.loads((Path(path)/"readback.json").read_bytes()) for path in (first, second)]
    expected = [(r, h) for r in RADII for h in HEIGHTS]
    for rows in reports:
        assert [(v["radius_m"], v["height_m"]) for v in rows] == expected
    peak = 0.
    for a,b in zip(*reports):
        assert set(a["offsets_m"]) == set(b["offsets_m"]) == set(PATH_M)
        assert a["weighted"] == b["weighted"]
        peak = max(peak, max(abs(a["offsets_m"][k]-b["offsets_m"][k]) for k in PATH_M))
    assert peak < 2e-6
    print(len(expected)*len(PATH_M), "ID-matched displacements. Maximum difference (m)", peak)


if __name__ == "__main__":
    compare(*sys.argv[1:])
