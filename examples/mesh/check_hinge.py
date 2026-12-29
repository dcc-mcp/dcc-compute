"""Check a held-out hinge pose against a separate projection-and-edge oracle."""
import json
import math
from pathlib import Path
import subprocess
import sys

from hinge import generate


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def segment2(p, a, b):
    ab, ap = sub(b, a), sub(p, a)
    t = max(0, min(1, dot(ab, ap) / dot(ab, ab)))
    delta = tuple(x - t*y for x, y in zip(ap, ab))
    return dot(delta, delta)


def triangle2(p, tri):
    a, b, c = tri
    x, y, z = sub(b, a), sub(c, a), sub(p, a)
    xx, xy, yy, xz, yz = dot(x, x), dot(x, y), dot(y, y), dot(x, z), dot(y, z)
    det = xx*yy - xy*xy
    u, v = (yy*xz - xy*yz) / det, (xx*yz - xy*xz) / det
    if u >= 0 and v >= 0 and u + v <= 1:
        d = tuple(zi - u*xi - v*yi for xi, yi, zi in zip(x, y, z))
        return dot(d, d)
    return min(segment2(p, a, b), segment2(p, b, c), segment2(p, c, a))


def twist(geometry, skin):
    # The test hinge rotates only the second joint around X at the origin.
    s, c = math.sin(-0.45), math.cos(-0.45)
    points = []
    for v in geometry["vertices"]:
        x, y, z = v["position"]
        base, tip = skin["weights"][v["id"]]
        points.append((x, base*y + tip*(c*y - s*z), base*z + tip*(s*y + c*z)))
    return [[points[i] for i in f["vertices"]] for f in geometry["faces"]]


def distances(src, dst):
    for a, b, c in src:
        for group in ([a], [b], [c], [a, b], [a, c], [b, c], [a, b, c]):
            point = [sum(axis)/len(axis) for axis in zip(*group)]
            yield math.sqrt(min(triangle2(point, tri) for tri in dst))


def check(binary):
    query = generate("both")
    output = subprocess.run([str(Path(binary).resolve(strict=True)), "mesh", "decimate", "-"],
                            input=json.dumps(query).encode(), stdout=subprocess.PIPE,
                            check=True, timeout=60)
    report = json.loads(output.stdout)["report"]
    assert report["after"]["faces"] == 100 and report["stop_reason"] == "target_reached"
    result = report["attributes"]["fields"]
    assert result["surface"]["textures"] == query["attributes"]["surface"]["textures"]
    for row in (6 + 13 * i for i in range(7)):
        key = "v" + str(row)
        assert key in report["locked_vertices"]
        assert report["vertex_map"][key] == key
    source = twist(query["object"], query["attributes"]["skin"])
    target = twist(report["object"], result["skin"])
    values = sorted(list(distances(source, target)) + list(distances(target, source)))
    holdout = report["attributes"]["quality"]["poses"][1]
    assert holdout["id"] == "twist" and not holdout["objective"]
    measured = holdout["deviation"]
    assert measured["samples"] == len(values) == 1708
    assert abs(measured["max_m"] - values[-1]) < 1e-9
    assert abs(measured["p95_m"] - values[math.ceil(len(values) * 0.95) - 1]) < 1e-9
    assert 0 < values[-1] < result["skin"]["max_deviation_m"]
    print("Hinge readback checked at {} points, maximum {:.6f} m".format(len(values), values[-1]))


if __name__ == "__main__":
    check(sys.argv[1])
