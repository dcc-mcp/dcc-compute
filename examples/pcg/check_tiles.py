"""Exercise global tile ownership and a full-scan nearest-neighbor sample."""
from pathlib import Path
import hashlib
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def points_hash(placements):
    data = json.dumps(placements, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def check(sdk):
    source = json.loads(Path(__file__).with_name("tiles.json").read_bytes())
    for seed in (0, 7, 42):
        request = dict(source, count=10000, spacing_m=0.002, max_attempts=20000, seed=seed)
        one = sdk.invoke("pcg", "scatter", request)["report"]
        request["tiles"].reverse()
        two = sdk.invoke("pcg", "scatter", request)["report"]
        assert one == two and one["shortfall"] == 0
        digest = points_hash(one["placements"])
        assert points_hash(two["placements"]) == digest
        all_ids = [k for tile in one["ownership"]["by_tile"].values() for k in tile]
        assert len(set(all_ids)) == len(all_ids) == request["count"]
        assert set(all_ids) == {p["id"] for p in one["placements"]}
        points = [p["position"] for p in one["placements"]]
        nearest = []
        for i in range(0, len(points), 100):
            x, y, z = points[i]
            d = min(math.sqrt((x-a)**2 + (y-b)**2 + (z-c)**2)
                    for j, (a, b, c) in enumerate(points) if j != i)
            assert d >= request["spacing_m"]
            nearest.append(d)
        cuts = [0.002, 0.003, 0.005, 0.008, math.inf]
        histogram = [sum(lo <= d < hi for d in nearest) for lo, hi in zip(cuts, cuts[1:])]
        assert sum(histogram) == 100
        print(seed, one["attempts"], histogram, digest)


if __name__ == "__main__":
    check(Compute(sys.argv[1]))
