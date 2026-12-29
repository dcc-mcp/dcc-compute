"""Reproduce matched owner motion at 120 and 240 Hz for one ribbon."""
from pathlib import Path
import json
import math
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
from dcc_compute import Compute


def request(rate, twist):
    q = json.loads((ROOT / "examples/hair/ribbon.json").read_bytes())
    q["revision"] = "card-control-v1"
    q["dt_s"] = 1. / rate
    if not twist:
        q["twist_compliance"] = None
    q["root_frames"] = []
    for step in range(1, rate*6//5 + 1):
        t = step / rate
        a = math.tau*t
        theta = 1.05*math.sin(a)
        c, s = math.cos(theta), math.sin(theta)
        q["root_frames"].append([
            [c, 0., s, 0.060*math.sin(a)],
            [0., 1., 0., 0.072*math.sin(a) + 0.016*math.sin(2*a)],
            [-s, 0., c, 0.035*math.sin(2*a)],
        ])
    return q


def validate(q, result):
    samples = result["samples"]
    assert len(samples) == len(q["root_frames"])
    assert len(result["triangles"]) == (len(q["rows"])-1)*2
    ids = [p["id"] for row in q["rows"] for p in row]
    previous = set(result["initial_contact"])
    starts, ends = 0, 0
    for owner, sample in zip(q["root_frames"], samples):
        assert [p["id"] for p in sample["particles"]] == ids
        assert sample["max_penetration_m"] <= q["tolerance_m"]
        for i in range(4):
            p = q["rows"][i//2][i%2]["position"]
            expected = [sum(a*b for a,b in zip(row, p+[1.])) for row in owner]
            observed = sample["particles"][i]["position"]
            assert max(abs(a-b) for a,b in zip(expected, observed)) < 1e-10
        current = set(sample["contacting"])
        entered = {e["particle_id"] for e in sample["events"] if e["entering"]}
        left = {e["particle_id"] for e in sample["events"] if not e["entering"]}
        assert entered == current-previous and left == previous-current
        starts += len(entered)
        ends += len(left)
        previous = current

    def peak(name):
        return max(s[name] for s in samples)

    return dict(twist_deg=peak("max_twist_error_deg"), bend_deg=peak("max_bend_deg"),
                stretch_mm=1000*peak("max_rail_stretch_m"), energy_j=peak("kinetic_energy_j"),
                travel_mm=1000*peak("tip_displacement_m"), root_m=peak("root_drift_m"),
                penetration_m=peak("max_penetration_m"), starts=starts, ends=ends)


def solve(sdk, q):
    response = sdk.invoke("hair", "ribbon", q)
    if not response["ok"]:
        raise ValueError(response["message"])
    return response["report"]


def run(library):
    sdk = Compute(library)
    for rate in (120, 240):
        for twist in (False, True):
            q = request(rate, twist)
            report = solve(sdk, q)
            summary = validate(q, report)
            times = []
            for _ in range(10):
                start = time.perf_counter()
                repeat = solve(sdk, q)
                times.append((time.perf_counter()-start)*1000)
                assert repeat == report
            print(rate, twist, json.dumps(summary), "median_ms", round(statistics.median(times), 2))


if __name__ == "__main__":
    run(sys.argv[1])
