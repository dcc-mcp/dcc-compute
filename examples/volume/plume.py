"""Reproducible periodic tracer and projected velocity examples."""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def plume(project=False):
    q = json.loads(Path(__file__).with_name("step.json").read_bytes())
    q["revision"] = q["state"]["revision"] = "vapor-v1"
    q.update(steps=1, dt_s=0.02, project=project, buoyancy_m_s2_k=0.03 if project else 0.)
    s = q["state"]
    s.update(resolution=[24, 24, 12] if project else [48, 32, 16],
             voxel_m=0.05, origin_m=[-0.4, -0.4, -0.3],
             background_m_s=[0.25, 0.12, 0] if project else [1.1, 0.32, 0.0])
    # Only the initial condition is analytic. Subsequent fields come from Compute.
    tiles = {}
    for x in range(1, 17):
        for y in range(2, 19):
            for z in range(1, 12):
                density = 0.
                for cx, cy, cz, radius in [(9, 8, 6, 4.1), (6, 11, 6, 3.4),
                                           (11, 12, 7, 3.8), (13, 9, 6, 2.9), (8, 14, 5, 2.3)]:
                    d = ((x-cx)**2 + (y-cy)**2 + (z-cz)**2) / radius**2
                    density += max(0., 1.-d)**2
                if density == 0.:
                    continue
                origin = tuple(k // 4 * 4 for k in (x,y,z))
                samples = tiles.setdefault(origin, [])
                samples.append(dict(index=x%4 + 4*(y%4) + 16*(z%4),
                                    density_kg_m3=0.7*density, temperature_delta_k=65*density,
                                    velocity_delta_m_s=[0., 0., 0.]))
    s["tiles"] = [dict(origin=list(origin), cells=values) for origin, values in sorted(tiles.items())]
    return q


def digest(state):
    data = json.dumps(state, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def step(sdk, q):
    answer = sdk.invoke("volume", "step", q)
    if not answer["ok"]:
        raise ValueError(answer["message"])
    return answer["report"]


def compare(sdk, project):
    q = plume(project)
    q["steps"] = 4 if project else 24
    dense = step(sdk, dict(q, storage="dense"))
    tiled = step(sdk, q)
    assert dense["state"] == tiled["state"]
    half = step(sdk, dict(q, steps=q["steps"]//2))
    final = step(sdk, dict(q, steps=q["steps"]//2, state=half["state"]))
    assert digest(final["state"]) == digest(tiled["state"])
    last = tiled["samples"][-1]
    assert abs(tiled["initial"]["mass_kg"] - last["metrics"]["mass_kg"]) < 1e-11
    if project:
        assert last["projection"]["before_max_s_inv"] > 0.01
        assert last["metrics"]["divergence_max_s_inv"] <= q["divergence_tolerance_s_inv"]
    else:
        assert tiled["initial"]["allocated_cells"] < dense["initial"]["allocated_cells"]
    print(json.dumps(dict(project=project, state_sha256=digest(tiled["state"]),
                          start=tiled["initial"], end=last)))


if __name__ == "__main__":
    client = Compute(sys.argv[1])
    for enable_projection in (False, True):
        compare(client, enable_projection)
