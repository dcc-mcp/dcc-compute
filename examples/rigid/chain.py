"""A forced seven-piece linkage with one variable tensile energy threshold."""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def chain(threshold, dt=0.001):
    q = json.loads(Path(__file__).with_name("step.json").read_bytes())
    q.update(gravity_m_s2=[0, -9.81, 0], floor_y_m=0., restitution=0.26,
             friction=0.28, steps=round(0.008/dt), dt_s=dt, iterations=40,
             forces_n={"P6": [1.65, 0, 0]}, max_kinetic_j=60.)
    state = q["state"]
    q["revision"] = state["revision"] = "chain-v1"
    sphere = state["pieces"][0]
    state["pieces"] = []
    for i in range(7):
        material = "brass" if i == 0 else "ceramic"
        piece = dict(sphere, id="P" + str(i), mass_kg=0.22, radius_m=0.057,
                     face_ids=["piece-{}-surface".format(i)], material_id=material,
                     inertia_kg_m2=0.4*0.22*0.057**2, velocity_m_s=[0, 0, 0],
                     center_m=[-0.21, 1.26 - 0.16*i, 0], pinned=i == 0)
        state["pieces"].append(piece)
        if i:
            state["bonds"].append(dict(id="B" + str(i), a="P" + str(i-1), b=piece["id"],
                                       stiffness_n_m=480., rest_m=0.16,
                                       fracture_j=threshold if i == 4 else 4.0))
    return q


def run(sdk, threshold, dt):
    q = chain(threshold, dt)
    original = copy.deepcopy(q["state"]["pieces"])
    events, samples = [], []
    for i in range(120):
        if i == 28:
            q["forces_n"] = {}
        result = sdk.invoke("rigid", "step", q)
        if not result["ok"]:
            raise ValueError(result["message"])
        r = result["report"]
        q["state"] = r["state"]
        events.extend(r["events"])
        samples.extend(r["samples"])
    assert len({e["id"] for e in events}) == len(events)
    assert abs(q["state"]["time_s"] - 0.96) < 1e-10
    for source, after in zip(original, q["state"]["pieces"]):
        for key in ("id", "mass_kg", "inertia_kg_m2", "material_id", "face_ids"):
            assert source[key] == after[key]
    return dict(dt_s=dt, threshold_j=threshold, total_mass_kg=r["total_mass_kg"], events=events,
                impulses=sum(len(s["impulses"]) for s in samples),
                max_penetration_m=max(s["max_penetration_m"] for s in samples),
                end_pieces=[p["center_m"] for p in q["state"]["pieces"]])


if __name__ == "__main__":
    sdk = Compute(sys.argv[1])
    for dt in [0.001, 0.0005]:
        for strength in [0.05, 0.55]:
            print(json.dumps(run(sdk, strength, dt)))
