"""Two original garment panels. Compare an open gap with an authored stitched seam."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def panels(stitched, dt=0.000125, layers=1):
    if layers not in (1, 2):
        raise ValueError("Expected one or two uncoupled layers")
    q = json.loads(Path(__file__).with_name("membrane.json").read_bytes())
    points, faces, hinges = [], [], []
    motion = q["motion"]
    motion.update(dt_s=dt, steps=round(0.004/dt), damping_per_s=3.0, iterations=3,
                  plane=dict(id="table", point_m=[0, 0, 0], normal=[0, 1, 0], thickness_m=0.004))
    edges = defaultdict(list)
    nx, ny = 4, 9
    for layer in range(layers):
        for panel, sign in [("a", -1), ("b", 1)]:
            def name(i, j):
                return "{}{}-{}-{}".format(panel, layer, i, j)

            for j in range(ny + 1):
                for i in range(nx + 1):
                    key = name(i, j)
                    pos = [sign * (0.006 + 0.06*i), 0.278 + layer*0.025, j*0.06]
                    vel = [sign * 0.31 * j/ny, 0, 0]
                    points.append(dict(id=key, position_m=pos, velocity_m_s=vel))
                    if j == 0 and i in (0, nx):
                        motion["attachments"].append(dict(id="pin-" + key, vertex_id=key, target_m=pos))
                    if j > 0 and i == 0:
                        motion["loads_n"][key] = [sign*0.004, 0, 0]
                        if stitched and panel == "b":
                            motion["links"].append(dict(id="seam-" + key, a="a" + key[1:], b=key,
                                                        rest_length_m=0.012, compliance_m_n=0.0))
                    if i == 0 or j == 0:
                        continue
                    for uv in [[(i-1,j-1), (i,j-1), (i,j)], [(i-1,j-1), (i,j), (i-1,j)]]:
                        if sign < 0:
                            uv.reverse()
                        names = [name(u, v) for u, v in uv]
                        fid = "f" + str(len(faces))
                        faces.append(dict(id=fid, material_id="canvas", vertices=names,
                                          uv_ids=["uv-" + k for k in names],
                                          chart_m=[[u*0.06, v*0.06] for u, v in uv]))
                        for a, b in zip(names, names[1:] + names[:1]):
                            edges[tuple(sorted((a, b)))].append(fid)
    for pair in edges.values():
        if len(pair) == 2:
            hinges.append(dict(id="h" + str(len(hinges)), faces=pair, stiffness_j=0.0006))
    q["faces"], q["bends"], q["state"]["vertices"] = faces, hinges, points
    q["revision"] = q["state"]["revision"] = "panels-v1"
    return q


def simulate(lib, stitched, dt, layers=1):
    q = panels(stitched, dt, layers)
    samples = []
    peak_strain, peak_angle = 0.0, 0.0
    for _ in range(120):
        response = lib.invoke("cloth", "membrane", q)
        if not response["ok"]:
            raise ValueError(response)
        r = response["report"]
        q["state"] = r["state"]
        samples.extend(r["samples"])
        elements = r["evaluation"]["elements"]
        peak_strain = max(peak_strain, max(abs(row[k]) for row in elements["faces"]
                                           for k in ("warp", "weft", "shear")))
        peak_angle = max(peak_angle, max(row["angle_rad"] for row in elements["bends"]))
    pos = {v["id"]: v["position_m"] for v in q["state"]["vertices"]}
    gap = math.sqrt(sum((a-b)**2 for a,b in zip(pos["a0-0-9"], pos["b0-0-9"])))
    assert abs(q["state"]["time_s"] - 0.48) < 1e-10
    assert all(s["max_pin_drift_m"] < 1e-10 and s["max_penetration_m"] <= 1e-7 for s in samples)
    if stitched:
        assert abs(gap - 0.012) < 1e-7
    return dict(layers=layers, stitched=stitched, dt_s=dt, mass_kg=r["total_mass_kg"],
                gap_m=gap, sampled_peak_strain=peak_strain, sampled_peak_bend_rad=peak_angle,
                contacts=sum(s["contact_starts"] for s in samples),
                penetration_m=max(s["max_penetration_m"] for s in samples),
                pre_solve_m=max(s["predicted_penetration_m"] for s in samples),
                pin_m=max(s["max_pin_drift_m"] for s in samples),
                link_m=max(s["max_link_residual_m"] for s in samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    args = parser.parse_args()
    sdk = Compute(args.library)
    for layers in (1, 2):
        for dt in (0.00025, 0.000125):
            for stitched in (False, True):
                print(json.dumps(simulate(sdk, stitched, dt, layers)), flush=True)
