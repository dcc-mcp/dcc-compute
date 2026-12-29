"""A small editable tetrahedral block with a mapped boundary surface."""
from collections import defaultdict
from itertools import permutations, product
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def block(young, dt=0.0005):
    q = json.loads(Path(__file__).with_name("deform.json").read_bytes())
    q["state"]["vertices"] = []
    q["state"]["revision"] = q["revision"] = "block-r1"
    q["materials"][0].update(young_pa=young, density_kg_m3=120, poisson=0.28)
    q.update(tetrahedra=[], shell=[], rest_m={}, skin=[])
    ctl = q["motion"]
    ctl.update(dt_s=dt, steps=round(0.008/dt), damping_per_s=19,
               gravity_m_s2=[0, 0, 0], iterations=2,
               plane=dict(id="support", point_m=[0, 0, 0], normal=[0, 1, 0], thickness_m=0.004))

    def name(idx):
        return "p{}{}{}".format(*idx)

    for i, j, k in product(range(4), repeat=3):
        key = name([i, j, k])
        p = [(i-1.5)*0.08, 0.004 + j*0.08, (k-1.5)*0.08]
        q["rest_m"][key] = p
        q["state"]["vertices"].append(dict(id=key, position_m=p, velocity_m_s=[0, 0, 0]))
        if j == 0 and i in (0, 3) and k in (0, 3):
            ctl["attachments"].append(dict(id="pin-" + key, vertex_id=key, target_m=p))

    faces = defaultdict(list)
    mapping = {}
    for start in product(range(3), repeat=3):
        for axes in permutations(range(3)):
            point = list(start)
            ids = [name(point)]
            for axis in axes:
                point[axis] += 1
                ids.append(name(point))
            tet = "t" + str(len(q["tetrahedra"]))
            q["tetrahedra"].append(dict(id=tet, vertices=ids, material_id="foam"))
            for j, key in enumerate(ids):
                mapping.setdefault(key, dict(id=key, tet_id=tet,
                                             barycentric=[int(i == j) for i in range(4)]))
                tri = [k for k in ids if k != key]
                faces[tuple(sorted(tri))].append(key)

    for face, adjacent in faces.items():
        if len(adjacent) != 1:
            continue
        tri = list(face)
        # Every boundary triangle lies on an axis plane.
        a, b, c = [q["rest_m"][key] for key in tri]
        axis = next(k for k in range(3) if a[k] == b[k] == c[k])
        i, j = (axis+1) % 3, (axis+2) % 3
        signed = (b[i]-a[i])*(c[j]-a[j]) - (b[j]-a[j])*(c[i]-a[i])
        if signed * (q["rest_m"][adjacent[0]][axis]-a[axis]) > 0:
            tri.reverse()
        q["shell"].append(dict(id="f" + str(len(q["shell"])), vertices=tri))
        if axis == 1 and a[axis] > 0.2:
            for vertex in tri:
                f = ctl["loads_n"].setdefault(vertex, [0., 0., 0.])
                f[1] -= 100. / (18*3)

    surface = {vertex for face in q["shell"] for vertex in face["vertices"]}
    q["skin"] = [mapping[key] for key in sorted(surface)]
    assert len(q["skin"]) == 56 and len(q["shell"]) == 108 and len(q["tetrahedra"]) == 162
    assert abs(sum(v[1] for v in ctl["loads_n"].values()) + 100.) < 1e-9
    return q


def run(sdk, young, dt):
    q = block(young, dt)
    worst = 1.
    peak, compression, height = 0., 0., 0.
    penetrations = []
    for i in range(120):
        if i == 30:
            q["motion"]["loads_n"] = {}
        answer = sdk.invoke("soft-body", "deform", q)
        if not answer["ok"]:
            raise ValueError(answer["message"])
        r = answer["report"]
        q["state"] = r["state"]
        fields = r["evaluation"]["elements"]
        h = [point["position_m"][1] for point in fields["skin"]
             if q["rest_m"][point["binding"]["id"]][1] > 0.2]
        height = math.fsum(h) / len(h) - 0.004
        peak = max(peak, 0.24 - height)
        worst = min(worst, fields["min_jacobian"])
        if i == 29:
            compression = 0.24 - height
        penetrations.extend(s["max_penetration_m"] for s in r["samples"])
    assert worst > 0. and max(penetrations) < 1e-7
    return dict(young_pa=young, dt_s=dt, mass_kg=r["total_mass_kg"], peak_m=peak,
                compression_m=compression, residual_m=abs(height-0.24),
                min_sampled_j=worst, volume_change=fields["relative_volume_change"],
                penetration_m=max(penetrations))


if __name__ == "__main__":
    client = Compute(sys.argv[1])
    for material in (6000, 16000):
        for step in (0.0005, 0.00025):
            print(json.dumps(run(client, material, step)), flush=True)
