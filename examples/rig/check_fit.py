"""Optional NumPy oracle for the Blender fit study, independent of the SDK."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np


def affine(rows):
    return np.vstack([np.asarray(rows, dtype=float), [0., 0., 0., 1.]])


def solve(columns, old, penalty):
    # Enumerate supports but solve a full equality KKT system on each,
    # independently of the kernel's reduced Cholesky systems.
    n = len(old)
    gram = np.einsum("pik,pij->kj", columns, columns) / len(columns)
    h = gram + penalty**2*np.eye(n)
    b = old*penalty**2

    def cost(x):
        return x @ (h @ x - 2*b)

    best = old
    for count in range(1, n+1):
        for support in combinations(range(n), count):
            sel = list(support)
            matrix = np.block([[h[np.ix_(sel, sel)], np.ones((count, 1))],
                               [np.ones((1, count)), np.zeros((1, 1))]])
            solution = np.linalg.solve(matrix, np.r_[b[sel], 1.])[:-1]
            if solution.min() < -1e-12:
                continue
            candidate = np.zeros(n)
            candidate[sel] = solution
            if cost(candidate) < cost(best):
                best = candidate
    return best


def check(folder):
    request = json.loads((folder / "input.json").read_bytes())
    result = json.loads((folder / "fit.json").read_bytes())
    assert request["unit"] == "centimeters"
    joints = {j["id"]: affine(j["inverse_bind"]) for j in request["joints"]}
    samples = []
    for frame in request["training"]:
        transforms = {p["joint_id"]: affine(p["world"]) @ joints[p["joint_id"]]
                      for p in frame["posed_joints"]}
        values = {v["id"]: v["position"] for v in frame["observed"]}
        samples.append((transforms, values))
    rows = {r["vertex_id"]: r for r in result["rows"]}
    assert len(rows) == len(request["vertices"]) == 576
    maximum = 0.
    for vertex in request["vertices"]:
        key = vertex["id"]
        row = rows[key]
        assert row["status"] == "proposed" and 0 <= row["gap_m2"] <= request["gap_tolerance_m2"]
        before = {i["joint_id"]: i["weight"] for i in vertex["influences"]}
        after = {i["joint_id"]: i["weight"] for i in row["proposal"]}
        assert before.keys() == after.keys()
        old = np.asarray(list(before.values()))
        old /= old.sum()
        point = np.r_[vertex["position"], 1.]
        columns = np.array([[(transforms[j] @ point)[:3] - values[key] for j in before]
                            for transforms, values in samples]).transpose(0, 2, 1) * 0.01
        actual = np.array([after[j] for j in before])
        assert actual.min() >= 0. and abs(actual.sum()-1.) < 1e-12
        expected = solve(columns, old, request["regularization_m"])
        maximum = max(maximum, float(np.max(np.abs(expected-actual))))
    assert maximum < 1e-8
    print("Checked", len(rows), "weight rows. Largest absolute difference", maximum)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
