"""Fixed split. The selected edit is frozen before any held-out view is read."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute
from linemod import read_model, read_view, evaluate, compare, triangles


def study(sdk, root):
    development = [62, 1153]
    held_out = [889, 1169]
    points, faces = read_model(root / "models_eval/obj_000012.ply")
    cache = {i: read_view(root, i) for i in development}
    initial = 1.2
    trials = []
    for k in range(78, 95):
        edit = k / 100
        tri = triangles(points, faces, initial * edit)
        scores = [evaluate(sdk, cache[n], tri)[0]["geometry_iou"] for n in development]
        trials.append(dict(multiplier=edit, score=sum(scores) / len(scores)))
    best = max(trials, key=lambda row: row["score"])["multiplier"]
    original = triangles(points, faces, initial)
    corrected = triangles(points, faces, initial * best)
    result = dict(development=development, held_out=held_out,
                  vertices=len(points), faces=len(faces), initial_scale=initial,
                  edit_multiplier=best, trials=trials, views={})
    for n in development + held_out:
        view = read_view(root, n)
        before = evaluate(sdk, view, original)
        after = evaluate(sdk, view, corrected)
        result["views"][str(n)] = compare(view, before, after)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(Compute(args.library), args.dataset), indent=2, allow_nan=False))
