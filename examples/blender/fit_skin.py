"""Fit only inserted Fox weights. Validate against frames excluded from fitting."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skin_readback as host
import transfer_skin as transfer

TRAIN = (0, 14, 28, 42, 56, 70, 82)
TEST = (7, 21, 35, 49, 63, 77)


def targets(scene, rig, src, original, mapping, frame):
    obs = host.observe(scene, rig, src, original, frame, "Survey-" + str(frame))
    positions = np.array([v["position"] for v in obs["observed"]])
    points = []
    for idx, triangle in mapping:
        vertices = src.data.polygons[triangle].vertices
        xyz = transfer.blend(positions[list(vertices)])
        points.append(dict(id=str(idx), position=xyz.tolist()))
    return dict(pose_id=obs["pose_id"], time_s=obs["time_s"],
                posed_joints=obs["posed_joints"], observed=points)


def apply_copy(obj, report):
    fitted = obj.copy()
    fitted.data = obj.data.copy()
    bpy.context.collection.objects.link(fitted)
    fitted.name = "Fitted samples"
    for row in report["rows"]:
        if not row["proposal"]:
            continue
        index = int(row["vertex_id"])
        for entry in row["proposal"]:
            fitted.vertex_groups[entry["joint_id"]].add([index], entry["weight"], "REPLACE")
    return fitted


def errors(sdk, scene, rig, src, objects, mapping, revision, frames):
    base = host.rest_request(rig, src, "centimeters", revision)
    rests = [host.rest_request(rig, obj, "centimeters", revision) for obj in objects]
    results = [[], []]
    for frame in frames:
        target = targets(scene, rig, src, base, mapping, frame)
        for i, (obj, rest) in enumerate(zip(objects, rests, strict=True)):
            sample = host.observe(scene, rig, obj, rest, frame, target["pose_id"])
            host.verify(sdk, sample)
            for ref in target["observed"]:
                actual = sample["observed"][int(ref["id"])]
                assert actual["id"] == ref["id"]
                delta = np.asarray(ref["position"]) - actual["position"]
                results[i].append(float(np.linalg.norm(delta)) * 0.01)
    output = []
    for values in results:
        output.append(dict(rms_m=float(np.sqrt(np.mean(np.square(values)))),
                           p95_m=float(np.percentile(values, 95)), max_m=max(values)))
    return output


def run(library, source, destination):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a clean, dedicated background process")
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    sdk = host.Compute(library)
    transfer.study(library, source, dest / "transfer")
    scene = bpy.context.scene
    rig, src, obj = (bpy.data.objects[k] for k in ("root", "fox", transfer.DUPLICATE))
    scene.frame_set(0)
    revision = obj["revision"]
    assert revision == host.SAMPLES["Fox"][0]
    mapping = sorted((int(k), int(v.removeprefix("insert-")))
                     for k, v in json.loads(obj["source_ids"]).items())
    rest = host.rest_request(rig, obj, "centimeters", revision)
    original = host.rest_request(rig, src, "centimeters", revision)
    request = dict(schema_version=1, revision=revision, object_id=obj.name, unit="centimeters",
                   joints=rest["joints"], vertices=[rest["vertices"][i] for i, _ in mapping],
                   training=[targets(scene, rig, src, original, mapping, f) for f in TRAIN],
                   locked_vertex_ids=[], regularization_m=0.001, gap_tolerance_m2=1e-12)
    response = sdk.invoke("rig", "fit-skin", request)
    if not response["ok"]:
        raise ValueError(response["message"])
    report = response["report"]
    assert not report["unresolved"] and len(report["rows"]) == len(mapping)
    assert not set(TEST).intersection(TRAIN)
    # No held-out observations are passed to the fitter.
    scene.frame_set(0)
    fitted = apply_copy(obj, report)
    assert fitted.modifiers[0].object == rig
    names = tuple(o.name for o in (rig, src, obj, fitted))
    expected = host.rest_request(rig, fitted, "centimeters", revision)
    assert expected["vertices"][:1728] == rest["vertices"][:1728]
    assert all(v["position"] == w["position"] for v, w in
               zip(expected["vertices"], rest["vertices"], strict=True))
    path = dest / "fitted.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    rig, src, obj, fitted = [bpy.data.objects[k] for k in names]
    for mesh, data in [(src, original), (obj, rest), (fitted, expected)]:
        assert host.rest_request(rig, mesh, "centimeters", revision) == data
    metrics = dict(training=errors(sdk, scene, rig, src, (obj, fitted), mapping, revision, TRAIN),
                   holdout=errors(sdk, scene, rig, src, (obj, fitted), mapping, revision, TEST))
    for actual, label in zip(metrics["training"], ("original", "fitted"), strict=True):
        assert abs(actual["rms_m"] - report[label]["rms_m"]) < 1e-6
    print(json.dumps(metrics))
    for name, data in (("measurements", metrics), ("fit", report), ("input", request)):
        (dest / (name + ".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run(*sys.argv[sys.argv.index("--")+1:])
