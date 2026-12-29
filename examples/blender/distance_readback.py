"""Run the same installed folded-strip node as the Maya cluster control."""
import json
from pathlib import Path
import sys

import bpy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "interop"))
sys.path.insert(0, str(ROOT / "examples" / "blender"))
import fold_control as study_data
import distance_group as group


def snapshot(src, spec, radius):
    graph = bpy.context.evaluated_depsgraph_get()
    return group.snapshot(src, graph, spec["revision"], spec["sources"], radius)


def study(directory, output):
    if not bpy.app.background or bpy.data.filepath or bpy.data.is_dirty:
        raise RuntimeError("Use a clean factory startup background instance")
    node, spec = study_data.backend(directory)
    dest = Path(output).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    src = group.fixture_object(spec, scene.collection)
    bpy.context.view_layer.update()
    initial = snapshot(src, spec, study_data.RADII[0])
    out, _ = group.create_output(node, initial, scene.collection)
    out.location.x = 3.1
    rows = []
    for stage, radius in zip(("initial", "edited"), study_data.RADII):
        args = snapshot(src, spec, radius)
        group.refresh(node, args, out)
        group.set_height(out, study_data.HEIGHTS[0])
        bpy.context.view_layer.update()
        names = src.name, out.name
        file = dest / ("fold-" + stage + ".blend")
        bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
        bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False, use_scripts=False)
        src, out = [bpy.data.objects[n] for n in names]
        assert src.data != out.data and not src.modifiers
        assert snapshot(src, spec, radius) == args
        assert out["cache_key"] == node.cache_key(args)
        assert json.loads(src["point_ids"]) == json.loads(out["point_ids"])
        assert json.loads(src["face_ids"]) == json.loads(out["face_ids"])
        report = node.compute(args)
        for height in study_data.HEIGHTS:
            group.set_height(out, height)
            bpy.context.view_layer.update()
            native = out.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            indices = native.attributes[group.INDEX]
            assert [p.value for p in indices.data] == list(range(len(native.vertices)))
            assigned = [w.value for w in native.attributes[group.WEIGHT].data]
            evaluated = [tuple(v.co) for v in native.vertices]
            rows.append(study_data.check(args, report, height, assigned, evaluated))
    assert rows[0]["weighted"] < rows[-1]["weighted"]
    assert snapshot(src, spec, study_data.RADII[0]) == initial
    before = out["cache_key"]
    try:
        group.refresh(node, dict(initial, revision="stale"), out)
    except ValueError as reason:
        assert "Source changed" in str(reason)
    else:
        raise AssertionError("Accepted a stale distance request")
    assert out["cache_key"] == before
    (dest / "readback.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Geometry Nodes readback", len(rows), max(row["max_error_m"] for row in rows))


if __name__ == "__main__":
    study(*sys.argv[sys.argv.index("--")+1:])
