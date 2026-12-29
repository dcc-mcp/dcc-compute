"""Generate a new, disposable UE material project from the texture SDK."""
import json
from pathlib import Path
import sys

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bindings" / "python"))
from dcc_compute import Compute

SIDE = 128
CONTROLS = {
    "Stone": ("stone_joint_v1", 0.018, 0.060),
    "Brush": ("brushed_finish_v1", 0.0005, 0.0015),
}


def maps(sdk, preset, height):
    recipe = sdk.invoke("texture", "preset", {"preset": preset})["report"]
    recipe["height_amplitude_m"] = height
    bake = dict(recipe=recipe, width=SIDE, height=SIDE, tile_size=32, reverse_tile_order=False)
    request = dict(schema_version=1, revision="material-control-v1", bake=bake)
    data = sdk.invoke("texture", "pixels", request)["report"]["data"]
    if recipe["normal_convention"] != "open_gl_plus_y":
        raise ValueError("This fixture expects +Y source normals")
    channels = {
        "Color": data["base_color"],
        "Rough": [[r]*3 for r in data["roughness"]],
        "Normal": [[0.5+0.5*x, 0.5-0.5*y, 0.5+0.5*z] for x, y, z in data["normals"]],
    }
    if data.get("metallic") is not None:
        channels["Metal"] = [[m]*3 for m in data["metallic"]]
    receipt = dict(recipe=recipe, digest=data["report"]["payload_digest"])
    return channels, receipt


def prepare(library, folder):
    sdk = Compute(library)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    inputs = folder / "Maps"
    inputs.mkdir()
    (folder / "Content").mkdir()
    receipts = {}
    for key, (preset, start, edit) in CONTROLS.items():
        originals = {}
        for stage, height in [("Before", start), ("After", edit)]:
            channels, receipt = maps(sdk, preset, height)
            receipts[key + stage] = receipt
            for role, values in channels.items():
                raw = bytes(round(255 * max(0., min(1., x))) for row in values for x in row)
                normal = role == "Normal"
                if stage == "Before":
                    originals[role] = raw
                elif (raw != originals[role]) != normal:
                    raise ValueError("Only the normal map should change")
                if stage == "After" and not normal:
                    continue
                name = "T_" + key + role + (stage if normal else "")
                path = inputs / (name + ".png")
                Image.frombytes("RGB", (SIDE, SIDE), raw).save(path)
                with Image.open(path) as decoded:
                    assert decoded.tobytes() == raw
    (inputs / "recipes.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    plugins = [dict(Name=p, Enabled=True) for p in ("PythonScriptPlugin", "EditorScriptingUtilities")]
    project = dict(FileVersion=3, EngineAssociation="5.3", Plugins=plugins)
    (folder / "MaterialFixture.uproject").write_text(json.dumps(project, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare(*sys.argv[1:])
