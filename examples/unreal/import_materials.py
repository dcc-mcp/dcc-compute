"""Run once as a Python commandlet in the freshly generated project."""
import json
from pathlib import Path
import sys

import unreal as ue

sys.path.insert(0, str(Path(__file__).resolve().parent))
from material_roles import DEST, PRESETS, COMPRESSION, SAMPLERS, assets, bindings, edit, project, verify


def load_map(tools, source, name, kind):
    task = ue.AssetImportTask()
    task.set_editor_property("automated", True)
    task.set_editor_property("destination_path", DEST)
    task.set_editor_property("filename", str(source / (name + ".png")))
    task.set_editor_property("replace_existing", False)
    task.set_editor_property("save", True)
    tools.import_asset_tasks([task])
    texture = assets.load_asset(DEST + "/" + name)
    texture.set_editor_property("compression_settings", COMPRESSION[kind])
    texture.set_editor_property("srgb", kind == "color")
    if kind == "normal":
        texture.set_editor_property("flip_green_channel", False)
    assert assets.save_loaded_asset(texture, False)
    return texture


def make():
    root, recipes = project()
    if (root / "Content" / "ComputeStudy").exists() or assets.does_directory_exist(DEST):
        raise FileExistsError("Use a fresh project. The study never replaces authored assets.")
    tools = ue.AssetToolsHelpers.get_asset_tools()
    textures = {}
    for mode in PRESETS:
        receipt = recipes[mode]
        material = tools.create_asset("M_" + mode, DEST, ue.Material, ue.MaterialFactoryNew())
        coords = edit.create_material_expression(material, ue.MaterialExpressionTextureCoordinate, -1050, 0)
        size = receipt["recipe"]["physical_size_m"]
        coords.set_editor_property("u_tiling", 2.0 / size[0])
        coords.set_editor_property("v_tiling", 2.0 / size[1])
        for i, (name, kind, role, pin) in enumerate(bindings(mode)):
            if name not in textures:
                textures[name] = load_map(tools, root / "Maps", name, kind)
            node = edit.create_material_expression(material, ue.MaterialExpressionTextureSample,
                                                   -560, -245+i*315)
            node.set_editor_property("texture", textures[name])
            node.set_editor_property("sampler_type", SAMPLERS[kind])
            assert edit.connect_material_expressions(coords, "", node, "UVs")
            assert edit.connect_material_property(node, pin, role)
        assets.set_metadata_tag(material, "Compute.Recipe", json.dumps(receipt["recipe"]))
        assets.set_metadata_tag(material, "Compute.Payload", receipt["digest"])
        edit.recompile_material(material)
        assert assets.save_loaded_asset(material, False)
        verify(mode, receipt)
    print("Imported four editable materials and nine role-checked maps")


make()
