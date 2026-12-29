"""Shared texture and pin definitions for the optional UE 5.3 study."""
import json
from pathlib import Path

import unreal as ue

DEST = "/Game/ComputeStudy"
LEVEL = DEST + "/Lighting"
PRESETS = ("StoneBefore", "StoneAfter", "BrushBefore", "BrushAfter")
assets = ue.EditorAssetLibrary
edit = ue.MaterialEditingLibrary
prop = ue.MaterialProperty
sampler = ue.MaterialSamplerType
compression = ue.TextureCompressionSettings
SAMPLERS = {"color": sampler.SAMPLERTYPE_COLOR, "mask": sampler.SAMPLERTYPE_MASKS,
            "normal": sampler.SAMPLERTYPE_NORMAL}
COMPRESSION = {"color": compression.TC_DEFAULT, "mask": compression.TC_MASKS,
               "normal": compression.TC_NORMALMAP}


def project():
    command = ue.SystemLibrary.get_command_line().lower()
    root = Path(ue.Paths.convert_relative_path_to_full(ue.Paths.project_dir()))
    if ("-run=pythonscript" not in command or "-unattended" not in command
            or not (root / "MaterialFixture.uproject").is_file()):
        raise RuntimeError("Expected an unattended MaterialFixture Python commandlet")
    data = json.loads((root / "Maps" / "recipes.json").read_text(encoding="utf-8"))
    if set(data) != set(PRESETS):
        raise ValueError("Unknown preset pair")
    return root, data


def bindings(mode):
    family = mode[:5]
    stage = mode[5:]
    prefix = "T_" + family
    yield prefix + "Color", "color", prop.MP_BASE_COLOR, "RGB"
    yield prefix + "Rough", "mask", prop.MP_ROUGHNESS, "R"
    if family == "Brush":
        yield prefix + "Metal", "mask", prop.MP_METALLIC, "R"
    yield prefix + "Normal" + stage, "normal", prop.MP_NORMAL, "RGB"


def verify(mode, recipe):
    mat = assets.load_asset(DEST + "/M_" + mode)
    assert json.loads(assets.get_metadata_tag(mat, "Compute.Recipe")) == recipe["recipe"]
    assert assets.get_metadata_tag(mat, "Compute.Payload") == recipe["digest"]
    for name, kind, role, pin in bindings(mode):
        node = edit.get_material_property_input_node(mat, role)
        assert str(edit.get_material_property_input_node_output_name(mat, role)) == pin
        tex = node.get_editor_property("texture")
        assert tex.get_path_name() == DEST + "/" + name + "." + name
        assert tex.get_editor_property("srgb") == (kind == "color")
        assert tex.get_editor_property("compression_settings") == COMPRESSION[kind]
        assert node.get_editor_property("sampler_type") == SAMPLERS[kind]
        if kind == "normal":
            assert not tex.get_editor_property("flip_green_channel")
    return mat
