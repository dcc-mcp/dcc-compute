"""Measure and then independently reopen the generated UE 5.3 project."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

import unreal as ue

sys.path.insert(0, str(Path(__file__).resolve().parent))
from material_roles import LEVEL, PRESETS, assets, project, verify

MODES = PRESETS + ("Control",)
PASSES = {
    "beauty": ue.SceneCaptureSource.SCS_SCENE_COLOR_HDR,
    "normal": ue.SceneCaptureSource.SCS_NORMAL,
    "color": ue.SceneCaptureSource.SCS_BASE_COLOR,
}
DISTANCES = (200, 425, 700)
LIGHTS = [((-250, -180, 125), 40.), ((100, 280, 165), 23.), ((260, -100, 260), 18.)]
ORIGIN = ue.Vector(0, 0, 0)


def sync(world):
    for cmd in ("Editor.AsyncTextureCompilationFinishAll", "Editor.AsyncAssetCompilationFinishAll",
                "Editor.AsyncTextureCompilation 0", "r.TextureStreaming 0"):
        ue.SystemLibrary.execute_console_command(world, cmd)
    if ue.SystemLibrary.get_console_variable_int_value("Editor.AsyncTextureCompilation") != 0:
        raise RuntimeError("Synchronous textures required for this comparison")


def look(point):
    return ue.MathLibrary.find_look_at_rotation(point, ORIGIN)


def position(distance):
    length = math.sqrt(0.62**2 + 1.53**2 + 1.76**2)
    return ue.Vector(0.62*distance/length, -1.53*distance/length, 1.76*distance/length)


def create_actors(actors, materials):
    plane = assets.load_asset("/Engine/BasicShapes/Plane")
    for index, mode in enumerate(MODES):
        obj = actors.spawn_actor_from_class(ue.StaticMeshActor, ORIGIN)
        obj.set_actor_label("Plate_" + mode)
        c = obj.static_mesh_component
        c.set_mobility(ue.ComponentMobility.MOVABLE)
        c.set_material(0, materials[mode])
        c.set_static_mesh(plane)
        c.set_cast_shadow(False)
        obj.set_actor_scale3d(ue.Vector(2, 2, 1))
        obj.set_actor_location(ue.Vector((index-2)*240, 0, 0), False, True)
        point = position(DISTANCES[1])
        cam = actors.spawn_actor_from_class(ue.SceneCapture2D, point, look(point))
        cam.set_actor_label("View_" + mode)
        component = cam.get_component_by_class(ue.SceneCaptureComponent2D)
        component.set_editor_property("capture_every_frame", False)
        component.set_editor_property("capture_on_movement", False)
        component.set_editor_property("fov_angle", math.degrees(2*math.atan(36/104)))
    for index, (coords, power) in enumerate(LIGHTS):
        pt = ue.Vector(*coords)
        obj = actors.spawn_actor_from_class(ue.PointLight, pt, look(pt))
        obj.set_actor_label("Light_" + str(index))
        light = obj.get_component_by_class(ue.PointLightComponent)
        light.set_mobility(ue.ComponentMobility.MOVABLE)
        light.set_intensity(power)
        light.set_attenuation_radius(1600.)


def capture(world, obj, camera):
    component = camera.get_component_by_class(ue.SceneCaptureComponent2D)
    assert abs(component.get_editor_property("fov_angle") - math.degrees(2*math.atan(36/104))) < 1e-4
    component.set_editor_property("primitive_render_mode",
                                  ue.SceneCapturePrimitiveRenderMode.PRM_USE_SHOW_ONLY_LIST)
    component.clear_show_only_components()
    component.show_only_component(obj.static_mesh_component)
    target = ue.RenderingLibrary.create_render_target2d(
        world, 384, 256, ue.TextureRenderTargetFormat.RTF_RGBA16F)
    component.set_editor_property("texture_target", target)
    frames = {}
    for distance in DISTANCES:
        pt = position(distance)
        camera.set_actor_location_and_rotation(pt, look(pt), False, True)
        for name, channel in PASSES.items():
            component.set_editor_property("capture_source", channel)
            component.capture_scene()
            pixels = ue.RenderingLibrary.read_render_target_raw(world, target, False)
            if isinstance(pixels, tuple):
                pixels = pixels[-1]
            assert len(pixels) == 384 * 256
            payload = array("f", (v for p in pixels for v in (p.r, p.g, p.b)))
            assert all(math.isfinite(x) for x in payload)
            frames[distance, name] = payload
    component.set_editor_property("texture_target", None)
    return frames


def measure(world, actors, materials):
    by_label = {a.get_actor_label(): a for a in actors.get_all_level_actors()}
    for index, (coords, power) in enumerate(LIGHTS):
        light = by_label["Light_" + str(index)]
        assert (light.get_actor_location()-ue.Vector(*coords)).length() < 1e-4
        prop = light.get_component_by_class(ue.PointLightComponent)
        assert abs(prop.get_editor_property("intensity")-power) < 1e-4
    results = {}
    for i, mode in enumerate(MODES):
        obj = by_label["Plate_" + mode]
        pre = ue.Vector((i-2)*240, 0, 0)
        assert (obj.get_actor_location()-pre).length() < 1e-4
        assert (obj.get_actor_scale3d()-ue.Vector(2, 2, 1)).length() < 1e-5
        assert obj.static_mesh_component.get_material(0) == materials[mode]
        assert obj.static_mesh_component.get_editor_property("static_mesh").get_name() == "Plane"
        obj.set_actor_location(ORIGIN, False, True)
        results[mode] = capture(world, obj, by_label["View_" + mode])
        obj.set_actor_location(pre, False, True)
    return results


def compare(frames):
    hashes = {f"{key}-{d}-{p}": hashlib.sha256(a.tobytes()).hexdigest()
              for key, group in frames.items() for (d, p), a in group.items()}
    for distance in DISTANCES:
        for name in PASSES:
            assert hashes[f"StoneBefore-{distance}-{name}"] == hashes[f"Control-{distance}-{name}"]
    observations = {}
    for family in ("Stone", "Brush"):
        before, after = (frames[family + stage] for stage in ("Before", "After"))
        for d in DISTANCES:
            assert before[d, "color"] == after[d, "color"]
            assert before[d, "normal"] != after[d, "normal"]
            diff = [abs(a-b) for a, b in zip(before[d, "beauty"], after[d, "beauty"])]
            changed = sum(max(diff[i:i+3]) > 0.02 for i in range(0, len(diff), 3))
            assert changed > 0
            observations[f"{family}-{d}"] = dict(
                rmse=math.sqrt(sum(x*x for x in diff)/len(diff)), changed_pixels=changed,
                p95=sorted(diff)[math.ceil(0.95*len(diff))-1])
    return dict(hashes=hashes, observations=observations)


def main():
    root, recipes = project()
    baseline = root / "baseline.json"
    reopened = root / "reopened.json"
    second_run = baseline.is_file()
    if reopened.exists() or second_run != assets.does_asset_exist(LEVEL):
        raise RuntimeError("Expected a fresh import or one completed baseline")
    editor = ue.get_editor_subsystem(ue.UnrealEditorSubsystem)
    levels = ue.get_editor_subsystem(ue.LevelEditorSubsystem)
    actors = ue.get_editor_subsystem(ue.EditorActorSubsystem)
    sync(editor.get_editor_world())
    if second_run:
        assert levels.load_level(LEVEL)
    else:
        assert levels.new_level(LEVEL)
    world = editor.get_editor_world()
    sync(world)
    materials = {mode: verify(mode, recipes[mode]) for mode in PRESETS}
    materials["Control"] = materials["StoneBefore"]
    if not second_run:
        create_actors(actors, materials)
    sync(world)
    result = compare(measure(world, actors, materials))
    if second_run:
        original = json.loads(baseline.read_text(encoding="utf-8"))
        if result != original:
            raise ValueError("The reopened render differed from the first run")
        path = reopened
    else:
        assert levels.save_current_level()
        path = baseline
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Verified 45 render buffers and six normal edits", path.name)


main()
