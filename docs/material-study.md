# Fixed-light material controls

The [background Blender study](../examples/blender/material_study.py) uses the
[texture client](material-pixels.md) on a new two-metre plate. Supply an
absolute path to a library built with the `texture` feature and a new output
directory. The script refuses to run against an open user scene.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/material_study.py -- LIBRARY NEW_OUTPUT_DIRECTORY
```

Only the height amplitude changes between each pair. Stone goes from 18 to
60 mm on one 2 m repeat. Brushed goes from 0.5 to 1.5 mm on 0.25 m repeats
(eight per axis). Both use 128² RGB8 maps. The client converts the tangent
normal to +Y and stores it as data. Base color uses sRGB. Roughness and
authored metallic use data textures. Geometry stays fixed. The script
checks that the color, roughness, metallic and AO fields stay identical.

Four saved scenes contain the editable recipe and payload digest separately.
After reopening each one, the script reruns the recipe and compares **every
bound texel** with the float output within half a byte plus 1e-6. It also
checks the input links, packed maps, UV repeat, camera distance and lamp powers.

## Cycles observations

Blender 5.2.3, CPU, 24 samples, seed 1744, three fixed area lights, fixed
52 mm lens, 576 × 384 full-frame scene-linear RGB in 32-bit EXRs. P95 is
the 95th percentile of absolute channel differences. A changed pixel has a
maximum absolute channel difference above 0.02. The measurements include
the background and highlights above one. Two fresh runs produced identical
measurement files on this host.

| Recipe | Camera distance (m) | RGB RMSE | P95 | Changed pixels |
| --- | ---: | ---: | ---: | ---: |
| Stone | 2 | 0.088975 | 0.212488 | 158,625 |
| Stone | 4.25 | 0.069483 | 0.167615 | 87,507 |
| Stone | 7 | 0.040670 | 0.073694 | 32,857 |
| Brushed | 2 | 0.751551 | 1.096139 | 61,335 |
| Brushed | 4.25 | 0.433739 | 0.171155 | 28,228 |
| Brushed | 7 | 0.155491 | 0.009461 | 8,723 |

These differences measure sensitivity to an edit under one camera and
lighting setup. They do not rank realism. A smaller plate footprint at
longer distance changes the share of background pixels. Sampling noise
and specular responses can contribute to the differences.

## Unreal Engine 5.3 control

This optional adapter runs three unattended Python commandlets in a
new, disposable project. Supply a release library with `texture` enabled.
The [project generator](../examples/unreal/material_maps.py) uses Pillow
to write and decode the nine 128 × 128 RGB8 maps. It flips the Y component
of +Y tangent normals once for Unreal. The engine reads the maps and does
not need Pillow, a Rust toolchain or an embedded compute library.

Set the following PowerShell variables for a Windows machine with an
Unreal Editor installation. Point `$work` at a fresh directory and
`$library` at the selected native library. Use absolute paths.

```powershell
$editor = $env:UE_EDITOR_CMD
$work = $env:NEW_MATERIAL_DIRECTORY
$library = $env:DCC_COMPUTE_LIBRARY
$examples = (Resolve-Path examples/unreal).Path
python "$examples/material_maps.py" $library $work
if ($LASTEXITCODE) { throw "Map generation failed" }
$base = @("$work/MaterialFixture.uproject", "-run=pythonscript", "-noP4", "-unattended",
          "-nosplash", "-NoSound", "-stdout", "-nopause", "-NoLiveCoding")
& $editor @base "-script=$examples/import_materials.py" -NullRHI -NoShaderCompile
if ($LASTEXITCODE) { throw "Import failed" }
$measure = @("-script=$examples/measure_materials.py", "-AllowCommandletRendering",
             "-RenderOffscreen", "-d3d11", "-sm5", "-NoTextureStreaming",
             "-ini:Engine:[ConsoleVariables]:Editor.AsyncTextureCompilation=0",
             "-ini:Engine:[DevOptions.Shaders]:bAllowAsynchronousShaderCompiling=False")
foreach ($stage in "baseline", "reopened") {
    & $editor @base @measure
    if ($LASTEXITCODE) { throw "$stage capture failed" }
}
```

The [importer](../examples/unreal/import_materials.py) refuses an existing
study directory. It creates four graphs, shares unchanged data maps between
a pair and saves recipes and payload digests separately. The
[role check](../examples/unreal/material_roles.py) verifies each linked
texture, output pin, sampler, compression and color space. Only base color
is sRGB. Brushed uses an explicit metallic texture. Stone does not.

The [measurement commandlet](../examples/unreal/measure_materials.py)
loads these assets with a rendering device, builds a level with three point
lights and five sample plates, and saves it. For each camera, only the
selected plate is visible. The plate moves to a common position for
measurement and returns to its assigned slot. The camera uses a horizontal
field of view equivalent to a 52 mm lens on a 36 mm sensor. Raw HDR scene
color, world normals and base color are read from 384 × 256 half-float
targets. A repeat of the first plate controls for capture drift. The second
run loads the saved level and checks all 45 buffer digests and measurements
against `baseline.json` before writing `reopened.json`.

Observed on Windows x64, D3D11 SM5, with the same amplitude edits as the
Cycles study. All six pairs changed the normal and beauty passes and kept
base color identical. Reopening in a new process reproduced all 45 digests.
P95 uses nearest rank here. The change threshold is still 0.02.

| Recipe | Distance (m) | RGB RMSE | P95 | Changed pixels |
| --- | ---: | ---: | ---: | ---: |
| Stone | 2 | 0.026225 | 0.063232 | 24,780 |
| Stone | 4.25 | 0.022904 | 0.051758 | 15,251 |
| Stone | 7 | 0.013413 | 0.020020 | 5,444 |
| Brushed | 2 | 0.099984 | 0.078125 | 12,223 |
| Brushed | 4.25 | 0.177888 | 0.014526 | 4,315 |
| Brushed | 7 | 0.008681 | 0.000641 | 636 |

An earlier capture made before texture compilation finished gave identical
normals even though every texture name and link was correct. That capture
failed the control. The commandlet now drains pending asset compilation,
uses synchronous textures and checks the actual render buffers. The two
hosts use different lights and rendering models. Compare edits within each
host. There is no cross-renderer equality or cross-GPU digest guarantee.
