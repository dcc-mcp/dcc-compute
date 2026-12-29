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
