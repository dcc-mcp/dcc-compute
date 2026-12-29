# Calibrated multiview width experiment

The [LINEMOD dataset](https://bop.felk.cvut.cz/datasets/#LM) by
Hinterstoisser et al. (ACCV 2012) is available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiment
uses [BOP LM at a fixed revision](https://huggingface.co/datasets/bop-benchmark/lm/tree/750b2f78ed1093f789086b17ab43fe8517d51aed).
It reads photographs, masks, depth maps, camera intrinsics, object poses
and the evaluation mesh for object 12. The study crops a measurement
window, changes mesh width and computes diagnostic masks. The repository
contains the [reader](../examples/mesh/linemod.py) and
[experiment](../examples/mesh/linemod_study.py). Obtain the licensed
data separately. No host SDK or network access is required at runtime.

## Inputs and reproduction

Use the `lm_models.zip` and `lm_test_bop19.zip` archives at the revision
above. Extract the following files to a data directory outside the
checkout. Frame numbers are zero-padded to six digits. Use 62, 1153, 889
and 1169. The dataset's original directory structure is required.

- `models_eval/obj_000012.ply` with 6,910 vertices and 13,828 triangles.
- `test/000012/scene_camera.json` and `test/000012/scene_gt.json`.
- For each frame, `rgb/FRAME.png`, `depth/FRAME.png`,
  `mask/FRAME_000000.png` and `mask_visib/FRAME_000000.png` under
  `test/000012/`.

Compile a mesh library as described in [deployment](deploy.md).
The optional example was run with Python 3.12.16, NumPy 2.6.0 and Pillow
13.0.0. Those dependencies stay outside the kernel and the language clients.

```sh
vx uv run --no-project --python 3.12 --with numpy==2.6.0 --with pillow==13.0.0 examples/mesh/linemod_study.py LIBRARY LM_DIRECTORY
```

## Method

Start with a controlled 20% local X enlargement. For frames 62 and 1153,
try multipliers from 0.78 through 0.94 in increments of 0.01 and maximize
mean silhouette IoU. Freeze the result before loading held-out frames 889
and 1169. The chosen multiplier was 0.84. The corrected X extent is 100.8%
of the original model. This tests recovery of a known perturbation with
fixed calibration. It cannot recover arbitrary geometry from photographs.

Use the supplied object-to-camera rotation and translation to solve for the
camera center in the mesh's millimetre frame. Convert the vertical axis to
the SDK convention. Offset OpenCV integer pixel centers by half a pixel.
Keep a fixed 32 px margin around each annotated mask, reject clipped
projections and round vertex coordinates to 0.0001 mm for transport.
Zero-based PLY face rows become the source IDs.

The BOP masks are model-based annotations. Treat silhouette overlap as a
consistency test against them. RGB frames provide visual context. The second
measurement compares predicted and observed sensor depths where **both**
shapes are projected, the object is marked visible and a positive sensor
depth exists. Exclude hidden mask pixels from both comparisons. Retain the
same sensor support before and after each edit. Invalid depth, calibration
uncertainty and visible model differences can still affect residuals.

## Observed results

| View | Split | IoU before → after | Contour P95 px before → after | Common depth pixels | Median absolute depth mm before → after |
| --- | --- | ---: | ---: | ---: | ---: |
| 62 | Fit | 0.8706 → 0.9814 | 7.00 → 1.00 | 8,316 | 1.873 → 1.309 |
| 1153 | Fit | 0.8610 → 0.9465 | 4.12 → 1.00 | 2,320 | 5.873 → 5.430 |
| 889 | Held out | 0.8500 → 0.9580 | 4.00 → 1.00 | 2,267 | 7.134 → 5.696 |
| 1169 | Held out | 0.8715 → 0.9549 | 3.61 → 1.00 | 2,635 | 5.282 → 3.847 |

Contour P95 is the larger of the two directed P95 distances. The two
held-out views retained 81 and 77 unknown pixels respectively. Their
post-edit absolute depth P95 values remained 24.64 and 37.86 mm. On view
1169 missing pixels increased from 29 to 54 even as extra pixels dropped
from 365 to 71. Aggregate improvement cannot establish accuracy in every
local region.

The held-out requests matched across native ABI, CLI and MCP. A Windows
x64 release run on corrected frame 889 with 30 calls after warm-up
measured P50 101.849 ms, P95 151.788 ms and peak process working set
84,013,056 bytes, including Python conversion. The experiment excludes
file decoding from these timings. A Blender 5.2 readback checked the
editable X scale, original vertices, face indices, both photograph digests
and the stored masks after save and reopen. No dataset files or recordings
are committed.
