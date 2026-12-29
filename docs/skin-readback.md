# Audit an existing linear skin

Use `rig verify-skin` for **one measured world-space pose**. The call
keeps the authored bind and the observations separate. It neither proposes
a skeleton nor tests whether a skeleton is inside a mesh. Use [rig bind](rig-bind.md)
for the separate convex containment and weight experiment. Use
[rig fit-skin](pose-fit.md) to compare proposed weights on a copy.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- rig verify-skin examples/rig/verify-skin.json
```

The Rust entry point is `dcc_compute_mesh::rig::verify::verify_skin`.
The MCP tool is `compute_rig_ops__verify_skin`. Use the same
[fixture](../examples/rig/verify-skin.json) with the
[C++, Node or Python client](../bindings/README.md). The JSON ABI and MCP
frame limits can cap large batches below the kernel limits.

## Input and interpretation

- Supply a revision, object ID, pose ID, nonnegative time in seconds and
  one shared world frame. The input unit applies to points and all
  translations. The tolerance and fields ending in `_m` are in metres.
- Supply 1–256 joints with one root and each parent before its children.
  The 3×4 matrices are row-major affine transforms on column vectors.
  The last column holds translation. The bind and measured pose map
  joint-local coordinates into world coordinates. Inverse binds go back.
  Posed joints, weights and measured vertices match by exact ID.
- Rotations must be proper and rigid within 1e-5 on row lengths, first
  two rows' dot product and cross-product consistency. Both bind round
  trips must agree on the origin and three unit basis points within
  1e-6 m. Positions and translations are limited to ±1e6 m per component.
  Scaled, reflected, sheared or dual-quaternion skins need a different
  contract.
- Supply 1–16,384 stable, unique vertex IDs, each with 1–8 distinct
  influences in [0, 1]. Sums within 1e-6 of one are normalized for the
  calculation. The report retains the largest original sum error. A
  missing, extra or duplicate reading is an input error.

For each vertex, the kernel applies inverse bind then pose, blends in joint
order and compares against the measured position with Euclidean distance.
It also substitutes the original bind for the pose to test rest invariance.
The same point evaluator runs in [skin-aware decimation](asset-lod.md).
The report includes predicted positions, residuals by ID, pose RMS, nearest-rank
P95 and the largest pose error (first ID in lexical order on ties).
A rest or pose error **above** tolerance counts the vertex once. A measured
failure returns a successful computation with `within_tolerance: false`.
The quarter-turn fixture maps the 50/50 fold to (1, 0.1, 0.1) m. Tests also
cover a single outlier in 20, a bad rest transform, a reflected pose and
reordered IDs.

## Independent Blender readback

Use the two unmodified binary glTF files from KhronosGroup's
[glTF Sample Assets at the measured revision](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/6927e3f720516e33929f0361d564a2c075f4b3d2).
Place `Fox.glb` and `CesiumMan.glb` directly in a private input directory.
The [study script](../examples/blender/skin_readback.py) checks the exact
bytes before importing, creates a fresh directory, and never writes into
the source files.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/skin_readback.py -- LIBRARY INPUT_DIRECTORY NEW_OUTPUT_DIRECTORY
```

Blender 5.2.3 imported with vertex merging disabled. IDs are Blender
vertex indices from that import and actual bone names. The test assumes
the unchanged vertex ordering of a single Armature modifier. It checks
the editable bind, vertex groups and action after save and reopen, then
reads the evaluated mesh at rest and at every integer frame of the active
action. One Fox source unit is treated as 0.01 m to normalize this test.
One Cesium Man unit is treated as 1 m. These choices do not infer physical
size. A 2 mm change to the readback of vertex 0 alone produced exactly one
failure in each model at a 1 µm tolerance.

| Sample | Vertices / joints | Action frames | Rest max µm | Worst frame P95 µm | Pose max µm | Max sum error | P50 / P95 ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Fox | 1,728 / 24 | Survey 0–82 | 0.108 | 0.107 | 0.195 | 5.96e-8 | 34.46 / 59.79 |
| Cesium Man | 3,273 / 19 | Anim_0 1–48 | 0.123 | 0.239 | 0.383 | 8.94e-8 | 75.44 / 107.39 |

Two fresh Windows x64 runs returned identical per-frame reports. Timings
above are from the second release run and include Python JSON conversion
and the native call. The process peak working set was 296,665,088 bytes
for Blender plus the study. This test checks agreement with existing
linear skinning. It does not assess the artistic quality of the source
weights or the relative quality of the two weight generators.

### Credits

- [Fox](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/Fox)
  model by PixelMannen (2014), [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
  Rig and animation by tomkranis (2014), glTF conversion by @AsoboStudio
  and @scurest (2017), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Cesium Man](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/CesiumMan)
  by Cesium (2017), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The license excludes trademarks. The repository contains no sample meshes,
  textures, animation files or saved scenes.
