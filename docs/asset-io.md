# Optional Native Asset I/O (Slice 1)

This guide documents the opt-in file I/O adapter in
[`examples/interop/usd_asset_io.py`](../examples/interop/usd_asset_io.py).
It adapts OpenUSD stages into the existing versioned
`dcc-compute-mesh::decimate` contract (`surface::Surface` and optional
`skin::Skin`) without introducing another mesh schema or adding USD/FBX
dependencies to Rust kernels, transport-only CLI builds, or WASM boundaries.

## Capability & Loss-Aware Contract

| Category | Fields |
| --- | --- |
| Supported | `metersPerUnit`, rigid transforms, stable vertex/face source IDs, 1–4 named `faceVarying` UV sets, authored corner normals, orthogonal corner tangents with handedness sign, `materialBind` subsets, texture `sha256` provenance, single parent-first rigid LBS skin contract, non-mutating USD result sublayers |
| Baked / Host-retained | Shader networks (material IDs and texture `sha256` digests travel through the contract; shader graphs remain on the host stage) |
| Omitted | Host viewport display settings and unmapped prim metadata (never silently drop rig semantics) |
| Refused | Morph targets / blend shapes (`UsdSkel.BlendShape`, `skel:blendShapes`, `skel:blendShapeWeights`), non-rigid bind transforms, negative transform determinants, more than 4 UV sets, attribute meshes above 512 vertices or 512 faces, missing/invalid units, degenerate UV triangles |

## Identity / Zero-Reduction Round Trip

Run [`examples/interop/check_usd_identity.py`](../examples/interop/check_usd_identity.py)
against a release `dcc-compute` executable using an optional OpenUSD environment
(`usd-core` and `dcc-mcp-openusd==0.14.0`):

```sh
cargo build --release --locked -p dcc-compute-cli
python examples/interop/check_usd_identity.py target/release/dcc-compute.exe
```

Pass `--blender <blender-exe>` to additionally verify native USD import,
`.blend` save, and `.blend` reopen fidelity.

The synthetic fixture contains:

- Two triangles sharing one interior edge with a hard corner-normal crease.
- Two named UV sets: `UVMap` (shared index table, 4 unique entries) and
  `Lightmap` (split per-corner index table with coincident numeric values along
  the shared edge, 6 unique entries).
- Two material IDs (`mat_a`, `mat_b`) with synthetic `sha256` texture digests.
- Explicit units (`metersPerUnit = 1.0`, `upAxis = "Z"`).

### Measured Slice-1 Results

Measured on Windows x64 with `usd-core 26.11`, `dcc-mcp-openusd 0.14.0`, and
Blender `5.2.3 LTS` (zero collapses, `stop_reason = "target_reached"`):

| Metric | Value | Limit / Notes |
| --- | ---: | --- |
| Source USD size | 3,526 bytes | SHA-256 unchanged after result-layer write |
| Result sublayer size | 547 bytes | `dcc-mcp-openusd` `validate_stage`: 0 errors, 0 warnings |
| ABI 1 input payload | 1,553 bytes | Limit: 16,777,216 bytes (16 MiB) |
| ABI 1 output payload | 2,494 bytes | Limit: 67,108,864 bytes (64 MiB) |
| Decode time (USD → request) | 3.989 ms | Independent `usd-core` reader |
| Solve time (CLI process) | 553.434 ms | Cold subprocess including startup and JSON I/O |
| Write source USD time | 303.192 ms | Synthetic fixture generation + save |
| Write result layer time | 7.799 ms | Non-mutating sublayer authoring + hash check |
| Peak Python traced memory | 5,400,288 bytes | Adapter process (`tracemalloc`) |

Checks verified:

- **Corner equivalence (renumbering-independent):** 6/6 corner equivalence
  classes and 2/2 wound triangles match between fixture, independent `usd-core`
  reader, and zero-reduction solver output. Reversing vertex/face order and
  rotating corner order still pass; perturbing one normal or UV fails.
- **UV sharing topology:** `UVMap` preserves 4 unique indexed entries
  (`[0, 1, 2, 1, 3, 2]`); `Lightmap` preserves 6 split indexed entries
  (`[0, 1, 2, 3, 4, 5]`) on both source and result layer.
- **Morph refusal:** stages containing `UsdSkel.BlendShape` are explicitly
  refused with an error rather than silently dropping morph semantics.
- **Native host save/reopen:** Blender `5.2.3 LTS` imported the USD asset,
  saved and reopened a `.blend` file (86,852 bytes), and preserved both UV
  layers (`Lightmap`, `UVMap`), both material slots (`mat_a`, `mat_b`), and 6/6
  corner equivalence classes (positions, winding, hard corner normals, UVs, and
  material IDs). Blender's native USD importer does not carry custom
  `float4 primvars:tangents` through save/reopen, so tangent comparison is
  reported separately from native host readback.
- **OpenUSD validation:** `dcc-mcp-openusd 0.14.0` `validate_stage` reports
  `valid = true` on both `identity_source.usda` (0 errors, 2 warnings for
  intentionally omitted shader networks) and `identity_result_layer.usda`
  (0 errors, 0 warnings).

## Slice 2: Relocatable Dependencies & Integrity Validation

The adapter now authors unflattened, relocatable USD trees instead of absolute
sublayer paths, and exposes explicit dependency integrity validation
(`validate_usd_dependencies`) rather than treating `Usd.Stage.Open` alone as
success:

- **Relative sublayers and textures:** `write_usd_result_layer` writes a
  relative POSIX sublayer path (`./source/identity_source.usda`) and records
  `dcc_compute:writer_mode = "points_only_override"`. When `texture_files` are
  supplied to `write_usd_asset`, bytes are copied to
  `<source_dir>/textures/<file>`, their real SHA-256 digest is recorded, and a
  `UsdPreviewSurface` / `UsdUVTexture` (`@./textures/<file>@`) /
  `UsdPrimvarReader_float2` graph is authored. `materialBind` subsets are
  declared as a `partition` family when supported by OpenUSD; metadata-only
  materials (`mat_b`) remain explicitly shader-less rather than claiming full
  named shader parity.
- **Frozen real PNG fixture:**
  [`examples/interop/fixtures/relocatable/textures/grid.png`](../examples/interop/fixtures/relocatable/textures/grid.png)
  is a deterministic 2×2 RGBA PNG (75 bytes, SHA-256
  `9ccfc2abaa3984dc34c93aee16be0afa8a5e1395f25492b3df67897e6d00df10`).
- **Explicit integrity validation:** `validate_usd_dependencies` verifies
  `stage.GetCompositionErrors()` (catching broken references/payloads/sublayers),
  checks that all sublayers, authored `Sdf.AssetPath` attributes (including
  time-sampled attributes), and `dcc_compute:textures` metadata `asset_path`
  entries are relative (rejecting absolute paths and URL schemes), resolve
  inside the stage root directory, and match authored or caller-supplied SHA-256
  digests. Assets without an available digest are surfaced explicitly in
  `unverified_assets`. Duplicate destination texture filenames with distinct
  content digests are rejected by `write_usd_asset`.
- **Strict writer limitations (no disguising):** For zero-reduction/identity
  inputs (`after.faces == source_faces` and no collapses), `write_usd_result_layer`
  uses `points_only_override`. Non-zero LOD reports are supported via
  `nonzero_lod_reauthor` (see Slice 3 below), while skin weight reauthoring,
  morph target reauthoring, missing surface attributes, and unresolved remap
  entries remain explicitly refused.

### Measured Slice-2 Results

Measured on Windows x64 with `usd-core 26.11`, Blender `5.2.3 LTS`, and Maya
`2026` / MayaUSD `0.34.5` (`stop_reason = "target_reached"`, 0 collapses):

| Check / Metric | Result | Notes |
| --- | --- | --- |
| Source USD (`source/identity_source.usda`) | 4,647 bytes | SHA-256 unchanged after result-layer write |
| Result sublayer (`identity_result_layer.usda`) | 593 bytes | `subLayerPaths = [@./source/identity_source.usda@]` |
| ABI 1 input / output payload | 1,553 / 2,437 bytes | Within 16 MiB / 64 MiB limits |
| Decode / solve / write source / write result | 4.036 / 1332.896 / 604.067 / 10.126 ms | Cold CLI subprocess; peak traced Python 5,646,058 bytes |
| Fresh-process relocation (producer deleted) | PASS | 2 layers, 1 resolved texture, 0 missing/absolute/escaped/mismatched; source/result/PNG bytes unchanged |
| Negative: missing PNG | Rejected | `stage_open = true`, `passed = false`, `missing_assets = 1` |
| Negative: substituted PNG | Rejected | `stage_open = true`, `passed = false`, `digest_mismatches = 1` |
| Negative: absolute sublayer path | Rejected | `passed = false`, `absolute_dependencies = 1` |
| Negative: non-zero LOD topology change | Refused | `AssetIoError` before writing result layer |
| Blender `5.2.3 LTS` (relocated tree) | PASS | Editable property saved/reopened (`.blend` 89,306 bytes); `Lightmap`/`UVMap`, `mat_a`/`mat_b`, 6/6 corner classes (custom `float4` tangents excluded); `mat_a` linked to 2×2 PNG under consumer root with exact SHA-256 |
| Maya `2026` / MayaUSD `0.34.5` (relocated tree) | PASS | Editable property saved/reopened (`.ma` 13,689 bytes); 2 faces, `Lightmap`/`UVMap`, `AlbedoTexture` under consumer root with exact SHA-256 connected to `Surface.diffuseColor`; `mat_b` remains metadata-only (`initialShadingGroup` fallback) |

## Slice 3: Nonzero LOD Result-Layer Reauthoring

`write_usd_result_layer` now supports non-zero LOD topology reauthoring
(`writer_mode = "nonzero_lod_reauthor"`) from the existing verified
`dcc-compute-mesh::decimate` report without mutating the source USD asset or
changing the numerical decimation kernel or ABI limits:

- **Reauthored output:** overrides `points`, `faceVertexCounts`,
  `faceVertexIndices`, all named indexed `faceVarying` UV sets (preserving
  source `dcc_compute:sharing_mode`), indexed `faceVarying` corner normals and
  tangents, and `materialBind` `GeomSubset` indices (setting empty `[]` for
  retired source subsets so stale faces never leak).
- **Provenance:** records `dcc_compute:writer_mode`, `dcc_compute:revision`,
  `dcc_compute:source_revision`, `dcc_compute:source_sha256`,
  `dcc_compute:source_sublayer_rel`, `dcc_compute:stop_reason`,
  `dcc_compute:before_faces`, `dcc_compute:after_faces`,
  `dcc_compute:collapse_count`, `dcc_compute:vertex_ids`,
  `dcc_compute:face_ids`, `dcc_compute:vertex_map`, `dcc_compute:face_map`,
  `dcc_compute:uv_sets`, `dcc_compute:face_charts`,
  `dcc_compute:surface_limits`, and `dcc_compute:sampled_deviation_max_m`.
- **Fail-closed refusals:** rejects missing `attributes.fields.surface`,
  unsupported `skin` or `morphs` payloads, unresolved `vertex_map` /
  `face_map` targets, missing output faces in `surface.faces`, unknown
  `materialBind` IDs, and omitted source UV sets.

Run [`examples/interop/check_usd_lod.py`](../examples/interop/check_usd_lod.py)
to verify the 32→16 face (12 collapses) grid, held-out asymmetric curved patch
(24→12 faces, 10 collapses), relocation integrity, and negative refusal cases:

```sh
cargo build --release --locked -p dcc-compute-cli
python examples/interop/check_usd_lod.py target/release/dcc-compute.exe --blender <blender-exe> --maya-py <mayapy-exe>
```

### Measured Slice-3 Results

Measured on Windows x64 with `usd-core`, Blender `5.2.3 LTS`, and Maya `2026` /
MayaUSD `0.34.5`:

| Case | Faces (Collapses) | Max Deviation | Headless / Relocation | Blender `5.2.3 LTS` | Maya `2026` / MayaUSD `0.34.5` |
| --- | ---: | ---: | --- | --- | --- |
| `grid_32_to_16` | 32 → 16 (12) | 0.0 m | PASS (`13/13` corners, `UVMap` 25→13, `Lightmap` 96→48, `mat_a`/`mat_b` 8/8, source unchanged) | PASS (16 faces, `.blend` save/reopen, `Lightmap`/`UVMap`, `mat_a`/`mat_b`, exact PNG SHA-256) | PASS (16 faces, `.ma` save/reopen, `Lightmap`/`UVMap`, `AlbedoTexture -> Surface.diffuseColor`, exact PNG SHA-256) |
| `asymmetric_heldout` | 24 → 12 (10) | 0.002818 m | PASS (`10/10` corners, `UVMap` 20→10, `Lightmap` 72→36, `mat_a`/`mat_b` 6/6, source unchanged) | PASS (12 faces, `.blend` save/reopen, `max_dp=0`, `max_du=0`, `max_dn=4.87e-5`, exact PNG SHA-256) | PASS (12 faces, `.ma` save/reopen, `Lightmap`/`UVMap`, `AlbedoTexture -> Surface.diffuseColor`, exact PNG SHA-256) |
| Refusal negatives (8 cases) | N/A | N/A | PASS (missing surface, skin, morphs, unresolved `vertex_map`/`face_map`, unknown material, missing surface face, omitted UV set) | N/A | N/A |

## Slice 4: Editable Skinned, Animated & Morphed USD LOD Result Layers

The opt-in [`examples/interop/usd_skel_io.py`](../examples/interop/usd_skel_io.py)
adapter extends OpenUSD result-layer authoring to rigged, animated, and morph-target
meshes while keeping [`examples/interop/usd_asset_io.py`](../examples/interop/usd_asset_io.py)
strictly fail-closed for static-only callers (preserving all existing Slice 1–3
refusal tests and static UV/material behavior).

- **Reuses existing typed contracts:** adapts `UsdSkel.Skeleton`,
  `UsdSkel.Animation`, `UsdSkel.BindingAPI`, and `UsdSkel.BlendShape` directly
  into `dcc-compute-mesh::decimate` (`surface::Surface`, `skin::Skin`, and
  `morph::Morph`) with no Rust kernel or ABI changes.
- **Float32 quaternion precision guard:** `UsdSkel.Animation` stores rotations as
  float32 `Gf.Quatf`; on readback, the adapter validates unit scale/quaternion
  within `1e-5` (still refusing non-rigid transforms) and re-normalizes the
  rotation in float64 to satisfy the solver's strict `1e-8` rigid check.
- **Editable result sublayers:** `write_rigged_usd_result_layer` writes
  non-mutating relative sublayers (`rigged_points_only_override` or
  `rigged_nonzero_lod_reauthor`) reauthoring topology, named UVs, normals,
  tangents, `materialBind` subsets, normalized vertex-interpolated skin weights
  (`skel:jointIndices` / `skel:jointWeights`), and remapped `UsdSkel.BlendShape`
  `offsets` / `normalOffsets` while inheriting immutable `Skeleton` and
  `Animation` prims from the source layer.
- **Fail-closed refusals:** explicitly refuses missing `skin`, missing `morphs`,
  reordered/non-parent-first joints, unnormalized skin weights, and unresolved
  `vertex_map` / `face_map` entries.

Run [`examples/interop/check_usd_rig_lod.py`](../examples/interop/check_usd_rig_lod.py)
to verify source vs no-reduction vs nonzero-reduction round trips, held-out pose
and morph error budgets, relocation integrity, and editable native host edits:

```sh
cargo build --release --locked -p dcc-compute-cli
python examples/interop/check_usd_rig_lod.py target/release/dcc-compute.exe --blender <blender-exe> --maya-py <mayapy-exe>
```

### Measured Slice-4 Results

Measured on Windows x64 with `usd-core`, Blender `5.2.3 LTS`, and Maya `2026` /
MayaUSD `0.34.5` on the synthetic 2-joint (`root` → `root/tip`), 2-UV, 2-material,
1-morph (`bend_bulge`) strip (`24` → `16` faces, `21` → `14` vertices, `7` collapses,
`stop_reason = "target_reached"`):

| Check / Metric | Result | Notes |
| --- | --- | --- |
| Source / identity / reduced audit | PASS | Identical joint order `["root", "tip"]`, `max_bind_round_trip_error = 0.0`, `max_weight_sum_error <= 2.24e-8`, time codes `[0, 12, 24]` (24 fps), morph `bend_bulge` weights `[0.0, 1.0, 0.5]` |
| Identity (`rigged_points_only_override`) | PASS | `24 → 24` faces, `0.0 m` error across all poses (incl. held-out) & morph states (`0.0 / 0.5 / 1.0`); source SHA-256 unchanged |
| Nonzero LOD (`rigged_nonzero_lod_reauthor`) | PASS | `24 → 16` faces (`mat_a: 9`, `mat_b: 7`); `write_source = 168.825 ms`, `decode = 2.859 ms`, `solve = 380.010 ms`, `write_result = 8.699 ms`; ABI payload `15,772 / 14,395` bytes; source SHA-256 unchanged |
| Held-out pose & morph error budget (`0.05 m`) | PASS | Solver held-out pose max `0.029154 m`, morph max `0.007460 m`; independent USD held-out + full morph max `0.030620 m` (mean `0.005224 m`) |
| Relocation & negatives (5 cases) | PASS | Producer deleted, 2 layers / 2 resolved assets / 0 mismatches; refused missing skin, missing morph, reordered joints, unnormalized weights, unresolved `vertex_map` |
| Blender `5.2.3 LTS` (editable save/reopen) | PASS | `16` faces / `14` verts, armature `["root", "tip"]`, armature modifier (no mesh cache), 9 blended verts (`max_weight_sum_error = 2.24e-8`), shape key `bend_bulge` (`max_delta = 0.04 m`), armature & shape key actions imported, bone rotation & shape key edits persisted in `.blend` (92,081 bytes), exact PNG SHA-256 |
| Maya `2026` / MayaUSD `0.34.5` (editable save/reopen) | PASS | `16` faces / `14` verts, joints `["Skeleton", "root", "tip"]` (27 keys each), `skinCluster` (9 blended verts, `max_weight_sum_error = 2.24e-8`), `blendShape` target `bend_bulge` (3 anim keys on import), joint rotation & blendShape edits persisted in `.ma` (32,772 bytes), exact PNG SHA-256 |

## FBX Reader License Evaluation

FBX is evaluated separately from USD and is **not integrated** in slice 1.

| Option | License / Redistribution | Read/Write | Assessment |
| --- | --- | --- | --- |
| Autodesk FBX SDK | Proprietary EULA | Read/Write | Not redistributable as a bundled library inside open-source Rust/Python wheels without separate commercial/distribution terms; keep host-only if a user already has a licensed DCC host. |
| `ufbx` (C library) | MIT / Unlicense | Read-only | Strongest legally redistributable candidate for a future opt-in FBX reader slice (zero external deps, deterministic C99/C++ parser, supports ASCII/binary FBX, skin clusters, blend shapes for refusal detection). Needs its own slice with fuzz/security pinning, negative fixtures, and license notice. |
| Assimp | BSD-3-Clause | Read/Write | Heavy dependency surface and lossy FBX round-trip edge cases around split/coincident UV indices and custom normals; not recommended for slice 1. |
| Private/proprietary parsers | N/A | N/A | Explicitly disallowed. |

Recommendation: keep USD as the first validated native asset I/O path and
evaluate `ufbx` in a follow-up opt-in read-only adapter slice before committing
to any FBX writer or standalone format SDK repository (defer extraction until
two real callers validate the boundary).

## Deferred Follow-Ups

- Apply non-zero Compute LOD reduction to equivalent USD snapshots and record
  decode/solve/write fidelity side by side.
- Add a licensed skinned, textured asset with held-out animation frames and
  morph-refusal verification.
- Extend host readback beyond Blender to Maya/Unreal when downstream runtime
  acceptance is scheduled.
