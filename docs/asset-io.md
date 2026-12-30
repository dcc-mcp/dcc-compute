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
