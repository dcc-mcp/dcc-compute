# Texture Contract (`dcc-compute-texture`, Slice 1)

`dcc-compute-texture` provides host-neutral, deterministic CPU procedural PBR material
field evaluation and baking. This document covers **Slice 1** (schema version `1`,
algorithm version `procedural-pbr-v1`). For [bounded raw material pixels](material-pixels.md),
[atlas padding](atlas-pad.md), [tangent checks](tangent-audit.md) and
[material binding validation](material-channels.md), see the related
operation contracts. Import, rebake and save remain host actions.

## Scope

- **Periodic scalar fields** in explicit world units (`physical_size_m` in meters):
  - `periodic_sine`: analytic periodic wave with exact partial derivatives and closed-form
    box-average gain `sinc(pi * cycles * footprint_uv)`.
  - `periodic_fbm`: 2D periodic multi-octave smooth value noise (quintic fade, Euclidean
    wrapped lattice) with per-octave sinc footprint attenuation under `exact_box`.
  - `cellular`: 2D periodic Worley distance (`f1`, `f2`, or `edge = f2 - f1`) with optional
    bevel smoothstep and 2x2 stratified box averaging under `exact_box`.
- **Stateless invariance**: evaluation depends only on `(x_m, y_m, footprint_m, seed, params)`.
  Sampling the same world location and footprint does not change with tile partition, tile
  evaluation order, or bake resolution. Different pixel footprints legitimately filter high
  frequencies differently.
- **Height and tangent-space normals**: wrapped centered finite differences over physical
  texel spacing `texel_size_m` and declared `height_amplitude_m`, with explicit green-channel
  convention:
  - `open_gl_plus_y` (`+Y`): `normalize(-dh/dx, -dh/dy, 1)`
  - `direct_x_minus_y` (`-Y`): `normalize(-dh/dx, +dh/dy, 1)`
- **Independent channel semantics**: `base_color` (`srgb`, never baked lighting) and
  `roughness` (`linear`) are independently parameterized. `metallic` and `ambient_occlusion`
  are emitted only when explicitly supplied.
- **Separate digests**: `recipe_digest` (SHA-256 of canonical recipe parameters, seed, and
  algorithm version) is independent of bake resolution and tile layout, while `payload_digest`
  identifies the baked pixel buffers.
- **Export compatibility**: when `export_target` is `gltf_core_2_0`, the report explicitly
  marks `height` as unsupported in [glTF 2.0 core](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
  and declares fallback `normal_map_only`. Keep the editable recipe/revision separate from
  the baked payload digest.

## Portable wave samples

The wave, its analytic slopes and the sinc filter share the workspace's
pinned software sine and cosine. The [two-center fixture](../examples/texture/evaluate-field.json)
samples 10 cycles over a one-metre domain with 0.125 m footprints.
Both ideal averages are `2/(5π)`. Their slopes along U are +8 and −8.
The regression checks these physical values and the digest of the
actual samples. No result is rounded to match another backend.
Use the installed library digest when caching a bake.

## Original Presets

- `stone_joint_v1`: cellular mortar joints + multi-octave micro-relief; omits `metallic` and
  `ambient_occlusion`.
- `brushed_finish_v1`: directional periodic grooves + anisotropic streaks; includes explicit
  `metallic` (`0.96`).

These presets are original procedural recipes with explicit bounded resolutions and
footprints; no photorealism or unqualified "infinite resolution" claims are made.
