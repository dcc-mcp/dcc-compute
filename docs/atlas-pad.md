# texture atlas-pad

Provide one tile with local UVs in [0,1] and raw RGBA8 texels,
bottom row first. The lower-left pixel is index 0. Triangles use
distinct face IDs. Each chart is scoped to a material. A different tile
ID or an out-of-tile coordinate fails before padding.

Coverage rounds positions to 1/65536 of a texel, uses pixel centers and
includes top and left edges after orienting triangles counterclockwise.
Degenerate triangles fail. Overlapping samples stay covered and ambiguous.
The 2D squared Euclidean distance transform uses exact integer comparisons.
Ties between different chart/material pairs and contested sources block
writes. Ties within one chart pick the lowest row-major index. Only original
coverage contributes seeds. Zero radius requests coverage alone.

`owner` indexes `faces`. `filled` lists destination indices, including copies
whose bytes happened to match. The SHA-256 digests cover raw RGBA only.
The operation accepts up to 262,144 pixels, 16,384 triangles and 32 million
bounding-box samples. These transport limits are independent of MCP frame
size. The 16×16 fixture fills 128 texels at radius two and changes no
covered texel. This is base-level padding only. Subsequent filtering or
mip generation can still blend unrelated islands.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features texture -- texture atlas-pad examples/texture/atlas-pad.json
```

Rust callers use `dcc_compute_texture::atlas::pad`. The corresponding MCP tool
`compute_texture_ops__pad_atlas` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 16×16 pixels, 4 triangles,
200 calls. P50 154.8 µs, P95 214.7 µs and peak process working set 20.81 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY texture atlas-pad examples/texture/atlas-pad.json
```
