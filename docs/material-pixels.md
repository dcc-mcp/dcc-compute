# texture pixels

The existing Rust baker produces a recipe, per-channel metadata, payload
digests and editable buffers. Use this operation to transfer up to 65,536
texels, at most 1,024 per axis, to native consumers. Use `texture bake` for
a large report or `bake_material` for full-size Rust buffers. Do not
reinterpret signed unit normals as RGB. Apply 0.5 × (n + 1) on export and
explicitly flip Y only for a target using the opposite convention. Heights
are in metres. Base color uses sRGB. Roughness is linear. Missing metallic
and AO remain absent. See [the texture contract](texture-contract.md).

Increasing the stone recipe height from 18 mm to 60 mm changed the normal
and height payloads and preserved the original roughness and color data.
A Blender reopen verified the recipe, packed maps, Non-Color data roles and
normal decoder. For 128×128 RGB8 export with the engine's Y sign, the
initial and edited normal PNGs occupied 19,297 and 28,174 bytes. Base color
and replicated roughness PNGs used 9,308 and 6,295 bytes. Each decoded to
exactly its 49,152 quantized input bytes. Quantization itself loses precision.

Run each SDK preset in a fresh process with, for example,
`vx cargo run --locked --release -p dcc-compute-texture --example bake_bench -- stone_joint_v1 512`.
The following Windows observations use five full CPU bakes with verified
identical payload digests per row. P95 here is the slowest of five, a rough
observation. Working set is the maximum process peak sampled every 20 ms.
Decoded MiB counts the typed channel buffers only. Recipe JSON was 1,042
bytes for stone and 1,105 bytes for brushed.

| Preset | Size | P50 ms | P95 ms | Peak bytes | Decoded MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stone | 512 | 223.59 | 291.37 | 20,594,688 | 8 |
| Stone | 1024 | 927.30 | 1,245.74 | 45,740,032 | 32 |
| Stone | 2048 | 4,715.73 | 4,958.42 | 146,427,904 | 128 |
| Brushed | 512 | 91.21 | 93.55 | 21,635,072 | 9 |
| Brushed | 1024 | 364.17 | 365.67 | 49,946,624 | 36 |
| Brushed | 2048 | 1,975.81 | 1,996.52 | 163,205,120 | 144 |

The benchmark's U8 size is the nominal raw count, independent of the PNG
measurements. No assertion of photographic realism or GPU throughput.

See the [fixed-light study](material-study.md) for the two editable materials,
three viewing distances, pixel checks after reopening and measured edit response.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features texture -- texture pixels examples/texture/pixels.json
```

Rust callers use `dcc_compute_texture::bake::pixels`. The corresponding MCP tool
`compute_texture_ops__material_pixels` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 16×16 stone fixture. A separate 50-call
JSON measurement gave P50 853.0 µs, P95 988.6 µs and peak working set
21.01 MiB. Pass 50 as the optional final argument.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY texture pixels examples/texture/pixels.json
```
