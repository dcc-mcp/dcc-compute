# material channels

Use the texture feature. The operation has three modes.

- `pack` interleaves equal-size linear R8 occlusion, roughness and metallic
  planes into RGB bytes, preserving their texture IDs in that order.
- `unpack` takes the returned `result.packed` verbatim in
  `operation.packed` with mode `unpack`. It checks the payload digest and
  all three scalar digests. Byte order is row-major. Up to 262,144 pixels
  are supported. No conversion, resampling or hidden compression occurs.
- `audit` checks supplied slot, sampler, UV set, URI and content metadata.
  It compares expected digests to declarations without opening a URI.
  Use 64 hex digits for each SHA-256. The normal input and ORM channels
  are linear. Base color and emissive RGB are sRGB. Base color uses four
  factors, emissive uses three and each remaining supported role uses one.
  Mask mode requires an explicit normalized cutoff in this profile.
  Blend and mask expect straight alpha. Advanced roles produce a partial
  result and a finding. Different ORM bindings are reported because packing
  them would require an explicit adapter decision. Inventory membership
  cannot establish whether an artist intended an existing UV set.

The fixture packs four pixels. The expected RGB bytes are
`255 0 8 | 200 64 0 | 100 128 255 | 0 255 127`. This is an interchange
diagnostic. No general shader, color management or renderer equivalence
is implied.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features texture -- material channels examples/material/channels.json
```

Rust callers use `dcc_compute_texture::material::channels`. The corresponding MCP tool
`compute_material_ops__channels` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 2×2 R8 inputs, 200 calls.
P50 was 17.1 µs, P95 19.8 µs and peak working set 19.92 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY material channels examples/material/channels.json
```
