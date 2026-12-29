# pcg scatter

Version `surface_darts_grid_v1` samples triangles in proportion to area
times explicit face weight. The optional mask must cover every face.
SplitMix64 supplies a deterministic candidate sequence. Square-root
barycentrics give uniform area samples within a triangle. The implementation
uses bounded dart throwing and spatial cells. It makes no claim of maximal
packing. Positions are in the declared source unit, distances in metres.

The eligible set must be coplanar with a common oriented normal. Slope is
relative to the supplied unit up axis. Closed spherical exclusions and
caller-provided halo points prevent placement in forbidden neighborhoods.
Use a halo covering at least the minimum spacing around shared tile borders.
No cross-tile identity inference is performed. Place IDs are local to the
source revision, algorithm, parameter set and seed. Regenerate a new
revision when editing the mask. Repeating the exact input preserves order.

The example places 80 instances while excluding the centre. A 10 m spacing
on this 1 m square exhausts the attempt budget. Never substitute a smaller
radius without a new request. At most 10,000 placements, 10,000 halo points,
64 exclusions, 200,000 draws and 16 million local distance checks are
accepted. A separate 10,000-placement test checks 3:1 weights and compares
100 nearest-neighbor distances with full scans.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- pcg scatter examples/pcg/scatter.json
```

Rust callers use `dcc_compute_mesh::scatter::scatter`. The corresponding MCP tool
`compute_pcg_ops__scatter` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, two triangles, 80 requested placements.
100 calls measured P50 350.7 µs, P95 453.6 µs and 20.75 MiB peak working set.
Pass 100 as the optional final argument to match this run.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY pcg scatter examples/pcg/scatter.json
```
