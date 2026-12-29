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
Halo points are exclusion constraints. A one-radius halo cannot reproduce
global greedy choices. With spacing 1 and priority order -1.75, -0.85,
0.05 on a line, the whole set accepts -1.75 and 0.05. If the first point
is omitted from a local halo, -0.85 is accepted and 0.05 rejected. Place IDs are local to the
source revision, algorithm, parameter set and seed. Regenerate a new
revision when editing the mask. Repeating the exact input preserves order.

The example places 80 instances while excluding the centre. A 10 m spacing
on this 1 m square exhausts the attempt budget. Never substitute a smaller
radius without a new request. At most 10,000 placements, 10,000 halo points,
64 exclusions, 200,000 draws and 16 million local distance checks are
accepted. A separate 10,000-placement test checks 3:1 weights and compares
100 nearest-neighbor distances with full scans.

## Partition a global result

The [tile example](../examples/pcg/tiles.json) adds two disjoint boxes to
the same global request. The sampler runs once in the original region.
Ownership assigns accepted point IDs after sampling. It cannot change the
stream, spacing, acceptance order or shortfall. Tile boundaries are in
the same unit as the returned coordinates, with inclusive minima and
exclusive maxima on all three axes. Give a planar tile a positive extent
on the normal axis, too.

At most 256 nonoverlapping boxes with unique IDs are accepted.
`ownership.by_tile` maps each ID to a list in original acceptance order.
`ownership.unassigned` contains all points outside the supplied boxes.
With no tiles, the legacy report has no ownership field. Rust callers
can apply `scatter::tiles::partition` directly to a retained placement
slice. Regenerating independent patches with local random streams has no
identity guarantee.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- pcg scatter examples/pcg/tiles.json
```

In a 120-point Blender scene, two columns loaded west to east contained
61 and 59 instances. Four columns loaded east to west contained 30, 31,
27 and 32 instances in spatial order. After reopening, both sets retained
the same 120 unique IDs, face references and positions. Each point was
checked against every earlier point including points in adjacent columns.

## Compare the spatial index to a full scan

```sh
vx cargo test --locked --release -p dcc-compute-mesh --lib full_grid_oracle -- --ignored
vx cargo test --locked --release -p dcc-compute-mesh --lib grid_placement_profile -- --ignored --nocapture
vx cargo test --locked --release -p dcc-compute-mesh --lib scan_placement_profile -- --ignored --nocapture
vx python examples/pcg/check_tiles.py LIBRARY
```

The reference checks every earlier accepted position until the first
conflict. Both implementations receive the same weighted triangle draws,
exclusion, halo, 2 mm threshold and 20,000-attempt ceiling. For seeds
0, 7 and 42, the two results matched exactly in order, positions, source
IDs and ownership at 10,000 accepted instances. The histogram takes
every hundredth accepted point, finds its nearest other point by full
scan and assigns it to a half-open distance bin.

| Seed | Attempts | 2–3 mm | 3–5 mm | 5–8 mm | ≥8 mm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11,803 | 15 | 42 | 31 | 12 |
| 7 | 11,837 | 19 | 31 | 36 | 14 |
| 42 | 11,795 | 17 | 36 | 35 | 12 |

A Windows x64 release run in fresh processes measured 21 calls per method
(seven per seed). The grid took 24.196 / 44.870 ms at P50 / P95 with a
17,620,992-byte peak working set. The full scan took 85.683 / 105.794 ms
with a 15,753,216-byte peak. This comparison changes the neighbor lookup
only. It does not assess the aesthetic quality of a placement pattern.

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
