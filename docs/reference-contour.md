# mesh reference-contour

For an optional real RGB-D benchmark, see the
[LINEMOD four-view experiment](linemod.md). Its two held-out views
share no images with the width search.

Use the same input as [reference projection](mesh-contract.md).
The bounded contour operation caps the product of contour lengths at
eight million and the raster size at 262,144 pixels. Projection shares
the original pinhole visibility pass. It refuses unprojectable triangles.
Unknown poses and mismatched calibration produce no contour field.
Pixels covered by the occlusion mask carry no face, depth or discrepancy.
The status and scale flags still apply. Depth uses the input unit.

`discrepancy` is +1 for an extra candidate pixel, -1 for a missing
pixel, zero for agreement, and null for unknown. The face index
references the visible identity table. Face IDs must be globally unique.
An exact depth tie prefers the lexicographically smaller face ID.
The silhouette is sampled at inside pixel centers with a known outside
four-neighbor. Mask-adjacent centers are excluded. The frame border is
not outside evidence. For each direction the implementation measures
the minimum Euclidean distance between eligible contour pixels.
A missing target contour produces null statistics. This is a sampled
pixel discrepancy, not a 3D signed distance or fit to an uncalibrated photo.

The analytic fixture has two extra columns and 2 px maximum discrepancy.
The separate 96×80 native bracket demonstration edits two rim vertices.
Area outside the reference falls from 342 to zero and 50 hidden pixels
stay excluded. This synthetic control does not establish accuracy on
real multi-view photography.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh reference-contour examples/mesh/reference-contour.json
```

Rust callers use `dcc_compute_mesh::reference_projection::project_contours`. The corresponding MCP tool
`compute_mesh_ops__reference_contour` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 16×16 fixture, 200 calls.
P50 91.7 µs, P95 214.1 µs and 20.57 MiB peak working set.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY mesh reference-contour examples/mesh/reference-contour.json
```
