# mesh decimate

This geometry profile accepts a consistently wound indexed world-space
object and either a target face count or a ratio rounded up. Original plane
quadrics are summed as edges collapse. The minimizer is constrained to the
edge. Equal costs break ties by length and stable endpoint IDs. A contraction
must satisfy the link test, preserve local orientation and pass full manifold
validation. Boundary vertices, partition edges, designated feature angles
and protected edge endpoints are locked. Supply a complete face-to-material
map or omit it. Authored normals and undeclared vertex or corner fields are
refused in this profile. For explicit UV sets, tangent frames and pose
constraints see the [attribute profile](asset-lod.md). Morphs remain
unsupported. Both profiles use the same contraction loop.

The new object retains surviving IDs. Removed faces map to null. Collapsed
vertices follow the survivor map. The target is a floor. A locked, odd or
unreachable target can stop early. Inputs are bounded to 2,048 vertices and
faces and 512 contractions. A separate work counter limits repeated checks.
`max_deviation_m` tests both directions against the original at every
accepted candidate using triangle corners, edge midpoints and centroids.
This sampled deviation is independent of quadric cost. It is not a certified
Hausdorff bound or global intersection test. The report also includes edge
length percentiles, min and P05 angles, area, maximum edge/altitude ratio
and signed volume for closed shapes.

The planar example targets 24 faces from 32 and protects v6 to v7.
Changing the first face to a repeated vertex is refused.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh decimate examples/mesh/decimate.json
```

Rust callers use `dcc_compute_mesh::decimate::decimate`. The corresponding MCP tool
`compute_mesh_ops__decimate` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 50 fixture calls, 32 input faces.
P50 888.6 µs, P95 1,120.5 µs, peak process working set 21.03 MiB.
Pass 50 as the optional final argument to match the sample count.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY mesh decimate examples/mesh/decimate.json
```
