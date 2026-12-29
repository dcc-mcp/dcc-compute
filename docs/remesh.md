# mesh remesh

Supply a nonempty list of face IDs defining the editable region, a target
edge length and a sampled distance budget in metres. Only geometry-only,
oriented manifold patches up to 512 input faces are accepted. Existing
boundaries, partition seams, feature edges and vertices used by unselected
faces are locked. Supply a complete material map if needed. See the
[geometry-only restrictions](decimate.md) for unsupported attributes.

The reference tries long-edge splits above 4/3 of target, short-edge
collapses below 4/5, local angle-improving flips, then projected tangential
relaxation. It reprojects to the original faces of the affected fan and
tracks face ancestry through changes. New IDs use the first unused
generation prefix. A second pass can accept the resulting indexed geometry.

Candidates must preserve winding, manifold connectivity and global minimum
angle within 1e-9 degrees. A two-sided seven-point-per-triangle sample checks
deviation against the initial geometry. This does not certify continuous
surface error, improve every angle or guarantee the requested edge length.
Stop on exhaustion of eligible proposals, the requested number of operations
(up to 64), 4,096 attempts or an 80 million distance-test work allowance.
The report keeps area, signed closed volume, edge percentiles and aspect
ratios separate from the operation count. Changing an input vertex index
to an invalid one must be refused.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh remesh examples/mesh/remesh.json
```

Rust callers use `dcc_compute_mesh::remesh::remesh`. The corresponding MCP tool
`compute_mesh_ops__remesh_patch` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 32 source triangles, six operations,
50 calls. P50 1,445.2 µs, P95 1,721.9 µs, peak process working set 21.00 MiB.
Pass 50 as the final argument to use the same sample count.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY mesh remesh examples/mesh/remesh.json
```
