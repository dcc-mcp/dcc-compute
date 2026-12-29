# mesh curve-sweep

Use a sequence of named sections in one declared length unit and a
circular or polygonal profile. The input is an open curve. Closed loops,
reversals, zero tangents and collapsed profiles are rejected or diagnosed.
The output retains positions, indices, corner UVs, corner normals and
section provenance. Re-evaluate an edited section using the original
request. Use per-corner arrays for the UV seam and end caps rather than
welding values by position. A clean result covers local fold checks only.

The transport allows up to 4,096 sections, 512 profile points and 16,384
ring vertices, with section IDs of up to 80 UTF-8 bytes. For the instrumented
RMF vs Frenet comparison use the original Rust `sweep_curve` call. Timing and
memory observations are omitted from the deterministic JSON transport.

A native check with 24 samples per ring and two caps moved only the 24
vertices of ring-6 when changing its radius from 0.48 to 0.92 cm.
Blender and Maya both reopened the same U=0/1 seam at that section,
retaining separate side and cap normals at the first rim. These are
observations for that fixture only. The native scenes remain outside Git.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh curve-sweep examples/mesh/curve-sweep.json
```

Rust callers use `dcc_compute_mesh::curve_sweep::editable_sweep`. The corresponding MCP tool
`compute_mesh_ops__sweep_curve` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 13 sections × 12 profile vertices,
50 calls. P50 3,204.5 µs, P95 3,787.4 µs, peak process working set 24.15 MiB.
Pass 50 as the optional final argument to use that sample count.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY mesh curve-sweep examples/mesh/curve-sweep.json
```
