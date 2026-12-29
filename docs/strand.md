# hair strand

The first particle is fixed to explicit, end-of-step root positions in
world metres. The remaining span is free in XY at a common Z. A root
must not overlap the floor. The particle clearance is the supplied
thickness. Distances preserve the initial segment lengths. Optional
second-neighbor chords penalize bending. Pass null for bend compliance
to run the length-only comparison with identical motion.

The code reuses the XPBD step for every sample. Against this single
horizontal plane, distance is linear between step endpoints. An endpoint
within tolerance is counted as contact. The report tracks initial touching,
onset and separation for free particles. These sample transitions are not
exact collision times for curved trajectories. No friction, twist, strand
self-contact or general cloth response is implied.

The six-point fixture has 96 samples. It starts touching, separates,
contacts the floor again and separates before the last frame. Moving
the last point below the floor is refused. At most 256 particles, 512
steps, 128 iterations, 16,384 sample rows and four million potential
constraint evaluations are allowed.

For a width-bearing strip attached to an owner frame, use the separate
[hair ribbon operation](hair-ribbon.md).

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- hair strand examples/hair/strand.json
```

Rust callers use `dcc_compute_mesh::strand::simulate`. The corresponding MCP tool
`compute_hair_ops__step_rooted_strand` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, 96 steps, Python 3.7.9. 50 calls measured
P50 3,060.9 µs, P95 3,989.3 µs and 23.59 MiB peak working set. Use
50 as the optional final argument for this run.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY hair strand examples/hair/strand.json
```
