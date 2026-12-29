# mesh xpbd-step

One step consumes immutable particles, distance and unilateral plane
constraints, gravity and an explicit start time. The returned state can be
passed back for the next step. The caller retains revision ownership and
decides whether to apply it. Positions, velocities and plane origins use
the declared length unit and seconds. Rest length, margin, gravity, energy
and reported errors are SI. Pinned particles have zero inverse mass.

The reference fixture is a one metre pendulum. The solver checks finite
states, energy and penetration limits. Its distance convergence threshold
is 0.1 mm. A successful call can still report nonconvergence. Inspect the
residual before using the state. Refuse more than 1,024 substeps, 4,096
iterations, 8 million particle updates or 8 million constraint evaluations.
Collision detection is available separately. A half-space constraint
does not implement general mesh or cloth response. The 60 and 120 Hz
tests ensure the pin stays fixed, the bob moves and energy remains bounded.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh xpbd-step examples/mesh/xpbd-step.json
```

Rust callers use `dcc_compute_mesh::xpbd::evaluate_step`. The corresponding MCP tool
`compute_mesh_ops__xpbd_step` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, two particles and two constraints.
200 calls gave P50 25.5 µs, P95 37.6 µs and 19.93 MiB peak working set.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY mesh xpbd-step examples/mesh/xpbd-step.json
```
