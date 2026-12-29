# particles dynamics

See [the volume and pressure study](particle-balance.md) for the optional
`continuity_signed_tait` mode, wall impulse, spacing, volume drift and
measured stream versus CSR costs through one million particles.

Use `steps=0` to inspect without advancing. For 1–128 steps the caller
receives a diagnostic sample per step and an editable final state. Use the
returned checkpoint and revision as the next `source` with `kind=resume`.
Choose `stream` or `csr` storage independently. The input checkpoint
owns the physical parameters, density mode, boundary membership, SI units,
time and original particle IDs. The revision check compares caller labels.
It does not verify the origin of an arbitrary checkpoint.

The existing WCSPH solver evaluates density and pressure at the beginning
of the step. Momentum, velocity, energy and position reflect integration.
Reported wall penetration is measured before clamping. See
[the particle contract](particle-contract.md) for the baseline summation
deficit and continuity initialization. A failed density gate is a valid
diagnostic. A constant initial density under zero divergence is not proof
of general hydrostatic accuracy.

The adapter bounds checkpoints to 2 MiB and 4,096 particles. The product
of particle count squared and requested steps (at least one) cannot exceed
32 million. Use the Rust state API for large simulations. Tests compare
split and continuous runs bit-for-bit across storage modes, reject stale
revisions and retain the failing summation control.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features particles -- particles dynamics examples/particles/dynamics.json
```

Rust callers use `dcc_compute_particles::dynamics::dynamics`. The corresponding MCP tool
`compute_particle_ops__dynamics` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, eight particles, four stream steps
and checkpoint serialization. One run of 200 calls measured P50 89.6 µs,
P95 132.8 µs and peak process working set 20.35 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY particles dynamics examples/particles/dynamics.json
```
