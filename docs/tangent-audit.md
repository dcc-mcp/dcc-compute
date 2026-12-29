# texture tangent-audit

The fixture has three authored corners. A flat normal and a rotated
tangent give 0° error. Reversing only the tangent sign on the mirrored
island gives 90°. Restore handedness to -1 and re-evaluate to check the fix.
The bitangent is handedness times the normalized cross product of the
normal and tangent. UV area means absolute double area. A mirrored island
can have a negative determinant. The sign comes from the caller.

Supply normalized world-space references and linearly sampled RGB values
in [0,1]. Green is inverted for the minus-Y encoding. Non-unit input or a
non-orthogonal frame outside tolerance, invalid signs, degenerate UVs,
mismatched UV sets, transfer functions or conventions, and zero decoded
vectors are unscored. Only validated directions are normalized. The report
separates unscored samples from angular failures. Empty and duplicate corner
identities are refused. This diagnostic neither generates tangents nor
changes materials. It does not establish full shader or skinned-pose parity.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features texture -- texture tangent-audit examples/texture/tangent-audit.json
```

Rust callers use `dcc_compute_texture::tangent::audit`. The corresponding MCP tool
`compute_texture_ops__audit_tangent_space` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64, three-corner fixture, 200 calls, Python 3.7.9, release ABI.
P50 was 32.7 µs and P95 48.9 µs. Peak process working set was 20.05 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY texture tangent-audit examples/texture/tangent-audit.json
```
