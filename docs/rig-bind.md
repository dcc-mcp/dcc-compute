# rig bind

Use the mesh feature. Provide one consistently wound indexed shell and
a rooted skeleton with explicit parent links. Endpoints and mesh positions
use the same declared world units. This operation evaluates a proposed
skeleton. It does not propose joints or replace a bind.

The bounded reference checks closed incidence, connected vertex fans,
one component, Euler characteristic and consistent supporting planes.
An open, nonconvex or flat shell returns an unsupported status without
weights. Invalid topology or cyclic ancestry is refused. On eligible convex
shells, signed clearance along a segment is linear for each supporting
plane. Both ends must clear every plane by more than the tolerance.
This is a floating-point reference restricted to convex surfaces.

Each output row follows the supplied joint order. The root uses point
distance. Other joints own the incoming segment. The first solution uses
inverse squared distance. The second applies bounded Jacobi iterations
with 25% original weights and 75% neighboring mean, then normalizes.
Named vertex anchors remain one-hot in both. The last weight update is
reported separately. No ranking of deformation quality is implied.

The example includes a three-joint chain. Moving the tip to the surface
returns no weights. Tests include branched biped and quadruped skeletons
in a synthetic box, winding and ancestry checks, and anchored rest poses.
The input is bounded to 2,048 vertices, 4,096 triangles, 128 joints,
64 iterations and two million vertex-joint updates.

To check an existing bind against a native pose, use [rig verify-skin](skin-readback.md).

For eligible concave meshes, explicitly select [rig bind-shell](closed-shell.md).
It tests full segments and reuses these weights only after acceptance.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- rig bind examples/rig/bind.json
```

Rust callers use `dcc_compute_mesh::rig::bind`. The corresponding MCP tool
`compute_rig_ops__bind` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, box fixture with 3 joints and 16 iterations.
200 calls measured P50 87.0 µs, P95 112.9 µs and 20.40 MiB peak working set.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY rig bind examples/rig/bind.json
```
