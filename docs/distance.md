# mesh distance

Take one indexed world object, named source vertices and a positive
radius in metres. Edge weights use the declared position unit converted
to metres. Multi-source Dijkstra measures edge paths. Exact equal path
lengths prefer the lexicographically first source. Return null for
unreachable vertices, a closed-radius selection and a linear falloff.
The fixture's far end is 1 cm from the seed in space and 4.01 m along
the folded strip. Positions are never welded. The input must have
consistent, nondegenerate manifold triangles without isolated vertices.

Blocked edges prevent traversal of that edge only. To cut a seam, split
indices first or exclude the seam vertices. A component filter restricts
incident faces to a named component. With no barriers or filters, request
`compare_heat` for a second approximate field. It never decides selection.
The bounded implementation uses lumped linear triangle FEM, squared mean
edge length as time, normalized negative gradients and a seed-pinned
Poisson solve. Both systems use Jacobi-preconditioned conjugate gradients
with a 512 iteration cap. For both systems the reported relative residual
is recomputed as `||b - Ax||₂ / ||b||₂` on free rows and must be at most
1e-10. A zero right-hand side has the exact zero solution. Diffusion also
requires each reached row to have positive scale `|b_i| + A_ii |x_i|`
and residual at most 1e-8 times that scale before gradient normalization.
This extra check prevents a small global residual from hiding a cold,
unresolved region. Missing gradients, ill-conditioning and solver failures
refuse the comparison. A caller may request edge paths alone. Negative
estimates remain visible. Heat is limited to 8,192 vertices and 16,384
triangles. Neither field certifies exact polyhedral distance.

On unit-spaced 20×20, 24×24 and 30×30 planar grids with a single
corner seed and a fixed diagonal, the opposite-corner heat estimates
were 27.576, 33.335 and 41.952 m. The Euclidean references are 26.870,
32.527 and 41.012 m. These are fixture errors, separate from the linear
solver residuals.

The unit hemisphere test excludes the pole from relative errors. Maximum
absolute errors in metres decreased under polar refinement as follows.

| Rings | Edge path | Heat |
| ---: | ---: | ---: |
| 4 | 0.010074 | 0.025032 |
| 8 | 0.002522 | 0.006296 |
| 16 | 0.000631 | 0.001576 |

Meridian-aligned edges favor the graph in this fixture. The integration
test also prints P50, P95 and maximum absolute and relative errors.
Run `vx cargo test -p dcc-compute-mesh --test distance -- --nocapture`.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh distance examples/mesh/distance.json
```

Rust callers use `dcc_compute_mesh::distance::distances`. The corresponding MCP tool
`compute_mesh_ops__intrinsic_distance` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Repeated source edits

Run each test in a fresh release process. Both tests use the same
900-vertex grid and 30 left-boundary source changes. Time covers mesh
validation, setup, solving and report creation on each call. The input
clone is outside the timer. There is no retained matrix or factorization.

```sh
vx cargo test -p dcc-compute-mesh --locked --release --test distance edge_update_profile -- --ignored --nocapture
vx cargo test -p dcc-compute-mesh --locked --release --test distance heat_update_profile -- --ignored --nocapture
```

One Windows x64 run observed these results including the test process
in peak working set. The first call is excluded from the percentiles.

| Request | First ms | P50 ms | P95 ms | Peak bytes |
| --- | ---: | ---: | ---: | ---: |
| Edge paths | 1.872 | 1.662 | 2.538 | 14,352,384 |
| Edge paths with heat | 4.496 | 4.231 | 6.042 | 14,757,888 |

## Measurement

Windows x64 release, Python 3.7.9, 12-vertex folded strip with heat
disabled. 200 calls gave P50 56.4 µs, P95 67.2 µs and 20.09 MiB peak RSS.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY mesh distance examples/mesh/distance.json
```
