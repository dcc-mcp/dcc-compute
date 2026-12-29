# Fit skin weights against measured poses

`rig fit-skin` accepts a known bind, a fixed palette of possible influences
per vertex and target positions in training frames. It proposes **weights
only**. It does not create bones, change inverse binds, expand a palette
or modify a scene. Use the [readback operation](skin-readback.md) to check
new observations independently.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- rig fit-skin examples/rig/fit-skin.json
```

Use `dcc_compute_mesh::rig::fit::fit_skin` in Rust or
`compute_rig_ops__fit_skin` through MCP. The [quarter-turn fixture](../examples/rig/fit-skin.json)
uses centimetres, a protected base and a fold with a deliberately different
target. The [language clients](../bindings/README.md) take the same request.

## Objective and limits

The joint order, transforms, frame, unit conversion, vertex IDs and input
weight checks follow [rig verify-skin](skin-readback.md). Use one consistent
coordinate frame. Keep test poses out of the request. Each target is an
observed or explicitly constructed world position, identified by vertex ID.
Every pose must include all declared joints and vertices. A palette can
include an explicitly allowed joint with zero initial weight.

For a single vertex, let `A_f` have one column per allowed joint, computed
by applying its inverse bind and frame transform to the rest point in
metres. Let `b_f` be the target and `u` the normalized initial row.

```text
minimize    mean_f ||A_f w - b_f||² + regularization_m² ||w - u||²
subject to  w >= 0, sum(w) = 1
```

The solver enumerates nonempty subsets of the supplied 1–8 influences.
On each subset it eliminates one variable with the sum constraint and
solves the reduced positive definite system by Cholesky factorization.
Infeasible solutions are discarded. Ill-conditioned systems are refused.
The prior remains a candidate. The solver orders vertices and training
frames by ID and emits weights in joint order.

The reported first-order gap is the weighted average gradient component
minus its minimum. It bounds the remaining objective improvement in exact
arithmetic. Floating-point gaps are diagnostics. If the measured gap exceeds
`gap_tolerance_m2`, the row is `unresolved` and has no proposal. A `locked`
row also has no proposal. Both retain the prior for the reported distances.
Read `unresolved` before applying any set. The RMS, nearest-rank P95 and
maximum measure distances without the regularizer.

Inputs are bounded to 8,192 vertices, 256 joints, 64 poses and 65,536
vertex-pose observations. Sum `(2^k - 1) * k² * pose_count` over all
vertices with palette sizes `k`. The cap is 8,000,000. Regularization
is in [1e-6, 1e3] m. The gap tolerance is in [1e-20, 1e3] m². Transport
byte limits apply independently.

## Existing animation control

Use [the credited Fox asset](skin-readback.md#credits). The
[Blender study](../examples/blender/fit_skin.py) first reproduces the
[surface transfer](attribute-transfer.md). It inserts one point per
original triangle and uses its barycentric position on the deformed
triangle as a target. It fits only the 576 new weight rows, preserving
the original 1,728 vertices, rig and source material. It saves and reopens
a separate editable copy and checks weights and native deformation.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/fit_skin.py -- LIBRARY Fox.glb NEW_DIRECTORY
python examples/rig/check_fit.py NEW_DIRECTORY
```

The [independent NumPy check](../examples/rig/check_fit.py) solves equality
constrained KKT systems directly for the active sets. On this sample the
largest absolute difference across weights was 1.49e-9 or less. The largest
reported first-order gap was below 1.8e-15 m².

Windows x64, Blender 5.2.3, one Survey animation. Training frames were
0, 14, 28, 42, 56, 70 and 82. Held-out frames were 7, 21, 35, 49, 63 and
77. The regularizer was 0.001 m and the accepted gap 1e-12 m². The table
uses native positions after reopening. P95 here is NumPy's linearly
interpolated percentile over the pooled distances.

| Frames | Method | RMS mm | P95 mm | Maximum mm |
| --- | --- | ---: | ---: | ---: |
| Training | Interpolated weights | 3.650 | 7.998 | 18.508 |
| Training | Fitted weights | 2.423 | 5.643 | 18.491 |
| Held out | Interpolated weights | 3.376 | 7.547 | 14.698 |
| Held out | Fitted weights | 2.202 | 5.707 | 14.608 |

The held-out RMS dropped by about 35%. The worst point still drifted
14.608 mm. A small optimization gap describes the training objective.
It cannot certify a surface tolerance or predict unseen animations.
