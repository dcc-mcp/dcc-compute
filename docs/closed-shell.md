# Check full bone paths in a closed shell

`rig bind-shell` evaluates supplied joints on a bounded, consistently wound
closed surface. Concavities are supported. A valid endpoint test by itself
cannot establish that a bone is inside. This is a floating-point reference
for explicit skeletons, with no automatic placement or changes to host data.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- rig bind-shell examples/rig/bind-shell.json
```

Use `dcc_compute_mesh::rig::shell::bind_shell` in Rust or
`compute_rig_ops__bind_shell` over MCP. The [fixture](../examples/rig/bind-shell.json)
uses the original [rig bind](rig-bind.md) request with world coordinates
and a physical tolerance in metres. The convex operation keeps its original
supporting-plane behavior and output schema.

## Acceptance rule

1. Validate the original indexed surface and joint hierarchy. Require a
   single closed topological sphere, with no disconnected fans. Check the
   mesh's own triangle pairs with the shared inspection contact classifier.
   Reject detected overlaps and ambiguous contacts beyond expected adjacency.
   `blocking_faces` identifies the first pair that failed this screen.
2. Reject joint positions within the tolerance of a triangle. For other
   positions sum the oriented triangle solid angles with compensation and
   divide by 4π. The absolute winding number must be within 1e-7 of one.
   Reversed global orientation is valid. A value near zero indicates an
   exterior point. Indeterminate evaluations stay unresolved. See the
   [winding number construction in Jacobson, chapter 8](https://www.cs.toronto.edu/~jacobson/images/alec-jacobson-thesis-2013.pdf#page=170).
3. Sweep the parent endpoint to the child against static triangles using
   the existing [vertex-face contact operation](mesh-contract.md). The
   parameter runs from 0 to 1 along the segment. It has resolution 1/65,536.
   Accept only separation. A blocking interval refers to the first
   blocking face in lexical ID order. It need not be the earliest event
   among all faces. Endpoint clearance is not a minimum along the bone.
4. Only `inside_closed_shell` returns the distance and anchored diffusion
   rows. Both are computed by the same weighting code as the convex path.
   Unsupported shells and unresolved bones return no weights. Invalid
   topology, a collapsed bone or a failed primitive query can refuse the
   request instead. Treat an absent report as a failure.

The original 2,048-vertex, 4,096-face, 128-joint and two-million-update
budgets apply. Additional caps are 150,000 broad-phase triangle pairs,
4,096 branch-and-bound evaluations per segment/face pair and two million
reported sweep evaluations across all bones. A tolerance smaller than
128 times machine epsilon times the largest coordinate magnitude in metres
is unsupported. A very large tolerance can also make a triangle or bone
unusable. None of these checks certify arbitrary CAD solids or repair
a self-intersecting character.

## Reproducing the elbow case

The L-shaped prism has two arms 4 m long, 1 m wide and 1 m thick. Joints
at (0.5, 0.5, 0), (3.5, 0.5, 0) and (0.5, 3.5, 0) each have 0.5 m
clearance. Connecting the latter two directly passes through air between
parameters 1/6 and 5/6. Routing both through the base passes. Change the
parent of `north` to `east` to reproduce the refusal.

For 169 different diagonals the Rust tests compare against exact integer
inequalities for the two arms. All 53 safe segments passed. The remaining
116 touching or crossing segments yielded no weights. Tests also exercise
a reversed shell, centimetres, an open mesh, a folded-through face, an
under-resolved coordinate frame and matching results on a convex control.

The [Blender study](../examples/blender/bind_shell.py) creates two distinct
armatures in a new directory. After reopening it reads back both editable
weight sets and the native modifier output in three poses. At 0°, +15°
and −20° the worst difference from the independent Rust evaluation was
below 0.24 µm on Blender 5.2.3. The largest vertex travel exceeded 1.22 m.
Those measurements check the delivered bind, with no ranking of the two
methods' artistic quality.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/bind_shell.py -- LIBRARY NEW_DIRECTORY
```

A 200-call Windows x64 release measurement on this small fixture gave
P50 235.5 µs, P95 433.1 µs and a process peak of 21,516,288 bytes including
Python 3.7.9. This measures JSON calls, including copies, only.

```sh
vx python bindings/tests/benchmark.py LIBRARY rig bind-shell examples/rig/bind-shell.json 200
```
