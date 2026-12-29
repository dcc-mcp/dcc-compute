# Cloth membrane and stitched panels

Enable only `cloth` for `cloth membrane` and the MCP tool
`compute_cloth_ops__membrane`. The typed Rust entry point is
`dcc_compute_mesh::cloth::simulate` with the same feature. The [fixture](../examples/cloth/membrane.json)
evaluates an extended material triangle without advancing it.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features cloth -- cloth membrane examples/cloth/membrane.json
vx cargo test --locked -p dcc-compute-mesh --features cloth --test cloth -- --nocapture
vx python examples/cloth/drape.py LIBRARY
```

## Model and units

The caller supplies world positions in metres, velocities in m/s and
three material coordinates per face in metres. The IDs for vertices,
faces, materials and material corners survive in the state and element
reports. Coincident points on distinct panels keep separate identities.
Use the same source revision to resume. Pass the returned `state` back
with the original materials, faces, hinges and motion controls.
`steps=0` evaluates energy and gradients. Only the host writes an asset.

For each triangle, form the two world edges as columns of Ds and
the material edges as columns of Dm. Multiply Ds by the inverse of Dm.
Apply this map to the two orthogonal directions at `grain_rad` and
`grain_rad + π/2` to obtain vectors u and v. The rest area A is half the
absolute determinant of Dm. Each point receives one third of
`A × density_kg_m2` from this triangle.

- The warp and weft strains are `e = (u·u − 1)/2` and `f = (v·v − 1)/2`.
- Engineering shear is `g = u·v`.
- The energy in joules is `A (kw e² + kf f² + ks g²)/2`. The directional
  stiffnesses are N/m. World gradients are the analytic derivatives in
  newtons. The elastic force is the negative gradient.
- A named pair of adjacent faces can supply a rest-flat bending term
  `k (1 − n₁·n₂)` in joules. The derivative includes normal normalization.
  Each hinge has its own stiffness. No automatic resolution scaling of
  hinge data is implied.

This implementation uses an explicit elastic force update with exponential
velocity damping. It reuses the existing XPBD step for named distance
links and a hard translating plane. Link compliance is in m/N. Fabric
stiffness is never passed directly to an XPBD constraint. A zero-length
link at coincidence within 1e-12 m is already satisfied. A positive rest
length with no well-defined direction is refused when at least one
endpoint is free; when both endpoints are pinned, XPBD skips the link
before checking its direction and reports any remaining distance error
in the link residual.

A pin follows its target position plus prescribed velocity times absolute
simulation time. Omitting `spring_n_m` selects a pin. Supplying a positive
value selects a Hooke spring. A pin must agree with the initial state.
`loads_n` are constant over a call. The caller may change loads between
batches. The step reports the earliest crossing for its straight-line
predictor relative to the moving plane, predicted and final penetration,
point contact transitions, pin drift and residual link error.

## Bounds and limitations

Up to 8,192 vertices, 16,384 faces, 64 fabrics and 32,768 named hinges.
Use a time step between 1 ns and 0.1 s, at most 256 steps and 64 constraint
iterations per batch. A two-million-unit bound covers vertices, elements
and constraint evaluations. Small or stiff elements can require a much
smaller step. Reject collapsed charts, degenerate world geometry, missing
IDs, unrepresentable states and exceeded energy or penetration limits.
Check the final strain and residuals even after a successful call.

The model covers a prescribed plane only. Separate layers can pass through
one another. No self-contact, triangle collision, tearing, Poisson coupling,
implicit large-step scheme or full garment solver is provided. Background
references are [Baraff and Witkin, 1998](https://publications.ri.cmu.edu/large-steps-in-cloth-simulation)
and [Incremental Potential Contact](https://ipc-sim.github.io/). The
present integrator does not implement either paper's full solver.

## Measurements

A 0.5 m² triangle at 10% extension gave 4.41 J along warp and 1.1025 J
along weft. Unit-length columns with dot product 0.2 gave 3 J. A 1 m²
panel retained 0.24 kg and the same uniform strain energy at 2, 8, 128
and 8,192 triangles. In a bent patch, 108 centered finite differences
gave maximum gradient error 1.10e-8 N. Tests also cover a rotated chart,
rigid transforms, net force and torque, duplicate boundaries, invalid
inputs, checkpoint continuity and a 200 m/s moving plane.

The [drape comparison](../examples/cloth/drape.py) uses four pins per
layer, identical applied forces, 4 mm thickness and 0.48 s of motion.
The two-layer control duplicates a separate sheet 25 mm above the first.
Peak strain and bend are observed at 4 ms reporting intervals. Contacts
count individual point entries over all integration steps.

| Layers | Seam | Step ms | Gap mm | Contact starts | Peak sampled strain | Peak bend rad |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Open | 0.250 | 192.212 | 156 | 0.0280 | 0.9183 |
| 1 | Stitched | 0.250 | 12.000 | 104 | 0.0257 | 0.9518 |
| 1 | Open | 0.125 | 192.445 | 158 | 0.0283 | 0.9183 |
| 1 | Stitched | 0.125 | 12.000 | 122 | 0.0259 | 0.9527 |
| 2 | Open | 0.250 | 192.212 | 298 | 0.0280 | 1.0726 |
| 2 | Stitched | 0.250 | 12.000 | 232 | 0.0297 | 1.0789 |
| 2 | Open | 0.125 | 192.445 | 312 | 0.0283 | 1.0722 |
| 2 | Stitched | 0.125 | 12.000 | 252 | 0.0298 | 1.0785 |

One layer weighs 0.062208 kg. Predicted penetration reached 0.497 mm.
All eight runs had zero measured post-solve penetration and pin drift,
with maximum seam length residual below 4e-18 m.

Windows x64 release, Python 3.7.9, 200 calls after warm-up. Timings for
one initial 0.125 ms step include request conversion and the full output.
Each row used a separate process.

| Layers | Seam | P50 ms | P95 ms | Peak working set bytes |
| ---: | --- | ---: | ---: | ---: |
| 1 | Open | 4.331 | 7.020 | 25,612,288 |
| 1 | Stitched | 4.398 | 7.706 | 26,202,112 |
| 2 | Open | 8.443 | 11.518 | 30,117,888 |
| 2 | Stitched | 7.750 | 10.461 | 30,330,880 |

Blender 5.2 reopened both meshes with 31 editable shape samples per
mesh. Reapplying the seam links reproduced the first saved motion
sample. Maya 2026 standalone separately saved, reopened, edited and
recomputed the two versions with 100 vertices and 432 corner UVs each.
After 3,840 steps its maximum readback difference was below 0.000003 cm.
These are checks of this particular fixture and adapter workflow.
