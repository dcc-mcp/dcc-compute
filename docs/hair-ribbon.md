# Driven hair ribbon

Use `hair ribbon` for a single two-rail card in 3D. The adapter supplies
ordered particle pairs and the absolute rigid transform of the owner's
rest frame at the end of each step. Coordinates, velocities, gravity,
thickness and plane height are in SI units. The transform is row-major
3 × 4, with translation in the last column. The first **two rows** are
kinematic to identify both the attachment and the outgoing direction.
They have zero inverse mass. All other vertices have positive inverse mass.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- hair ribbon examples/hair/ribbon.json
```

Rust callers use `dcc_compute_mesh::ribbon::simulate`. The MCP tool is
`compute_hair_ops__step_ribbon`. The [input](../examples/hair/ribbon.json)
also runs with the [language clients](../bindings/README.md).
The existing [planar strand](strand.md) keeps its original contract.

## Model

The [shared XPBD step](xpbd-step.md) applies length constraints on the rails
and cross sections, shear constraints on both diagonals and bending chords
between alternate rows. Geometric compliance uses inverse stiffness in
m/N. Elastic terms are set independently. Setting `twist_compliance` to
null disables only the angle constraint. Exponential velocity damping is
applied to free particles before gravity.

The signed twist angle measures rotation between successive width vectors
projected perpendicular to the line joining their midpoints. We use the
shortest signed angle to the rest value. The gradient includes motion of
this axis. Tests compare all 24 partial derivatives for orthogonal and
oblique examples against centred finite differences and check net force
and torque. Angular compliance has units 1/(N·m) with radians dimensionless.
An undefined width, collapsed axis or ambiguous half-turn is refused.

The collision model is one horizontal floor. Particle centres must clear
`floor_y_m + thickness_m`. We cap tangential velocity loss using the solved
normal impulse and the given nonnegative friction coefficient. The friction
change affects velocity, including the next step, without retroactively
sliding a solved position. Contact events refer only to free vertices.
Their times use linear interpolation at the clearance plus `tolerance_m`
between sample positions. This cannot certify a curved trajectory between
samples. Initial and driven overlap is refused. Self-contact, collisions
between cards, arbitrary obstacles and continuous owner rotation are outside
this operation.

The result keeps point IDs and triangle connectivity. Inspect the measured
residuals. A finite trajectory does not establish convergence. The cap is
128 rows, 512 time steps, 128 iterations per step and 32,768 sampled points.
The conservative work bound is 10 × rows × steps × iterations ≤ 8,000,000.
Transport byte caps can be lower.

## Matched 1.2-second comparison

The [control script](../examples/hair/ribbon_control.py) drives the same
18-point, 16-triangle surface with a translating and rotating owner at
two sampling rates, with 30 iterations, 12 mm thickness and friction 0.26.
It compares the same conditions with angle compliance disabled and at
0.0001. All figures below are maxima over the respective run.

| Hz | Twist | Twist error ° | Rail error mm | Bend ° | Tip travel mm | Kinetic energy J | Contacts in / out |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | Off | 27.805 | 2.021 | 30.245 | 160.64 | 6.734 | 2 / 4 |
| 120 | On | 0.204 | 0.763 | 20.643 | 236.97 | 13.322 | 3 / 5 |
| 240 | Off | 28.482 | 0.327 | 26.858 | 166.51 | 7.384 | 2 / 4 |
| 240 | On | 0.207 | 0.199 | 18.092 | 247.46 | 13.227 | 2 / 4 |

Both tip vertices initially touch the floor. Root drift was zero and
residual penetration below 2e-18 m. The driven root injects energy. Here
the angle constraint reduced twist while increasing tip travel and
kinetic energy. The change in contact counts with step size is important
when using these events downstream.

A Windows x64 release measurement used Python 3.7.9 and 30 timed calls
after warm-up in a separate process per row. Timing includes JSON copies
and the entire trajectory. Memory includes Python and retained results.

| Hz | Twist | P50 ms | P95 ms | Peak working set bytes |
| ---: | --- | ---: | ---: | ---: |
| 120 | Off | 26.861 | 34.497 | 36,110,336 |
| 120 | On | 28.866 | 38.360 | 36,376,576 |
| 240 | Off | 72.069 | 131.577 | 48,009,216 |
| 240 | On | 100.611 | 142.821 | 48,664,576 |

The [Blender control](../examples/blender/ribbon.py) writes native editable
mesh coordinate keys, UVs and an attachment group. After reopening both
120 Hz cards in Blender 5.2.3, all 5,184 sampled coordinates agreed with
the SDK within 0.03 µm. Disabling twist in the saved parameters reproduced
the baseline. These checks measure keys, not subframe interpolation.

```sh
python examples/hair/ribbon_control.py LIBRARY
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/ribbon.py -- LIBRARY NEW_DIRECTORY
```
