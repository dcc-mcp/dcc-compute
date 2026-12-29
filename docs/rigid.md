# Sphere contact and breakable bonds

The optional `rigid` feature exposes `rigid step`,
`compute_rigid_ops__step` and `dcc_compute_mesh::rigid::simulate`.
The [pair fixture](../examples/rigid/step.json) uses two equal-mass spheres
moving in opposite directions. The [chain experiment](../examples/rigid/chain.py)
adds a static anchor, a floor, a temporary external load and six named bonds.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features rigid -- rigid step examples/rigid/step.json
vx cargo test --locked -p dcc-compute-mesh --features rigid --test rigid
vx python examples/rigid/chain.py LIBRARY
```

## Scope and units

Each piece has a spherical collision proxy, scalar isotropic inertia
in kg·m², mass in kg, center in metres, world linear and angular velocities
in m/s and rad/s, and an XYZW unit quaternion. Material and globally unique
source face IDs remain attached to the piece. Pinned pieces are immobile
and retain their contribution to total mass. External forces and torques
on pins are refused. Use one immutable revision across a resumed sequence.
The returned `state` contains the joint definitions and bond history.
Change loads between calls as needed. `steps=0` validates and inspects
without breaking links.

General convex hulls, anisotropic inertia, mesh contact, dynamic cutting
and stress-driven crack growth are outside this profile. For background on
the wider fracture problem see [O'Brien and Hodgins, 1999](https://jamesobrien.com/papers/Obrien-GMA-1999-08/index.html).
This solver acts only on pre-authored links and existing pieces.

## Numerical procedure

1. At the step boundary test each intact tensile spring for fracture.
   Apply external force, torque, gravity and the remaining axial spring
   forces to velocity. Use shorter steps for stiff springs.
2. Use the shared swept AABB index for potential sphere pairs. For the
   constant-velocity part of each step find the earliest nonnegative
   sphere or plane time of impact analytically. Advance all bodies to
   that time and resolve active contacts again. Orientation advances by
   a world angular velocity quaternion.
3. Solve normal impulses, the Coulomb friction disk and center-distance
   joint velocities in deterministic input order. Only closing speeds
   above the explicit restitution threshold bounce. A positive impulse
   records its time, pair, normal and tangential contributions. A null
   second ID means floor. Tangencies with zero impulse have no event.
4. Apply bounded positional corrections to joint and contact error.
   Check penetration and joint residuals against the caller's limits.
   Inspect energy, linear momentum and angular momentum about the world
   origin in each sample. Pins, external loads, the floor, restitution,
   friction and positional correction can change these totals.
5. Evaluate bond energy again at the endpoint. A stretched spring with
   stiffness k and extension x breaks once when `k x² / 2` reaches the
   threshold. Record the entire sampled elastic energy as dissipated,
   including any overshoot. A break ID combines the source bond ID and
   step index. The checkpoint keeps `broken_at_step`. A sample boundary
   determines the reported time, so repeat at a finer step when timing
   matters. There is no claim of a continuous fracture time.

At most 128 pieces, 65,536 face IDs, 512 bonds, 128 joints, 256 steps
and 128 solver iterations are accepted. The time step is between 1 ns
and 0.1 s. Contacts within 1e-9 m are treated as touching. The work bound
is eight million pair, body or solver visits plus a cap of 16,384 impulse
receipts per call. Unresolved closing speed, an indeterminate normal,
large corrections, counter overflow and exceeded energy or residual
limits are explicit errors. Preserve the input when handling errors.

## Measurements

A high-speed pair with 10 m/s opposing velocities contacted at 0.03 s,
produced a 20 kg·m/s impulse and ended at ±0.8 m after 0.1 s using 1, 2
or 10 steps. Other tests cover a near miss, unequal masses, world spin,
friction, linear and angular momentum, a pinned rod, a three-sphere
stack and exact continuation without duplicate events.

The seven-piece chain weighs 1.54 kg and receives a 1.65 N horizontal
force for 0.224 s. Only the fourth link's threshold differs. At 0.05 J,
the 1 ms step recorded one break at 0.136 s and dissipated 0.050080 J.
The 0.5 ms step recorded one at 0.1365 s and dissipated 0.050515 J.
At 0.55 J both runs stayed connected for 0.96 s. The floor penetration
after correction was zero in these four runs.

In separate Windows x64 release processes, Python 3.7.9 measured
100 calls after warm-up on the first 224 steps of the same two chains.
Timings include serialization and return of the full step history.

| Threshold | P50 ms | P95 ms | Peak working set bytes |
| --- | ---: | ---: | ---: |
| 0.05 J | 4.221 | 5.733 | 23,007,232 |
| 0.55 J | 3.425 | 4.996 | 23,076,864 |

A Blender 5.2 fixture stored both editable chains and sampled transforms.
After reopening, changing the stronger bond's threshold produced the
same break at step 136. A second batch resumed without repeating it.
