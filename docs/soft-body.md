# Corotated tetrahedral deformation

Enable `soft-body` and use `soft-body deform`, MCP tool
`compute_soft_body_ops__deform` or the typed function
`dcc_compute_mesh::soft_body::simulate`. The standalone feature exposes
the tetrahedral operation and uses the same SI integration and XPBD
constraint path as [cloth](cloth.md).

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features soft-body -- soft-body deform examples/soft-body/deform.json
vx cargo test --locked -p dcc-compute-mesh --features soft-body --test soft_body -- --nocapture
vx python examples/soft-body/block.py LIBRARY
```

## Discretization

Each cell stores four ordered vertex IDs and one material ID. Rest
positions and current state use metres. The columns of Dm and Ds are the
three edges from the first vertex at rest and in the current configuration.
Compute `F = Ds Dm⁻¹` and `J = det(F)`. The signed rest volume is
`det(Dm)/6`. The sign records the author's ordering. A nonpositive J
signals relative inversion or collapse even when an element was authored
with negative orientation. Mass is rest density times absolute rest volume,
distributed equally to the four vertices. Density is in kg/m³.

The [FEM course notes](https://viterbi-web.usc.edu/~jbarbic/femdefo/)
give background on the deformation gradient and finite elements.
This bounded implementation uses the proper polar rotation R and an
isotropic corotated energy. With Young's modulus E in Pa and Poisson ratio
ν in [0, 0.49], compute `μ = E / (2(1+ν))`, `λ = 2μν / (1−2ν)` and
`s = tr(RᵀF) − 3`. The energy density is
`μ ||F−R||² + λ s²/2`. Its first Piola stress is
`2μ(F−R) + λ s R`. Multiplying by the inverse-transpose rest edges and
absolute rest volume gives positional gradients. Forces are their negatives.

The output contains column-major deformation gradients, per-cell energy
and signed volumes, total volume change relative to rest and minimum J.
Each optional surface point has four explicit nonnegative barycentric
weights in its original tetrahedron. The mapping and shell triangle IDs
are returned unchanged. The host owns binding and topology edits.

## Advance or inspect

`steps=0` inspects without moving points. To continue, reuse the returned
state with the matching source revision and material data. Set
`motion.loads_n` to an empty object to remove the load. An explicit
time step, damping, fixed or moving attachments, link compliance and a
translating support plane are available through the shared motion contract.
The maximum predicted penetration uses positive zero for a touching or
separated plane. Even a positive depth below the contact tolerance is
retained in the report. This sign convention also applies to cloth.
Use smaller steps for high stiffness or low mass. The method permits
compressibility and has no exact volume constraint.

The kernel accepts up to 8,192 nodes, 16,384 tetrahedra, 64 materials,
16,384 skin points and 32,768 shell triangles. It rejects degenerate
rest cells, repeated or overlapping incident faces, inconsistent
references, nonconverged polar factors and sampled J outside (1e-10, 1e9].
It checks element orientation at each integration endpoint. This does not
certify the entire trajectory or arbitrary nonlocal self-intersections.
No plasticity, muscle model, inter-object contact or GPU backend is included.

## Controls and measurements

The [single-cell example](../examples/soft-body/deform.json) weighs 40 kg.
An X stretch of 10% gives J = 1.1, energy 12 J and a 240 N X derivative
at the second vertex. A rigidly transformed rest tetrahedron has zero
elastic energy to numerical precision. Tests cover simple shear, reversed
reference ordering, explicit inversion and degeneracy refusals, a moving
support plane and exact JSON continuation. On eight distorted, nonorthogonal
states the largest difference from 96 centered energy differences was
2.31e-7 N.

The [block comparison](../examples/soft-body/block.py) distributes 100 N
across the top surface of a 0.24 m cube for 0.24 s and then removes the
force for 0.72 s. Both samples have 64 nodes, 162 tetrahedra, 56 skin
points, 108 boundary triangles and total mass 1.65888 kg. Four bottom
corners are pinned. Height is the arithmetic mean of the top vertex
heights above the support. Peak compression and minimum J below are
sampled every 8 ms.

| Young's modulus | Step ms | Peak compression mm | At unload mm | Final height error mm | Min J |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 kPa | 0.50 | 97.804 | 88.980 | 0.00855 | 0.2971 |
| 6 kPa | 0.25 | 97.812 | 88.893 | 0.01049 | 0.2986 |
| 16 kPa | 0.50 | 39.156 | 24.418 | 0.00207 | 0.8203 |
| 16 kPa | 0.25 | 39.124 | 24.479 | 0.00195 | 0.8204 |

All runs had zero reported final plane penetration per step and absolute
final relative volume change below 0.000013. The large transient strain
in the softer sample makes this a numerical exercise. No physical foam
parameters have been fitted.

A Windows x64 release run used Python 3.7.9, fresh processes and 200 calls
after warm-up per material. A single initial 0.5 ms step with complete JSON
conversion measured P50/P95 3.313/5.058 ms and peak 25,931,776 bytes at
6 kPa, 2.978/4.196 ms and peak 25,677,824 bytes at 16 kPa. Blender 5.2
reopened the two control meshes, 41 editable shape samples on each skin
and the original tetrahedral IDs. Swapping stiffness on each original
input reproduced the other block's first saved motion sample.
