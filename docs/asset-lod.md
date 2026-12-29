# Textured and skinned LOD

Use `mesh decimate` with the optional `attributes` object. The
[geometry profile](decimate.md) remains available without that key.
The [small example](../examples/mesh/decimate-attributes.json) requests
two UV sets and a two-joint hinge. It uses synthetic content IDs.
Requests with declared attributes require an explicit rest-space
`max_deviation_m` and at most 512 input vertices and 512 triangles.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh decimate examples/mesh/decimate-attributes.json
```

Use the identical payload with `compute_mesh_ops__decimate`, the ABI
or `dcc_compute_mesh::decimate::decimate`. When constructing a Rust request
literal, set `attributes: None` for geometry alone. A JSON request without
attributes retains its existing meaning. An adapter must refuse any
unsupported source domain before export. The kernel cannot detect data
the caller omitted.

## Optional surface fields

Supply one to four ordered UV sets and their physical texture dimensions
in pixels. Each face ID maps to its chart IDs and three corners in original
winding order. A corner carries UVs in set order, an authored unit normal
and an orthogonal unit tangent with sign ±1. Keep these in the surface
record. The geometry-only corner-normal slot remains unsupported.

Pass complete material partitions and texture references by material ID.
Each reference identifies a UV set and a caller-provided content digest.
The kernel validates references and preserves IDs and digests. Only the
host can verify that its actual texture bytes match.

A point with discontinuous UVs, chart, tangent or normal is locked. Material
and protected edges retain the geometry locks. For eligible contractions
the candidate inherits linearly interpolated UVs and a renormalized
orthogonal frame. UV triangle orientation and tangent signs must survive.
A singular frame or UV triangle refuses the affected candidate.

The two singular values of the relative texture derivative bound directional
texel-density ratios. Compare these to one at every surviving face.
`max_density_change` is a fractional limit, so 0.025 permits 2.5%.
`max_normal_deg` limits changes of geometric face normals, corner normals
and tangent directions relative to the source.

## Optional skin fields

Provide a single parent-first rigid hierarchy, both bind transforms for
each joint, ordered weight rows by vertex ID, clip digests and one to four
sampled poses. All joint matrices are row-major world transforms in metres.
Use original joint order. The skin model is linear blend skinning with
up to 64 joints and up to eight positive influences per vertex. Rows must
be nonnegative and sum to one within 1e-9. Weights on locked vertices
remain unchanged. If interpolation would add too many influences the
candidate fails without pruning its weights.

The shared contraction loop first finds an edge-constrained geometric
quadric minimizer. It can add two penalties when ranking candidate edges.
The UV penalty scales squared differences in texels by
`texel_weight_m²`. The pose penalty compares the two endpoint weight
vectors evaluated at the proposed rest point and scales the squared
distance by `pose_weight`. Both penalties multiply by `t² + (1-t)²` for
edge parameter `t`. Each collapse records geometric and attribute costs
separately. This is an edge-constrained reference objective.

Only poses with `objective=true` influence the ranking. Every pose must
pass orientation and sampled surface limits during acceptance. A pose
excluded from ranking is therefore still a constraint. Further independent
animation frames are needed for generalization checks. Clip IDs, times,
matrices and joint ancestry are preserved. Hosts retain actual animation
curves, images and graph connections.

## Read the result

Use `attributes.fields` for the reduced corner and skin data and
`attributes.quality` for rest and pose errors. P95 and maximum combine
both sample directions using vertices, edge midpoints and triangle
centroids. Identical triangles contribute seven exact zeros per direction.
Only an exact positional match can skip a search. The shared work ceiling
is 100 million units. Charge topology visits, triangle set inspection and
the full target triangle count for every remaining distance sample.

A run may stop above target. Inspect `stop_reason`, including
`uv_error_limit`, `normal_error_limit`, `tangent_frame_limit`,
`influence_limit`, `pose_orientation_limit`, `pose_error_limit` and
`work_budget`. The result contains only accepted changes. No morphs,
arbitrary vertex channels, nonrigid bind matrices, continuous-time error
certificate or silhouette guarantee are supplied. A calibrated contour
inspection can be applied separately.

## Reproduce the hinge comparison

The [generator](../examples/mesh/hinge.py) makes a 144-triangle panel
with a mirrored material seam and single-precision UVs. The two recorded
texture hashes correspond to its generated checkerboards. Use `geometry`,
`surface`, `skin` or `both` with the same target and rest budget.

```sh
vx cargo build --release --locked -p dcc-compute-cli
vx python examples/mesh/hinge.py both > target/hinge.json
vx cargo run --locked --release -p dcc-compute-cli -- mesh decimate target/hinge.json
vx python bindings/tests/benchmark.py LIBRARY mesh decimate target/hinge.json 30
vx python examples/mesh/check_hinge.py EXECUTABLE
```

The [independent check](../examples/mesh/check_hinge.py) uses the CLI
executable to obtain the result. It evaluates the held-out twist
analytically and compares projected point and segment distances with the
reported P95 and maximum. Use a matching release library for timings.

Windows x64 release, Python 3.7.9, separate processes, 30 timed calls after
warm-up including serialization and copying. The same geometry and material
partitions reach 100 triangles in each run. The profiles check different
data and have different guarantees.

| Checked fields | P50 ms | P95 ms | Peak process bytes |
| --- | ---: | ---: | ---: |
| Geometry | 64.55 | 69.52 | 23,285,760 |
| Surface | 45.76 | 76.06 | 27,742,208 |
| Skin | 128.94 | 164.08 | 23,973,888 |
| Both | 927.65 | 1,139.64 | 28,348,416 |

Both fields together retained 69 of 91 vertices, two UV sets and the
locked weights. At the twist pose, the maximum of 1,708 surface samples
was 13.2822 mm against a 15 mm limit. Blender 5.2 independently evaluated
the original and reduced armatures and measured 13.2822 mm. An additional
intermediate frame measured 6.9291 mm. Reopening checked the shared action
and armature, bone matrices, image bytes, UVs, corner frames, weights and
evaluated vertices. This evidence covers the synthetic hinge. Character
assets and separately licensed production meshes require further validation.

## Reusing repeated surface samples

On an unchanged target surface, neighboring source triangles often share
vertices and edge midpoints. A directed sample pass reuses a distance
only for a bit-identical point. Every occurrence still contributes to the
percentile and costs the full target triangle count. The cache is discarded
before changing direction, candidate, target or pose. At most 3,584 point
entries are possible per pass on a 512-face asset.

Edge ranking is separate from the sample budget. An eligible interior
edge consumes two incidences. With at most 512 faces, a ranking pass can
score at most 768 edges. Each accepted contraction removes two faces, so
there are at most 256 passes. Each pose penalty checks the endpoint weights
for up to four objective poses. Only a successful contraction triggers
another ranking pass.

A synthetic regression evaluates both directions by direct point-to-triangle
distance. It checks the maximum, 95th percentile and number of samples,
including repeated positions, and rejects a budget one unit too small.
