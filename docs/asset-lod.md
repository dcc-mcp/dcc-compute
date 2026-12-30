# Textured and skinned LOD

Use `mesh decimate` with the optional `attributes` object. The
[geometry profile](decimate.md) remains available without that key.
The [small example](../examples/mesh/decimate-attributes.json) requests
two UV sets and a two-joint hinge. It uses synthetic content IDs.
Requests with declared attributes require an explicit rest-space
`max_deviation_m` and follow the [shared size and work limits](decimate.md#limits-and-measurement).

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

By default a point with discontinuous UVs, chart, tangent or normal is locked. Material
and protected edges retain the geometry locks. For eligible contractions
the candidate inherits linearly interpolated UVs and a renormalized
orthogonal frame. UV triangle orientation and tangent signs must survive.
A singular frame or UV triangle refuses the affected candidate.

The two singular values of the relative texture derivative bound directional
texel-density ratios. Compare these to one at every surviving face.
`max_density_change` is a fractional limit, so 0.025 permits 2.5%.
`max_normal_deg` limits changes of geometric face normals, corner normals
and tangent directions relative to the source.

## UV chart atoms

The shared `dcc_compute_mesh::uv` module provides two small deterministic
building blocks. `validate` rejects collapsed or degenerate per-corner UV
triangles and reports the largest edge-length ratio in either direction
between model coordinates and normalized UVs. `planar_atlas` projects simple
charts to a local tangent basis and packs their bounds with explicit texel
padding. It rejects degenerate or folded projections and insufficient space.
Check `overlap_free` before using the result. The overlap test includes
triangles within a chart and ignores shared borders and intersection areas
at or below 1e-12 times the smaller triangle's UV area.

This is useful for adapters that need a reproducible fallback atlas. It does
not replace artist-directed seams or a global production unwrap. The split
between chart creation, parameterization and packing follows the established
atlas pipeline described by
[Levy et al.](https://doi.org/10.1145/882262.882291),
[Zhou et al.](https://github.com/microsoft/UVAtlas) and the
[xatlas API](https://github.com/jpcy/xatlas). Existing authored UVs remain
the preferred input for skinned and textured reduction.

## Optional skin fields

Provide a single parent-first rigid hierarchy, both bind transforms for
each joint, ordered weight rows by vertex ID, clip digests and one to twelve
sampled poses. All joint matrices are row-major world transforms in metres.
Use original joint order. The skin model is linear blend skinning with
up to 512 joints and up to eight positive influences per vertex. Rows must
be nonnegative and sum to one within 1e-9. Weights on locked vertices
remain unchanged. If interpolation would add too many influences the
candidate fails without pruning its weights.

The shared contraction loop first finds an edge-constrained minimizer of
geometry and any requested silhouette planes. It can add two penalties when ranking candidate edges.
For the default profile, the UV penalty scales squared differences in texels by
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
The final audit uses the shared triangle BVH and retains sample
multiplicity. During reduction the kernel stages only affected corner records,
weight rows and witness assignments. Every sampled pose must accept a
change before it becomes visible. A positive silhouette weight adds extra
edge samples to the acceptance checks in rest space and every pose.

A run may stop above target. Inspect `stop_reason`, including
`uv_error_limit`, `normal_error_limit`, `tangent_frame_limit`,
`influence_limit`, `pose_orientation_limit`, `pose_error_limit` and
`work_budget`. The result contains only accepted changes. No
arbitrary vertex channels, nonrigid bind matrices, continuous-time error
certificate or silhouette guarantee are supplied. A calibrated contour
inspection can be applied separately.

## Character budgets

Add an optional `character` object to a decimation request. The adapter
assigns semantic roles by stable face `component_id`. Unlabelled faces use
the object ID. The kernel never guesses a role from the spelling of an ID.
The following fragment assumes two existing components.

```json
{
  "character": {
    "parts": {
      "upper": {"role": "face", "min_faces": 80},
      "lower": {"role": "garment", "importance": 1.1}
    },
    "simplify_seams": true,
    "layer_distance_m": 0.0005
  }
}
```

The default priorities for generic, body and appendage are 1.0. Face
uses 1.35, eye 3.5, hand 1.4, garment 1.05, hair 1.2 and accessory 1.12.
An explicit `importance` between 0.01 and 100 overrides the role priority.
Only supplied IDs are validated against the mesh. Other components use
the generic role. Rust callers set `Request.character` to `None` for the
unpartitioned queue.

The planner measures the mean of half the difference between one and the
adjacent unit normal dot product. Open edges contribute zero bend. The
second signal is the mean peak absolute relative length change per edge
across objective poses, capped at one per edge. Both means count triangle
edge incidences. Priority is multiplied by
`1 + 0.5 * sqrt(mean_bend) + min(mean_peak_strain, 0.5)`.
A proportional allocation bounded by each source count and minimum uses
largest remainders in component ID order. The targets add up to the requested
triangle count.

The shared queue first respects these targets. Once no further legal
progress is possible it can spend the unused reduction in other components.
A declared `min_faces` is always a hard floor. Unknown components and
infeasible minima are refused. Inspect `allocation.parts` for the source,
target, actual counts and effective importance. `redistributed` means that
a component went below its soft target. A hard floor can stop the run with
`region_floor`. Surviving faces stay in input order. The host controls final
draw order.

### Deformation and sheets

In character mode the objective poses contribute their own accumulated
triangle planes and, when requested, projected contour planes. At the
trial point the kernel evaluates the two weight rows and their blended
position in each pose. Squared endpoint disagreement and squared weight
total variation scaled by posed edge length squared supplement the plane
cost. The motion term uses 75% of the worst pose and 25% of the mean,
scaled by `pose_weight`. A pose with `objective=false` still gates acceptance
but cannot vote for region sizes or costs. Test additional frames that
were never provided to the solver.

`simplify_seams` defaults to false. Enabling it permits an interior seam
to contract only when both incoming sides match unambiguously, both retain
faces, and both pass the original UV and frame checks. The two sides
interpolate independently. Junctions with extra charts or corner records,
material boundaries, explicitly locked vertices and protected edges stay
protected. A failed correspondence can produce `seam_limit`.

A positive `layer_distance_m` runs the existing AABB sweep over vertices
in rest space and objective poses. Pairs on disconnected islands are
checked by Euclidean distance. Their endpoints are locked and counted
once in `allocation.layer_vertices`. Zero disables the sweep. Each sweep
has a two-million active-pair bound. This test cannot certify separation
between triangles or between poses.

### Sparse expression channels

`attributes.morphs` accepts up to 32 independent channels. Each needs
a unique `id`, a `component_id`, sparse vertex `offsets_m`, nonnegative
`weight` and `max_deviation_m`. Optional `normal_deltas` use the adapter's
declared basis. Rust callers use an empty vector to omit the channels.
At most 400,000 component triangles can be referenced across all channels.

Missing offsets are zero. The largest nonzero displacement of each
channel pins one vertex. The strongest weighted offset difference affects
ranking. Each channel is tested at full activation in rest space, with
its own orientation and sampled deviation checks. Successful steps
transfer both delta maps. The final audit is per component in
`attributes.quality.morphs`. Failures can report `morph_orientation_limit`,
`morph_error_limit` or `morph_partition_limit`. Normal deltas are transported
without a separate angular certificate. Combination shapes, intermediates
and simultaneous skeletal deformation require additional host checks.

Run `vx cargo test --locked -p dcc-compute-mesh --test character_lod` to
exercise the synthetic budgets, seam pairs, sheet pins and expression maps.

## Texture signals, sampled motion and acceptance

Optional `review` settings run a second, independent measurement pass. The
example below assumes a skinned object with the one material `cloth`.
Use decoded samples from the bound color texture in a production adapter.

```json
{
  "review": {
    "sampling": { "max_poses": 8, "tolerance_m": 0.003 },
    "signals": {
      "cloth": { "width": 2, "height": 2,
                 "rgb": [0,0,0, 255,0,0, 0,255,0, 255,255,255] }
    },
    "texture_weight_m": 0.00002,
    "max_surface_p95_m": 0.005,
    "max_mask_error": 0.01,
    "max_uv_p95_texels": 12,
    "max_color_p95": 0.08,
    "retry": true
  }
}
```

Each signal is a bottom-up, row-major RGB8 array in a common color encoding.
One signal per material is required when any are supplied. Use 2 to 2,048
pixels per dimension and at most 48 million bytes in aggregate. Signals
use bilinear sampling with repeat addressing on the primary UV set.
The host owns image decoding, filtering and provenance. Smaller proxies
can miss high-frequency features. Keep texture IDs and digests in the
surface fields. A positive texture weight adds a per-vertex quadratic
penalty for travel across the source UV gradients, scaled by local color
contrast and the declared texel dimensions. The edge report includes
`texture_cost_m2`. An omitted review preserves the original objective.

Without adaptive sampling, supply one to twelve poses. With sampling, supply
up to 256 host-evaluated frames across clips in `attributes.skin.poses`.
Use unique objective times within each clip. Include all authored keys
and evaluate between keys using the host's actual interpolation. The kernel
does not infer animation curves. Frame count times vertices must fit four
million, and frame count times triangles must fit six million.

The sampler retains each clip's objective endpoints and all validation-only
frames. It repeatedly selects the time of the greatest deviation of any
skinned vertex from linear interpolation between adjacent selected samples.
Selection stops at the residual tolerance or pose cap (1 to 12). Identical
objective transforms share a solve slot. Every other distinct transform
gets local orientation checks. A final bidirectional sampled-distance and
orientation audit covers **every supplied time**. Read `review.frames` for
the full sequence and `review.selected` for expensive solver frames.
`attributes.quality.poses` covers selected frames only. Neither the time
lattice nor the surface samples establish continuous bounds.

If a downstream format omits very small weights, the adapter may declare
`attributes.skin.export_weight_floor` in [0, 0.1]. The default is zero.
Source rows below the floor are refused. Newly mixed rows drop smaller
influences and renormalize before pose validation. Vertex locks still apply.

The rest-space image audit uses twelve 256-pixel square orthographic views.
Mask error is the symmetric difference divided by union. UV distance in
texels and normalized RGB vector error use common visible pixels with the
same material. Review the common and matched counts alongside these values.
These are sampled material proxies, independent of display lighting.
An unavailable requested metric, missed triangle target, excessive frame
residual or failed threshold makes `review.accepted` false. A failed mask
or textured image gate can trigger one optional second solve with increased
weights. A passing attempt wins. Otherwise the report retains the attempt
with fewer failed gates, preferring the first on a tie. Failed results are
diagnostic and must not be exported as accepted assets.

### Batch host round trip

Run [the Maya adapter](../examples/maya/lod_roundtrip.py) with a new isolated
`mayapy` process and a local JSON manifest. The adapter owns scene edits,
requires the native FBX plugin and refuses existing output files.

```sh
mayapy examples/maya/lod_roundtrip.py manifest.json
```

The manifest names the source FBX (`input`), new FBX (`output`), optional
accepted report (`report`), optional texture folder (`textures`), skeleton
root names (`roots`), component-ID to transform map (`components`), joint-ID
to node map (`joints`) and material-ID to shader map (`materials`). A face
with a missing or null component ID belongs to the object's ID. Supply
`target_faces`, `end_frame`, `max_mm`, `max_uv` and `max_weight`. Optional
`keys` maps a host joint name to pairs of frame number and XYZ rotation
in degrees. Set `key_space` to `frame_zero_delta` to add these offsets to
the imported local Euler channels at frame zero. This preserves nonzero
rest rotations. The default `absolute` mode writes full channel values.
Times must increase and stay within the delivery range.
The comparison uses the same motion schedule before and after
export. Omit the report to round-trip an existing FBX as a control.

The template must use world-space metre input in the compute report, Maya
centimetres, an aligned bind pose, named components, a single skin and at
most one blend shape deformer per mesh, and unambiguous shader assignments.
The adapter rebuilds declared
UV sets, normals, skin rows and positional morphs. It checks indexed
topology, material assignments, primary UVs, UV set counts, normalized
weights, individual shape samples and every integer frame after loading
the exported file into a fresh scene. Other UV values, normal deltas,
material network equivalence, simultaneous expressions and arbitrary rig
graphs are outside this receipt. Require a successful exit and an accepted
`.audit.json` next to the new FBX.

## Crossing checks on layered meshes

Set `layer_crossing_tolerance_m` to the contact classifier tolerance in
metres (1e-12 through 1) together with an explicit `max_deviation_m`.
Leaving the tolerance unset skips the layer pass. The tolerance does
not specify a desired clearance. Groups use connectivity through shared
vertex indices on the input, including at UV splits.

- `layer_scope: "faces"` (default) rejects a newly crossing pair of stable
  triangle slots on different groups.
- `"islands"` rejects crossings between groups that had no proper
  crossing with each other in the same source pose. A pair of groups
  that already intersect can still develop new triangle contacts.
- `"measure"` records the same statistics without blocking a collapse.

The guard updates its spatial index on accepted contractions. With
adaptive sampling it checks every distinct supplied skeletal pose, even
when only a subset influences the placement objective. Inspect
`layer_audit.rest` and `review.frames[].layers`. Each reports proper,
coplanar and uncertain pair counts, newly crossing triangle pairs and
newly crossing group pairs. A review rejects new crossings according to
the selected scope. Reported pair counts depend on tessellation.

The check does not repair an existing interpenetration. It excludes
contacts within one indexed group, point touches, unresolved coplanar
geometry, combined expression poses and motion between supplied frames.
Use an independent host readback for the delivered triangulation.
Pin selected accessory and articulation IDs in
`attributes.skin.locked_vertices` when their silhouettes must survive.

### Optional pose correction after reduction

A separate [directional fit](../crates/dcc-compute-mesh/src/rig/clearance.rs)
can supply a corrective curve for a selected garment patch. Use a local
orthonormal frame in metres with positive Z pointing away from the
selected obstacle. Supply obstacle triangles, movable triangles, each
corner's summed linear skin response to the chosen translating drivers,
and a normalized gain at each sample. The fit computes the least peak
for its projected-box bounds, optionally rounded up by a fixed quantum.
A pinned conflict or a required peak over the limit fails the fit.

The Maya manifest accepts two optional maps for isolated unanimated
auxiliary joints. `followers` maps independent followers to primary joint
names. The adapter maintains their frame-zero offsets and bakes motion.
`clearance_m` maps separate translation drivers to world-space XYZ
offsets per integer frame, including a zero offset at frame zero. Convert
each fitted scalar to a vector along the original world-space axis.
Use independent targets with rigid parent transforms. These options
modify auxiliary animation. Report them separately from the reduction
cost and keep the source driver channels for comparison.

The fit assumes a fixed direction and linear response. It can overestimate
clearance, and other contacts may change. Re-evaluate the actual skinned
triangles at subframes after export, including adjacent regions. A fit for
one clip does not certify a different clip.

## Local file jobs in a DCC

Build the shared worker with
`vx cargo build --locked --release -p dcc-compute-mesh --example lod_worker`.
Add `bindings/python` to the host's Python search path. The two
entry points accept a trusted worker executable, an existing decimation
request with `review`, and a new report path. The worker limits input
to 192 MiB. A nonzero exit can leave a diagnostic report. Only use
results with a successful exit and `review.accepted`.

- Load [the Maya command](../examples/maya/lod_command.py) and call
  `cmds.dccComputeLod(worker=exe, request=job, report=output)`.
- Register [the Blender operator](../examples/blender/lod_operator.py)
  and call `bpy.ops.mesh.dcc_compute_lod(worker=exe, request=job, report_path=output)`.

Both examples leave the active scene unchanged. Selection extraction,
texture decoding and mapping stable component and joint IDs to host
nodes are adapter responsibilities. Test identical requests first, then
compare the evaluated geometry after export separately.

For integer-frame FBX interchange, set `bake_frames` to true in the
Maya manifest. The adapter samples time-driven animation curves from
zero through `end_frame` and keys their values with linear interpolation.
The readback compares against pre-bake positions on the same lattice.
Check subframe playback separately. In Blender, align the first frame
and scene rate, evaluate the dependency graph at each frame and compare
world-space points after converting axes and units. Also verify oriented
polygon loops, per-corner UVs, materials, named skin weights and each
shape key.

For Unreal, import the base skeletal mesh and its skeleton once. Import
each reviewed mesh as an additional LOD on that asset. Inspect the
returned level, sections, skeleton and morph playback at every level.
For Godot, import the files as separate scenes and map material resources.
Verify the saved scenes, skeleton bindings and animation tracks. Configure
distance switching explicitly and test it in the target renderer.
Import success alone establishes neither runtime switching nor shading
or deformation parity.

### Optional editable quads in Maya

Set `quad_materials` in both the compute request and the host manifest to the list of material IDs
that allow polygon regrouping. Leave it empty for order-sensitive or
strict triangle exports. Only adjacent triangles in the same component
with matching material, UV charts, face-corner attributes and consistent
winding are eligible. The shared solver ranks eligible pairs by skew and planarity and emits
`quad_candidates`. The Rust `decimate::quads::pair_quads` entry point
selects disjoint pairs on an existing mesh. Maya probes both cyclic
starts for each candidate, then checks the triangulation
again on the connected mesh.

If a chosen diagonal changes at a sampled animation frame or individual
morph, the adapter restores the two original triangles and rebuilds the
component. The readback receipt reports the final quad count, restored
pairs and unstable pairs. A changed bind triangulation or any remaining
unstable quad fails verification. Other applications and untested motions
may triangulate differently. Preserve the original triangle report for
runtime use.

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

The independent check uses the seven standard samples per triangle.
The twist pose is excluded from edge ranking and included in acceptance.
Use additional poses and denser probes for an independent accuracy study.

## Reusing repeated surface samples

Repeated coordinates keep their original multiplicity in the indexed audit.
A brute-force test oracle retains the earlier per-direction cache for
bit-identical points and its explicit comparison budget.

A synthetic regression evaluates both directions by direct point-to-triangle
distance. It checks the maximum, 95th percentile and number of samples,
including repeated positions, and rejects a budget one unit too small.
The indexed audit is also checked against this oracle.
