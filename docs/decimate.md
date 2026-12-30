# Mesh decimation

Pass a consistently wound, indexed triangle manifold in world space. Specify
one of `target_faces` or `target_ratio` (rounded up). The target is a floor.
Inspect `stop_reason` and `after.faces` before using the result. The input
revision and units travel with the output. Removed faces map to null.
Every original vertex maps to a surviving ID.

Both geometry and [attribute requests](asset-lod.md) use one incremental
edge-collapse queue. Original face planes accumulate at each vertex. A
candidate minimizes the sum of endpoint quadrics on the segment. Equal costs
use edge length then lexicographic endpoint IDs. Stale entries are discarded
using endpoint generations. Only edges incident to the survivor need new
costs. Previously rejected edges can be reconsidered when the queue is rebuilt.

The kernel checks the link condition, duplicate faces, degeneracy and local
orientation before updating the affected triangles. A full manifold check and
an independent two-way error audit run on the compacted output. No global
intersection or continuous Hausdorff guarantee is implied.

## Protection and outline controls

- Supply a complete material map or omit it. Component and material borders,
  explicit protected edges and edges above `feature_angle_deg` lock their endpoints.
  Put authored frames in the surface profile. Undeclared attributes are refused.
- `silhouette_weight` defaults to zero. A positive value up to 1,000,000 adds
  projected contour planes to the segment minimizer and edge ranking. A fixed
  set of 24 orthographic directions uses double-sided 384 × 384 coverage.
  The source contour mask filters edge midpoints near the visible rim.
  Each plane contains the edge and the viewing direction. Movement across
  the outline costs more than movement along it. Each collapse reports
  weighted `silhouette_cost_m2` separately. High weights can trade interior
  accuracy for outline retention. Always verify on independent cameras.
- `allow_locked_targets` defaults to false. When enabled, an unlocked point
  may collapse into a fixed endpoint. Positions and weights of locked
  points stay fixed. A seam requires an unambiguous incoming corner.
- `simplify_boundary` defaults to false. Enabling it permits a one-triangle
  reduction along an unprotected open boundary. Perpendicular boundary
  planes resist drift. Interior chords between boundary points are rejected.
  Protect any open edge that must match another mesh exactly.

With all three settings omitted, boundary vertices are locked and each
contraction removes two triangles. Odd budgets may stop one face above
target. Rust struct literals should set the new fields to `0.0`, `false`
and `false` for this behavior.

## Character mode

Set `character` to opt into regional targets, joint and pose sensitivity,
and optional two-sided seam and layer policies. See the
[character and expression contract](asset-lod.md#character-budgets).
Omit the key or use `None` in Rust for the original global queue.

## Triangle regularity

Set `shape_weight` to a value between 0 and 100. Zero preserves the
original ranking. A positive value penalizes a step that reduces the
mean-ratio quality of a surviving incident triangle. The triangle score
is four times the square root of three times its area, divided by the
sum of squared edge lengths. Equilateral triangles have score one.

For a score change from q to r, use the largest
`max(q-r,0)² (1-r)²` in the changed patch. Multiply by the weight and
squared edge length. The queue estimates this cost when a legal candidate
first reaches the front, at most once per endpoint generation. A surviving
entry retains the estimate until an endpoint changes. All acceptance
checks still use current geometry. The optional `shape_cost_m2` in each
collapse records the additional cost. This is a soft preference, with no
minimum angle guarantee. Verify outline and deformation at the same face
budget after changing the weight.

## Semantic edge flow and local topology quality

`topology_guides` or the matching fields inside `character` can carry
`semantic_lines` and `joint_loops`. A line is a sequence of stable vertex IDs.
The reducer validates every segment against the source edge graph. A soft line
adds a deterministic collapse cost. A hard line pins its vertices. The report
contains `topology_audit` with line, edge-flow and hard-vertex counts.

`edge_flow_weight` adds a soft preference for source edges whose opposite
directions form a continuous local strip. `joint_loop_weight` scales the
authored joint-loop lines. These signals affect ranking only and keep the
geometry, UV, skin and morph guards in the same acceptance path.

`global_flow_weight` scores coherent source strips using a lower alignment
threshold. `singularity_weight` penalizes collapses near unusual valence or
angle defect. Each corner contributes once. The audit counts source vertices
whose combined relative valence and angle error exceeds 0.35.

`symmetry_weight` penalizes source edges whose reflected endpoints lack a
matching edge. Supply `symmetry_plane` as [nx, ny, nz, d] for n · p + d = 0,
with positions in metres. The default plane is x = 0. The audit counts
reciprocal nearest matches within 0.1 mm and excludes fixed points on the
plane. These soft terms do not enforce simultaneous paired contractions.
Explicit `topology_guides` take precedence over guidance in `character`.

`topology_min_angle_deg` is an optional local barrier. A candidate is rejected
when it creates a triangle below the limit while the replaced triangle was at
or above the limit. Existing source triangles below the limit remain valid.
This prevents new slivers without promising a globally regular triangulation.
Use a small limit together with the normal review gates. A high limit can make
the target unreachable or increase texture and silhouette error.

The design follows the field-guided remeshing pipeline described by
[Ebke et al.](https://cgg.unibe.ch/media/papers/ecbk2014_print.pdf) and the
feature-line patch constraints in
[Pietroni et al.](https://doi.org/10.1145/3450626.3459941). It uses those
ideas as bounded local signals. It does not claim a full global cross-field
quadrangulation.

## Batch requests

`dcc_compute_mesh::decimate::decimate_levels(&request, &[high, low])`
accepts one to eight distinct face targets, replacing the single target
fields. Each level is independently derived from the original request,
including all its review settings. Results follow input order. Machines
with at least sixteen available logical CPUs may solve two levels together.
Other hosts solve levels sequentially. An error aborts the batch. Check
each returned stop reason and optional review before exporting.

## Parallel verification

The ordered collapse queue is serial. Large input meshes prepare independent
pose references in parallel. The bidirectional audit partitions each direction
into blocks of 4,096 faces. A block reuses distances only for bit-identical
points against one immutable target. Every repeated point still contributes
one observation and incurs the original traversal cost. Results are collected
in source order. Each batch uses at most eight workers including the caller,
subject to available parallelism. Small inputs stay serial.

For local acceptance, a corresponding triangle is a valid distance witness
when the three corner displacements fit the limit with rounding margin.
Convexity gives the same bound for all interpolated samples on that face.
A sufficiently close corner also witnesses a point. If neither bound
applies, the kernel performs the usual point-to-triangle and BVH checks.
The final independent audit measures the full sample distribution.

## Quality review

The optional [review policy](asset-lod.md#texture-signals-sampled-motion-and-acceptance)
accepts texture signals, adaptive motion sampling and measured release
limits. Rust callers use `review: None` to omit this step. Inspect
`review.accepted` before publishing a reviewed result.

## Limits and measurement

The SDK accepts up to 100,000 vertices, 200,000 triangles and 100,000
requested contractions. Limits are checked independently. The CLI also
limits JSON input to 16 MiB and the MCP frame limit is 4 MiB. Use the typed
SDK for larger payloads. Local checks have a one-billion-unit work budget.
Projection limits raster bounding-box visits to 512 million per projected surface.
A budget exhausted during reduction returns the last accepted mesh with
`work_budget`. A failed final audit refuses the result.

`max_deviation_m` enables bidirectional checks against the original surface.
Each original sample tracks a current witness face. When a witness changes,
the sample must find a replacement in the changed patch. This conservative
rule may reject a step that would pass a global search. Reverse checks use
the source triangle BVH. The final audit independently queries both surfaces
at triangle corners, midpoints and centroids. A positive silhouette weight
also checks both trisection points on every edge during acceptance.
Reports use the same seven samples per triangle across profiles. Unsampled
points, hidden surfaces and pose interpolation can have larger errors.

The planar example targets 24 faces from 32 and protects v6 to v7.
Changing the first face to a repeated vertex is refused.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh decimate examples/mesh/decimate.json
```

Rust callers use `dcc_compute_mesh::decimate::decimate`. The corresponding MCP tool
`compute_mesh_ops__decimate` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Synthetic regression checks

```sh
vx cargo test --locked -p dcc-compute-mesh --test progressive
```

The fixtures exercise protected edges, open islands, a strict rejection,
repeatability, large attribute maps and survivor identity.
