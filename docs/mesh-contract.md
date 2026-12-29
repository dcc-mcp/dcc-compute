# Mesh inspection contract (experimental schema 1)

All mesh CLI/MCP operations are read-only. The CLI reads a single JSON file, writes a
structured report to stdout and never alters the file. Invalid or unsupported
requests exit 2 and return `{"ok":false,"error_code":"invalid_or_unsupported_input",...}`
on stderr. Findings are not process errors. A successful process exit does not
mean a mesh is clean.

## Static: mesh inspect

The SDK entry is `dcc_compute_mesh::inspect(Snapshot)`. A snapshot includes:
- schema_version: `1`; coordinate_space: `"world"`; unit: `meters`,
  `centimeters`, or `millimeters`; positive `tolerance_m` in meters.
- Nonempty snapshot revision identifier. Objects have stable IDs, vertex IDs
  with world-space positions, triangle face IDs with vertex-array indices,
  an optional adapter-provided face component ID, optional three authored world
  corner normals, and the adapter-reported transform determinant (negative
  determinant is separate from normal disagreement).
- `checks` optionally selects a nonempty, unique list of `topology`, `normals`,
  `static_contact`, and `broad_phase` (defaults to the original three; broad-phase candidate examples are opt-in).

Each result echoes schema, space, unit, tolerance and revision, lists
per-check reference coverage (including partial invalid geometry, missing or
uncertain inputs), counts and at most 100 detailed findings with truncation,
stable IDs for both faces/vertices, and severity. Invalid or zero-area faces
are not fed to the triangle pair routine. Missing normals are explicitly
partial/unsupported, and a positive-angle smooth corner normal is not flagged
merely because it differs from the face normal. Boundary edges are diagnostic
for an open mesh, not universally an error.

Topology also reports exact original-index connected components (sharing a
vertex connects faces; no welding of equal positions), isolated vertices,
and duplicate indexed triangles regardless of winding. Invalid and
degenerate faces do not participate in the valid-topology components.
The component representative is the smallest original vertex ID in that
component; each returned component includes exact counts and up to 16
original vertex/face ID examples. At most 100 component details are returned
with full component and isolated-vertex counts and explicit truncation.
An indexed duplicate reports both original face IDs and is not removed.

The contact predicate distinguishes proper noncoplanar surface crossing,
touch, coplanar positive-area overlap, expected indexed adjacent contact
and uncertain near-degenerate results. It is ordinary double-precision
reference arithmetic, not robust exact predicates. The same deterministic AABB sweep is used by static contact and the separately
selectable broad phase. It selects the axis with greatest box-center spread,
sorts original face indices and returns exactly the inclusive tolerance-padded
AABB candidate pairs in source order. The broad-phase receipt reports candidate
count, active-pair tests, sweep axis, and (if requested) up to 100 exact face-pair
ID examples. A candidate is **not** a contact or a penetration; broad-phase alone
does not run the narrow-phase predicate. Active pair testing is capped at two
million and refuses incomplete results; sparse inputs can exceed the previous
2,000-face limit. Dense or adverse scenes remain quadratic. The public Rust
`spatial::sweep_pairs` can be reused for independent AABBs, and accepts padding
in the same units as its input boxes. Static contact itself does not use the
correspondence BVH and makes no nearest-point or volume-containment claim. No
signed penetration depth, topology repair, arbitrary
meshes at production scale, or collision dynamics is provided.

## Temporal: mesh swept

The SDK entry is `dcc_compute_mesh::sweep(SweepRequest)`. It accepts schema 1,
world space, explicit units, positive thickness in meters and a smaller
positive tolerance. Each explicit vertex-face or edge-edge primitive pair
provides linearly interpolated endpoint positions, a pair ID, start/end
revision IDs and times in seconds. The reference conservative advancement uses
a Lipschitz bound from endpoint motion. It reports an initial overlap, contact
or grazing with a normalized lower bound, separated-reference, or uncertainty.
Do not interpret separated-reference as mathematically certified exact CCD.
No attachment exemptions, same-mesh adjacency inference, topology-change
mapping, or full-mesh sweep is implemented. A repeated pair across separate
intervals is retained; a duplicate interval identity is refused.

## Primitive contact: mesh contact

This is not the same request as `mesh swept`. The schema-1 request has a
`query` tagged by `mode`: `static_vf`, `static_ee`, `swept_vf`, or `swept_ee`.
Single-primitive coordinates are already in metres, not inferred host units.
Static requests take `tolerance_m`; swept requests additionally take explicit
linear start/end coordinates and `config` (`tolerance_m`, `time_resolution` in
normalized time `(0, 1]`, `max_evals`, `max_findings`). The corresponding
SDK calls are `contact::query_static_vf`, `query_static_ee`, `query_swept_vf`
and `query_swept_ee`. `contact::query_mesh_contacts` is a separate Rust API,
not an additional CLI/MCP tool; the single primitive input has no implicit
object selection or revision, so callers must retain its snapshot identity.

`ContactResult` contains kind, conservative intervals in normalized `[0, 1]`,
separation/re-entry flag, minimum observed distance, uncertainty in metres and
evaluation count. Kinds include separated, initial overlap, crossing, touching,
coplanar overlap, expected adjacency and uncertain; not all kinds are possible
for every query. Degenerate primitives, invalid tolerance or exhausted
subdivision budgets refuse rather than report a clean pair. Ordinary reference
arithmetic and finite bounds are not certified exact CCD, a contact response,
solid containment or penetration solver. See `examples/mesh/contact-static-vf.json`
and `contact-swept-vf.json` through the [cookbook](agent-cookbook.md).

## Calibrated reference: mesh reference-projection

`reference_projection::project_reference(ReferenceProjectionInput)` compares
caller-provided triangle and reference-mask data at a known camera. The input
requires schema 1, nonempty revision, explicit unit, image dimensions, masks
and stable candidate object/face identifiers. It accepts a calibrated pinhole
camera (pixel focal/principal point, origin and unit right/up/forward vectors),
optional expected calibration ID, assumed scale, visible/occluded landmarks,
occlusion mask and appearance metadata. Mask boxes are `[x0,y0,x1,y1]` with
exclusive upper bounds, or row-major binary pixels. Pixel buffers are bounded
at 4096 × 4096 pixels; invalid dimensions, masks or schema error explicitly.

Report fields include `geometry_iou`, reference/candidate/intersection/union
pixel counts, extra/missing discrepancy boxes and available face attribution,
landmark pixel reprojection error, calibration status, uncertainty and
appearance observations. Unknown pose/scale, calibration mismatch and
unobservable regions must stay visible in the receipt; do not interpret
`null` or unknown as a passing score. It does not reconstruct single-photo
depth, infer camera calibration, or repair candidate geometry. Mask/appearance
metadata are provided by the caller; the CLI does not open image filenames.
The [cookbook](agent-cookbook.md) builds the 100 × 100 synthetic oracle input
from the existing library test, expected 1,600 common pixels and IoU 1.0.

## Surface correspondence: mesh correspondence

`correspondence::correspond(CorrespondenceRequest)` performs a read-only
point-to-triangle closest-point query over caller-supplied world-space faces.
Vertices and query positions use the declared `meters`, `centimeters`, or
`millimeters` unit. `tolerance_m` is always physical metres and controls both
ambiguity and the deterministic BVH stopping bound.

Each face carries stable object/face identity and optional component, material,
and chart identities. Each query can restrict those identities and can provide
an optional `max_distance_m`. The result reports the closest point in the
declared unit, normalized barycentric corner coordinates, physical distance,
unit normal, candidate faces evaluated, and visited BVH nodes. Two or more
faces within `tolerance_m` return `ambiguous` with all tied stable identities.
No attribute transfer, repair, vertex-nearest substitution, or guessed chart
mapping is performed. A query with no matching face or no result within its
maximum distance returns `unmapped` with a reason.

The index is a deterministic median-split AABB tree. A candidate lower bound
only prunes faces after the exact point-to-triangle predicate has established a
current bound. The Rust tests compare indexed results with a full brute-force
oracle on a deterministic grid. Degenerate triangles are skipped and counted
explicitly. This is a reusable correspondence reference, not a production
asset-transfer or large-scene performance claim.

### Reused indices and UV transfer

`CorrespondenceIndex::from_snapshot(&snapshot)` adapts the indexed snapshot.
`CorrespondenceIndex::new` accepts enriched face records. Keep the same index
for repeated query batches against one immutable revision. Rebuild after edits.
IDs in `tie_face_ids` escape percent and colon as `%25` and `%3A` before joining
object and face with `::`. Ambiguity is measured from the final minimum only.

Supply `corner_uvs` with a chart ID for an authored set. A unique match can
return `interpolated_uv`. Ambiguous, unmapped or missing UV data leave it null.
For other linear fields the Rust helper `interpolate` takes values in source
corner order. Do not apply it blindly to encoded color, normalized normals,
joint palettes or locked weights. No scene data is written.

The SDK accepts at most one million faces, 100,000 queries, eight million BVH
node visits and 100,000 total returned tie IDs per batch. CLI/ABI/MCP byte
limits apply separately. Coordinates are bounded to magnitude 1e30.
Triangles below 1e-30 span or with double area at most 1e-12 times the squared
longest edge are counted as skipped. Check that count before using a result.

Run `vx cargo run --release --locked -p dcc-compute-mesh --example surface_index -- 100000`
for a grid with 1,000 individual queries and an analytic point/ID oracle.
An observed Windows x64 release run, one fresh process per size, gave the
following results. Working set is the largest OS peak sampled at 5 ms
intervals during the process, a lower bound especially for the shortest run.
Build time excludes generating the input. Query time includes result allocation.

| Faces | Build ms | P50 µs | P95 µs | Observed peak MiB | Unexpected hits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 11.48 | 1.0 | 1.8 | 3.1 | 0 |
| 100,000 | 200.89 | 2.9 | 5.1 | 79.8 | 0 |
| 1,000,000 | 3556.50 | 5.3 | 8.2 | 690.5 | 0 |

These are individual measurements on sparse plane triangles before enabling
the optional UV payload. Re-measure with the target attributes and topology.

## Library-only kernels

`spatial::sweep_pairs` exposes explicit AABBs/padding for native Rust callers.
`xpbd::step_xpbd(&[XpbdParticle], &[XpbdConstraint], &XpbdConfig, gravity_m_s2)`
returns owned updated states and diagnostics (`XpbdStepReport`), never edits
host geometry. The implemented constraint primitives are bilateral distance
and unilateral plane non-penetration, with stable string particle IDs, source
unit, time step, bounded substeps/iterations/evaluations, maximum residual
penetration and kinetic energy. Inspect the receipt before applying output to
a revision; a budget failure is not a partially approved update. No XPBD CLI
or MCP command, general cloth/rig solver, mesh contact response or host cache
writer is implemented. Use `cargo test --locked -p dcc-compute-mesh xpbd` for
native library tests.

## Integration boundary

Run `dcc-compute mcp-serve` as a standard stdio MCP child. The same binary
advertises six mesh tools only when built with the `mesh` feature; their input schemas are the versioned Draft
2020-12 JSON files under `crates/dcc-compute-cli/schemas/`:

- `compute_mesh_ops__inspect_quality`: inline Snapshot -> report.
- `compute_mesh_ops__inspect_swept_primitives`: inline SweepRequest -> report.
- `compute_mesh_ops__query_contacts`: inline ContactRequest -> report.
- `compute_mesh_ops__project_reference`: inline ReferenceProjectionInput -> report.
- `compute_mesh_ops__query_scene_bounds`: inline SceneBoundsRequest -> report.
- `compute_mesh_ops__query_surface_correspondence`: inline CorrespondenceRequest -> report.

The default profile also advertises the [particle neighbor tool](particle-contract.md). See the [cookbook](agent-cookbook.md) for the full discovery matrix.

The server uses the [MCP stdio lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) and supports 2025-11-25,
2025-06-18, 2025-03-26 and 2024-11-05; a client requesting another version
receives the highest supported version and must decide whether to disconnect.
Send `notifications/initialized` before normal tools calls. Stable tools/list
is one page. The server returns the exact CLI JSON as text, also as
structuredContent on 2025-11-25 and 2025-06-18. A typed invalid/unsupported
input is a tool error; a finding about valid input is not a transport error.
One newline-delimited UTF-8 frame may be at most 4 MiB. No arbitrary filename,
URI, host query, write, network listener, persistent session manager or
untrusted plugin loading is exposed. Stdio exits on EOF; no task/async
capability is advertised.

The gateway's existing mesh-ops selection and snapshot/readback remains the
target integration point (not a separate scene registry). These independent
compute tools do not claim registration as live DCC adapter tools yet.
Host adapters must resolve selection, evaluate topology and world transforms, transform corner normals
correctly, and verify source revision and stable IDs before calling the shared
library. Future stable C ABI/DLL must define supported ABI versions, ownership,
buffer lengths, allocation/free and error boundaries; no Rust ABI is promised.
Real Blender/Maya roundtrip, stable-ID save/reopen and robust
large/near-degenerate geometry oracle validation remain separate gates.

Research grounding: [Tight Inclusion (2021)](https://continuous-collision-detection.github.io/tight_inclusion/)
for continuous-collision validation; this implementation is original reference
geometry, not the published interval-predicate implementation.
