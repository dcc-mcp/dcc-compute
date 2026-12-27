# Mesh inspection contract (experimental schema 1)

Both operations are read-only. The CLI reads a single JSON file, writes a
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
  and `static_contact` (defaults to all three).

Each result echoes schema, space, unit, tolerance and revision, lists
per-check reference coverage (including partial invalid geometry, missing or
uncertain inputs), counts and at most 100 detailed findings with truncation,
stable IDs for both faces/vertices, and severity. Invalid or zero-area faces
are not fed to the triangle pair routine. Missing normals are explicitly
partial/unsupported, and a positive-angle smooth corner normal is not flagged
merely because it differs from the face normal. Boundary edges are diagnostic
for an open mesh, not universally an error.

The contact predicate distinguishes proper noncoplanar surface crossing,
touch, coplanar positive-area overlap, expected indexed adjacent contact
and uncertain near-degenerate results. It is ordinary double-precision
reference arithmetic, not robust exact predicates. The pair-work limit is
2,000 input faces (4 million squared work bound), only when static contact
is selected. No volume containment, signed penetration depth, topology repair,
BVH, arbitrary meshes at production scale, or collision dynamics is provided.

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

## Integration boundary

The initial MCP catalog should map these two functions to existing mesh-ops
snapshot/readback semantics (not introduce a separate scene registry):
- Read-only static inspection: typed snapshot JSON -> report JSON.
- Read-only swept primitive inspection: typed interval JSON -> report JSON.

These are descriptions, not registered MCP tools. Host adapters must resolve
selection, evaluate topology and world transforms, transform corner normals
correctly, and verify source revision and stable IDs before calling the shared
library. Future stable C ABI/DLL must define supported ABI versions, ownership,
buffer lengths, allocation/free and error boundaries; no Rust ABI is promised.
Real Blender/Maya roundtrip, stable-ID save/reopen and robust
large/near-degenerate geometry oracle validation remain separate gates.

Research grounding: [Tight Inclusion (2021)](https://continuous-collision-detection.github.io/tight_inclusion/)
for continuous-collision validation; this implementation is original reference
geometry, not the published interval-predicate implementation.
