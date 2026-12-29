# Follow a deformed surface

Use `mesh follow` when a point must stay on its original triangle as the
mesh deforms. It reuses the input triangle and its barycentric coordinates,
so there is no repeated nearest-face search.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh follow examples/mesh/follow.json
```

Rust entry point `dcc_compute_mesh::follow::follow`. MCP tool
`compute_mesh_ops__follow_surface`. Use the [fixture](../examples/mesh/follow.json)
with the [C++, Python or Node client](../bindings/README.md).

## Bind once, evaluate on new frames

1. At rest, take a unique hit from [surface correspondence](mesh-contract.md)
   or a complete [transfer proposal](attribute-transfer.md). Save its
   original face ID, three vertex IDs in the hit's corner order and three
   barycentric weights. A host may supply an explicit authored anchor instead.
2. Retain the source object ID, bind revision and a topology revision
   maintained by the adapter. The binding asserts those identities. It
   cannot independently prove their provenance or distinguish recycled IDs.
3. Supply a new world-space object snapshot, revision and time in seconds.
   The input unit applies to the vertex coordinates. `normal_offset_m`
   is a signed distance in metres along the current oriented unit normal.
   Every reported `position_m` is in metres.
4. Inspect `complete`, `attached` and every row's `status`. An
   `attached` row provides its position and current normal. A
   `missing_face`, `changed_corners` or `reversed_winding` row
   provides neither. There is no fallback to a nearby triangle.

The fixture's vertex array is intentionally reordered. Its first point
lies at (0.3, 0.5, 0.2) m. The second has a +5 mm offset. Cyclic
reordering preserves the oriented face. Reversing a face's index order
leaves it unresolved. This discrete check cannot infer whether a
continuous motion crossed a degenerate pose between supplied frames.

Follow checks winding against the ordered corners of each anchor. If one
face reverses, anchors on an unchanged neighbor still resolve. Editing
operations continue to require consistent winding across shared edges.
Other indexed manifold checks apply to the whole object, with up to
100,000 vertices and 200,000 triangles. Reject unsupported topology,
a degenerate current face, invalid timestamps or mismatched topology or
object IDs at the request boundary. An evaluation accepts 1–65,536
distinct anchors. The barycentric tolerance is 1e-12 for the sum and
component bounds. The absolute normal offset is limited to 1e6 m.
Transport byte caps apply separately.

## Native post-deformation control

The [Blender example](../examples/blender/follow_surface.py) uses the
[pinned Fox sample](skin-readback.md#credits). It repeats the original
weight transfer in a disposable project. A new Geometry Nodes modifier
after the Armature modifier uses three Sample Index nodes and the saved
weights on the **evaluated** source mesh. Selection restricts writes to
the 576 inserted vertices. The existing 1,728 positions on the copy
must remain identical to those from the original modifier stack.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/follow_surface.py -- LIBRARY Fox.glb NEW_DIRECTORY
```

After save and reopen, the example checks all 83 integer Survey frames
and 47,808 sample positions against both Rust and an independent NumPy
combination of deformed source corners. With 0.01 m per source unit, the
maximum error of the interpolated skin weights alone was **20.062 mm**
over this entire clip. The Rust attachment agreed with the independent
points within 1.5e-15 m. Blender's native node result agreed with the
Rust positions within 8.5e-8 m. A mismatched topology revision was refused.

This example needs the **original animated source**. Its graph supports
zero offsets and the unchanged vertex order of the tested Armature
modifier. Regenerate the graph's index attributes if that order changes.
For a separate skin with no runtime source dependency, see the
[weight fitting study](pose-fit.md). That study reports different frame
subsets, so the maximum errors are not directly comparable.
