# Surface attribute transfer

`mesh transfer` proposes values for explicit destination IDs. Users can review
the proposals before an adapter writes a copy. The operation shares the
[nearest-surface search](mesh-contract.md) with `mesh correspondence`.
No renderer, host SDK, color management system or image codec is linked
into the kernel.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh transfer examples/mesh/transfer.json
```

Use `dcc_compute_mesh::transfer::transfer` from Rust or
`compute_mesh_ops__transfer_channels` through MCP. The same [example](../examples/mesh/transfer.json)
works through [C++, Python and Node](../bindings/README.md).
The adapter owns the coordinate frame, revision, destination locks and
source identities. Input coordinates share the declared unit. Search radii
and ambiguity tolerances are always in metres.

## Contract

Supply a nonempty channel selection and keep each triangle's attributes in
exactly the same corner order as its positions. The kernel indexes up to
65,536 source triangles and evaluates 1–16,384 queries in original order.
The correspondence work limits and transport byte limits still apply.
Check skipped degenerates and the status of each individual row.

- `uv_set_id` names the source UV set. Supply `source.corner_uvs` with a
  chart ID. Use a distinct destination query ID for each UV corner at a seam.
- `base_color_id` names an RGB field. Supply `linear_base_color` in [0, 1]
  and a material ID. Decode encoded colors **before** interpolation. Apply
  display transforms and any material multipliers separately.
- `skin` gives a skeleton ID, 1–256 distinct joint IDs in palette order
  and a maximum of 1–8 output influences. Each supplied corner has 1–8
  distinct influences. The same [weight checks](skin-readback.md) apply
  before interpolation. Contributions accumulate by joint ID. A valid row
  is normalized and returned in palette order. No joint is silently pruned.
  The destination must use the same skeleton and compatible binds.

Each row carries the geometric hit and an optional, complete proposal.
`protected` takes priority over the geometric status. Unknown locks are a
request error. `ambiguous`, `unmapped`, `missing_channel` and `influence_limit`
leave the proposal empty. A partial channel set never overwrites a destination.
On success, read transferred UVs from `proposal.uv`. The geometric hit retains
IDs, distances and barycentrics. The bare correspondence call still exposes
its original `interpolated_uv` field.

## Independent color controls

Run the [background Blender example](../examples/blender/color_transfer.py)
with a library containing both `mesh` and `texture`. The independent check
uses Python and Pillow outside Blender on the exact GLB written by this
example. The reader is restricted to the generated plate layout.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/color_transfer.py -- LIBRARY NEW_DIRECTORY
python examples/mesh/check_color_glb.py NEW_DIRECTORY
```

In Blender 5.2.3, all 289 points on the disposable subdivided target
matched the 50-triangle source. The source stores a linear ramp and two
asymmetric patches. Cycles baked unlit emission into a 129 × 129 sRGB
image. [Atlas padding](atlas-pad.md) filled 1,968 gutter pixels at radius
four without changing the covered interior. The original two triangles
received only the baked material. The temporary target was removed.

Both Blender reimport and the [separate binary reader](../examples/mesh/check_color_glb.py)
verified four vertices, two faces, matching UVs and all 16,641 RGB texels.
The top left probe was red and the bottom right green. The midpoint was
0.5000000007 linear and encoded to 188 in all three channels. The GLB
contained a neutral base-color factor and no `COLOR_0`. Unit tests separately
check the two mistakes. Decoding byte 128 as sRGB gives about 0.21586
linear. Multiplying a linear 0.5 by 0.5 before encoding gives byte 137.
These are analytic negative controls. The unmodified export contains
neither fault.

## Existing character skin

Use [the Fox input and credits](skin-readback.md#credits). This
[background study](../examples/blender/transfer_skin.py) requires only
the mesh feature. It verifies the source hash before import and never
writes back to the GLB. The stored Blender project includes the original
rig and a separate editable mesh.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/transfer_skin.py -- LIBRARY Fox.glb NEW_DIRECTORY
```

At rest, form one destination inside each source triangle at prescribed
barycentrics (0.2, 0.3, 0.5). Search the complete surface without giving
the kernel the expected face, material or chart. Verify all three against
the known source and independently combine the original corners. All
576 queries matched their intended faces across 14 UV islands. The copied
mesh grew from 1,728 to 2,304 vertices and from 576 to 1,728 triangles.
The existing material and 24-joint armature stayed shared. Source faces,
UVs, weights, joint identities and inverse binds were unchanged on reopen.
The largest component differences from the proposals were below 3e-8 in
both stored UVs and vertex weights.

**A correct weight transfer can still change the posed surface.**
At Survey frames 0, 14, 28, 42, 56, 70 and 82, the copied mesh agreed with
the Rust linear skin evaluator within 0.142 µm. A separate test compared
each inserted vertex to the same barycentric location on the *deformed
original triangle*. The maximum distance was 18.508 mm and the pooled P95
was 7.998 mm across 4,032 samples. Joint transforms act on different rest
positions at the three corners. Interpolating both positions and weights
before deformation changes their products. Inspect this independent error
against the asset budget before accepting a refinement.

For points that must move with an existing animated surface, see the
[post-deformation attachment control](surface-follow.md).
