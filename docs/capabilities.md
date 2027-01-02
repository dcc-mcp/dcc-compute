# Capability map

This is the first-wave implementation map for [#41](https://github.com/dcc-mcp/dcc-compute/issues/41).
The issue links describe wider acceptance goals. Each row names a callable
slice and its current boundary. Run `dcc-compute capabilities` against the
chosen binary for the exact operation version, example path, feature,
schema, node ports and MCP tool name.

Use `dcc-compute DOMAIN COMMAND examples/PATH.json` with a checked-in
fixture. The [cookbook](agent-cookbook.md) verifies the entire catalogue
with positive and negative inputs. The kernels consume snapshots. Output
selection, material connections, edits, cache writes and undo belong to
the host adapter.

## Geometry, motion and dynamics

| Issue | Operation and example | Supported result and boundary |
| --- | --- | --- |
| [#7](https://github.com/dcc-mcp/dcc-compute/issues/7) | [`mesh decimate`](../examples/mesh/decimate.json), [attribute example](../examples/mesh/decimate-attributes.json) | [Geometry LOD](decimate.md) and [optional UV and pose constraints](asset-lod.md). Optional component budgets, paired seams and sparse expression channels. |
| [#10](https://github.com/dcc-mcp/dcc-compute/issues/10) | [`rig bind`](../examples/rig/bind.json), [`rig bind-shell`](../examples/rig/bind-shell.json), [`rig verify-skin`](../examples/rig/verify-skin.json), [`rig fit-skin`](../examples/rig/fit-skin.json) | [Containment and weights](rig-bind.md) for an oriented convex shell and supplied skeleton. [Measured pose readback](skin-readback.md) and [pose-assisted weight fitting](pose-fit.md) use existing linear skins. [Closed-shell checks](closed-shell.md) accept eligible concavities. No automatic placement. |
| [#11](https://github.com/dcc-mcp/dcc-compute/issues/11) | [`mesh contact`](../examples/mesh/contact-swept-vf.json), [`mesh xpbd-step`](../examples/mesh/xpbd-step.json) | [Primitive contact](mesh-contract.md) and a separate [bounded constraint step](xpbd-step.md). Full mesh collision response remains outside the step. |
| [#12](https://github.com/dcc-mcp/dcc-compute/issues/12) | [`hair strand`](../examples/hair/strand.json), [`hair ribbon`](../examples/hair/ribbon.json) | [Moving attachment and floor](strand.md) in XY. [3D ribbon with signed twist and floor friction](hair-ribbon.md). No inter-card contact. |
| [#13](https://github.com/dcc-mcp/dcc-compute/issues/13) | [`particles neighbors`](../examples/particles/neighbor-query.json), [`particles dynamics`](../examples/particles/dynamics.json) | [Exact-radius lookup](particle-contract.md) and [resumable WCSPH](dynamics.md). Storage parity does not establish a passing wall-density gate. |
| [#18](https://github.com/dcc-mcp/dcc-compute/issues/18) | [`mesh reference-projection` and `mesh reference-contour`](../examples/mesh/reference-contour.json) | [Calibrated masks and face attribution](reference-contour.md), [four real views](linemod.md) and a controlled width correction. Occluded pixels remain unknown. |
| [#28](https://github.com/dcc-mcp/dcc-compute/issues/28) | [`mesh correspondence`](../examples/mesh/correspondence.json), [`mesh transfer`](../examples/mesh/transfer.json), [`mesh follow`](../examples/mesh/follow.json) | [Closest points and barycentrics](mesh-contract.md) and [reviewable color, UV and weight proposals](attribute-transfer.md). [Post-deformation anchors](surface-follow.md) require stable source identities. |
| [#29](https://github.com/dcc-mcp/dcc-compute/issues/29) | [`mesh distance`](../examples/mesh/distance.json) | [Edge paths, barriers and optional heat comparison](distance.md). Both methods are approximations. |
| [#30](https://github.com/dcc-mcp/dcc-compute/issues/30) | [`mesh remesh`](../examples/mesh/remesh.json) | [Selected triangular patches](remesh.md) with protected edges and sampled surface checks. No general quad topology repair. |
| [#143](https://github.com/dcc-mcp/dcc-compute/issues/143) | [`motion retarget`](../examples/motion/retarget.json) | [Explicit rigid mapping and masked layers](motion-retarget.md). Units are meters and seconds. |
| [#33](https://github.com/dcc-mcp/dcc-compute/issues/33) | [`motion reduce`](../examples/motion/reduce.json) | [Protected STEP and LINEAR keys](motion-reduction.md). Bounds apply to the supported rigid hierarchy and interpolation. |
| [#144](https://github.com/dcc-mcp/dcc-compute/issues/144) | [`motion quality`](../examples/motion/quality.json) | [Sampled stance, tracking and seam measurements](motion-quality.md). No automatic edits. |
| [#45](https://github.com/dcc-mcp/dcc-compute/issues/45) | [`mesh curve-sweep`](../examples/mesh/curve-sweep.json) | [Editable open sweeps](curve-sweep.md), section identities, cap normals and corner UVs. Local diagnostics cannot rule out every global intersection. |
| [#69](https://github.com/dcc-mcp/dcc-compute/issues/69) | [`cloth membrane`](../examples/cloth/membrane.json) | [Anisotropic membrane, flat hinges and attachments](cloth.md). Collision is limited to one translating plane. |
| [#70](https://github.com/dcc-mcp/dcc-compute/issues/70) | [`soft-body deform`](../examples/soft-body/deform.json) | [Corotated tetrahedra](soft-body.md), load and recovery, signed volume and mapped skin. Inverted elements are refused. |
| [#71](https://github.com/dcc-mcp/dcc-compute/issues/71) | [`rigid step`](../examples/rigid/step.json) | [Sphere impulses and precut links](rigid.md) with stable break records. No general convex collision or dynamic crack propagation. |
| [#72](https://github.com/dcc-mcp/dcc-compute/issues/72) | [`volume step`](../examples/volume/step.json) | [Periodic scalar and vector transport](volume.md) on dense or sparse tiles with optional pressure projection. No combustion or coupled liquid surface. |

Baseline [`mesh inspect`](../examples/mesh/static-crossing.json),
[topology checks](../examples/mesh/topology-broadphase.json),
[static contact](../examples/mesh/contact-static-vf.json) and
[`mesh swept`](../examples/mesh/swept-reentry.json) also use the
[mesh contract](mesh-contract.md). The mesh Cargo feature includes rig,
strand and scatter operations. The particles and motion features can be
built independently.

## Scene, shading, image and provider operations

| Issue | Operation and example | Supported result and boundary |
| --- | --- | --- |
| [#8](https://github.com/dcc-mcp/dcc-compute/issues/8) | [`media denoise-plan`](../examples/media/denoise-plan.json) | [Typed CPU job and provider checks](denoise-provider.md). Execution needs an explicitly installed compatible provider. |
| [#34](https://github.com/dcc-mcp/dcc-compute/issues/34) | [`mesh scene-bounds`](../examples/mesh/scene-bounds.json) | [Occurrence refit and membership changes](scene-bounds.md). Bounds produce conservative candidates. Pixel visibility needs separate evidence. |
| [#35](https://github.com/dcc-mcp/dcc-compute/issues/35) | [`pcg scatter`](../examples/pcg/scatter.json), [disjoint tiles](../examples/pcg/tiles.json) | [Seeded planar triangle placement](scatter.md) with spacing, exclusions, global ownership and shortfall. The host authors instances. |
| [#36](https://github.com/dcc-mcp/dcc-compute/issues/36) | [`scene impact`](../examples/scene/impact.json) | [Revisioned graph impact](scene-impact.md) distinguishes shared dependencies, cycles and missing data. A refresh order is advisory. |
| [#37](https://github.com/dcc-mcp/dcc-compute/issues/37) | [`texture atlas-pad`](../examples/texture/atlas-pad.json) | [Per-tile ownership and dilation](atlas-pad.md). Protected and ambiguous texels remain untouched. |
| [#38](https://github.com/dcc-mcp/dcc-compute/issues/38) | [`texture tangent-audit`](../examples/texture/tangent-audit.json) | [Supplied corner frames and linear samples](tangent-audit.md). Incompatible conventions require explicit handling. |
| [#39](https://github.com/dcc-mcp/dcc-compute/issues/39) | [`render compare`](../examples/render/compare.json) | [Scene-linear residuals](scene-linear.md) over compatible valid support. Display transforms are separate. |
| [#40](https://github.com/dcc-mcp/dcc-compute/issues/40) | [`material channels`](../examples/material/channels.json) | [PBR binding checks and lossless raw ORM](material-channels.md). Material graph translation remains adapter-owned. |
| [#44](https://github.com/dcc-mcp/dcc-compute/issues/44) | [`texture evaluate-field`](../examples/texture/evaluate-field.json), [`preset`](../examples/texture/preset.json), [`bake`](../examples/texture/bake.json), [`pixels`](../examples/texture/pixels.json) | [Periodic fields and recipes](texture-contract.md), [bounded raw pixels](material-pixels.md) and a native full-size bake. The preset helper has no MCP tool. |
| [#46](https://github.com/dcc-mcp/dcc-compute/issues/46) | [`render reproject`](../examples/render/reproject.json) | [Temporal diagnostics](temporal.md) over supplied correspondence and visibility evidence. Disocclusions remain unknown. |

## Delivery and evidence

- [#2](https://github.com/dcc-mcp/dcc-compute/issues/2) covers [selectable
  clients](deploy.md), [versioned nodes](node-ports.md) and [explicit
  third-party extensions](../examples/extensions/README.md). The native
  Blender example uses a stored attribute and a real Geometry Nodes group.
- [#52](https://github.com/dcc-mcp/dcc-compute/issues/52) covers the
  [cross-language checks](../bindings/tests/parity.py) in
  [CI](../.github/workflows/checks.yml).
- Numerical tests and window recordings prove different things. Keep native
  projects, window videos and private local logs outside version control.
  Verify edited data after reopening and report any failed acceptance gates.

Further work in the roadmap includes asset-aware retargeting, IK, broader
collision constraints, combustion, alpha coverage and LOD budget planning.
None of those is registered as an available operation by this map.
