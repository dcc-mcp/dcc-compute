# Scene bounds and membership changes

Use the mesh feature. The adapter supplies a snapshot with stable instance
IDs, prototype-local axis-aligned bounds and row-major 3×4 world transforms.
Translations, plane offsets and bounds use the declared physical unit.
The inside of a plane satisfies `dot(normal, point) + offset >= 0`.
Boundary contact counts as overlap. Frustum results are conservative spatial
candidates. They cannot determine visibility, occlusion or screen coverage.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh -- mesh scene-bounds examples/mesh/scene-bounds.json
```

The same JSON is the argument to `compute_mesh_ops__query_scene_bounds`
on MCP and deserializes to `dcc_compute_mesh::scene::SceneBoundsRequest`
for `evaluate_scene_bounds`. For repeated edits retain a Rust `SceneIndex`
and call `refit` with a strictly increasing revision. Each transport call
builds its own index. A failed batch does not mutate a retained index.

In the [example](../examples/mesh/scene-bounds.json), revision 2 moves
`i0` into the selection and `i1` out. The positive half-space gains `i0`
and loses nothing. The host can apply these sorted changes after checking
the source revision. Only the adapter may change selection.

- `include_changes` returns entered and exited IDs relative to the input.
- `compare_refit_with_rebuild` checks exact candidate IDs for every supplied
  query. Either comparison needs at least one update and one query.
- `include_world_bounds` adds final boxes and mirror/singularity flags.
- The request limit is 100,000 occurrences, 100,000 prototypes, 4,096 total
  queries and 64 planes per frustum. Worst-case JSON candidate IDs are
  capped at 16 MiB, including a second list for membership changes. Payload
  and transport limits apply separately. Use the Rust index for large scenes.
- Exclude `timings_ms` from deterministic comparisons. Query time covers the
  final queries and differences. It excludes the optional initial query pass
  and verification rebuild.

## Reproduce the scale check

```sh
vx cargo test --locked --release -p dcc-compute-mesh scene_100k_1k_benchmark -- --ignored --nocapture
```

The deterministic fixture uses 100,000 occurrences of 1,000 prototypes.
An independent eight-corner scan checks the range and frustum sets before
and after 1,000 edits. A separate rebuild checks both updated sets. One
Windows x64 release run measured 195.171 ms for build, 1.102 ms for the
initial queries, 4.811 ms for refit of 5,153 nodes and 163.287 ms for
rebuild. The region hit count went from 88 to 87. The frustum count
remained 858. Estimated index storage was 40,803,068 bytes. A fresh test
process reached 105,742,336 bytes of peak working set including the oracle
and rebuild. These measurements describe this fixture only.
