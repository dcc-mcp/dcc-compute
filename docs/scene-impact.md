# scene impact

Each directed edge points from an input to its consumer. Use the snapshot
revision and compare the expected prior revision of each changed resource.
Digests are opaque caller-provided content identities. A newer revision
with the same digest is reported unchanged and starts no propagation.
Asset IDs are unique. Unknown relations and missing references stay visible
and never authorize refresh. Strongly connected components report cycles,
including self-loops, without implicating unrelated downstream nodes.

`downstream` and `upstream` include changed roots. A consumer shared by
multiple sources is charged at most once. `known_total_ms` includes only
supplied costs. `missing_costs` counts the omitted values. On incomplete
graphs the sets reflect known paths only and the refresh order is withheld.
On complete graphs the topological order breaks ties by asset ID. The
fixture affects paint, left, right and shot. Texture is upstream only and
other is unrelated. No file is opened or scheduled. Reuse
`DependencyIndex` for additional proposals against the same snapshot.

The Rust release test `independent_sparse_chain_oracle` checks 100,000
nodes in 1,000 chains with 1,000 simultaneous changes. An observed index
build took 86.60 ms and a subsequent batch took 47.90 ms. This one run
is separate from the small JSON benchmark.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features scene -- scene impact examples/scene/impact.json
```

Rust callers use `dcc_compute_scene::impact`. The corresponding MCP tool
`compute_scene_ops__dependency_impact` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, six assets, five edges, 200 calls.
P50 28.4 µs, P95 32.3 µs, peak process working set 19.93 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY scene impact examples/scene/impact.json
```
