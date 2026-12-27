# dcc-compute

Agent-first, host-neutral Rust computation kernels for geometry, rigging, motion,
simulation and media, with SDK, CLI and MCP entry points.

## Current experimental slices: mesh and particle inspection

This workspace implements **read-only mesh quality and contact inspection** and a
fixed-position particle neighbor index. It is a bounded reference implementation, not a certified mesh
intersection or physics engine. No geometry is repaired or written.

- `dcc-compute-mesh`: native Rust library with typed `Snapshot`, `Report`,
  `SweepRequest` and `SweepReport`; no DCC dependency. Exact indexed
  components and reusable `spatial::sweep_pairs` padded AABB broad phase
  are independently callable; candidate pairs are not collisions.
- `dcc-compute-particles`: exact-radius fixed-position neighbor SDK (original IDs, on-demand and bounded CSR). See [particle contract](docs/particle-contract.md).
- `dcc-compute`: thin unified CLI, using exactly the library implementation.
- The same binary exposes read-only MCP stdio tools (`mcp-serve`),
  taking inline typed JSON mesh snapshots, primitive intervals or particle queries. See [the mesh
  contract](docs/mesh-contract.md). Native host registration, stable C/DLL
  ABI and other language bindings are **not implemented** yet; see the
  [integration architecture](docs/integration-architecture.md).

```sh
cargo test --workspace --locked
cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/static-crossing.json
cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/topology-broadphase.json
cargo run --locked -p dcc-compute-cli -- mesh swept examples/mesh/swept-reentry.json
cargo run --locked -p dcc-compute-cli -- particles neighbors examples/particles/neighbor-query.json
cargo run --locked -p dcc-compute-cli -- mcp-serve
```

The included fixtures are generated geometry. Tests compare direct Rust SDK,
CLI stdout and actual MCP tool-call text byte-for-byte (apart from the CLI's
trailing newline), and verify structured-result parity.
The opt-in broad-phase reference benchmark uses identical precomputed AABBs
for exhaustive scan and sweep, requiring exact candidate-set equality:

```sh
cargo test --release -p dcc-compute-mesh spatial_benchmark -- --ignored --nocapture
```

No private models or host captures are required. The current work is related
to [Core mesh-ops #3161](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161),
which remains open for host readback and integration.

License: MIT.
