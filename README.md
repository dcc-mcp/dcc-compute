# dcc-compute

Agent-first, host-neutral Rust computation kernels for geometry, rigging, motion,
simulation and media, with SDK, CLI and MCP entry points.

## Current experimental slice: mesh inspection

This workspace currently implements only **read-only mesh quality and contact
inspection**. It is a bounded reference implementation, not a certified mesh
intersection or physics engine. No geometry is repaired or written.

- `dcc-compute-mesh`: native Rust library with typed `Snapshot`, `Report`,
  `SweepRequest` and `SweepReport`; no DCC dependency.
- `dcc-compute`: thin unified CLI, using exactly the library implementation.
- The same binary exposes two read-only MCP stdio tools (`mcp-serve`),
  taking inline typed JSON snapshots/primitive intervals. See [the mesh
  contract](docs/mesh-contract.md). Native host registration, stable C/DLL
  ABI and other language bindings are **not implemented** yet; see the
  [integration architecture](docs/integration-architecture.md).

```sh
cargo test --workspace --locked
cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/static-crossing.json
cargo run --locked -p dcc-compute-cli -- mesh swept examples/mesh/swept-reentry.json
cargo run --locked -p dcc-compute-cli -- mcp-serve
```

The included fixtures are generated geometry. Tests compare direct Rust SDK,
CLI stdout and actual MCP tool-call text byte-for-byte (apart from the CLI's
trailing newline), and verify structured-result parity.
No private models or host captures are required. The current work is related
to [Core mesh-ops #3161](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161),
which remains open for host readback and integration.

License: MIT.
