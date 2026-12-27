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
- MCP tool descriptions and adapter contract: see [the mesh contract](docs/mesh-contract.md).
  A native host adapter, MCP transport and stable C/DLL ABI are **not implemented**
  yet. Integrations should use the versioned JSON contract or the Rust SDK;
  do not treat a Rust layout as a stable C ABI.

```sh
cargo test --workspace --locked
cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/static-crossing.json
cargo run --locked -p dcc-compute-cli -- mesh swept examples/mesh/swept-reentry.json
```

The included fixtures are generated geometry. Tests compare the actual CLI
stdout and SDK JSON byte-for-byte (apart from the CLI's trailing newline).
No private models or host captures are required. The current work is related
to [Core mesh-ops #3161](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161),
which remains open for host readback and integration.

License: MIT.
