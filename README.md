# dcc-compute

Agent-first, host-neutral Rust computation kernels for geometry, rigging, motion,
simulation and media. This workspace is experimental (workspace version `0.0.0`,
JSON input schema 1); pin a source revision rather than assume an installed stable
SDK or binary release.

## Available now

- `dcc-compute-mesh`: typed snapshot quality inspection, explicit temporal primitive
  sweep, static/swept vertex-face and edge-edge contact, calibrated reference
  projection, deterministic surface correspondence, reusable padded AABB broad
  phase and bounded XPBD library primitives.
- `dcc-compute-particles`: exact-radius fixed-position neighbor SDK, on-demand and
  bounded CSR; library-only WCSPH reference state/step and explicit checkpoints.
- `dcc-compute-texture`: deterministic CPU periodic scalar fields, editable PBR material
  recipes (`stone_joint_v1`, `brushed_finish_v1`), wrapped tangent-space normals (`+Y`/`-Y`),
  separate recipe/payload SHA-256 digests, and glTF 2.0 core height diagnostics.
- `dcc-compute`: feature-selective CLI and read-only MCP stdio tools calling the
  same reference kernels. No source geometry repair, implicit host access, or
  production collision/physics certification is claimed.
- `dcc-compute-mesh-c`: an experimental versioned C ABI slice for read-only mesh
  inspection. C++, Python `ctypes`, and Node.js examples call the same JSON
  contract without copying the geometry algorithm. See
  [platform-neutral interoperability](docs/interoperability.md).

From the repository root, with an installed Rust toolchain (CI pins `1.98.1`):

```sh
cargo test --workspace --locked
cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/static-crossing.json
cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/topology-broadphase.json
cargo run --locked -p dcc-compute-cli -- mesh swept examples/mesh/swept-reentry.json
cargo run --locked -p dcc-compute-cli -- mesh contact examples/mesh/contact-static-vf.json
cargo run --locked -p dcc-compute-cli -- mesh contact examples/mesh/contact-swept-vf.json
cargo run --locked -p dcc-compute-cli -- particles neighbors examples/particles/neighbor-query.json
```

The [agent cookbook](docs/agent-cookbook.md) includes calibrated synthetic
reference-projection and surface-correspondence inputs, success/refusal checks
for the implemented operations,
profile-specific builds, MCP discovery and an extension recipe. It requires no
external account or user asset. `dcc-compute mcp-serve` is a stdio child process,
not a network server. Only compiled capabilities are advertised. There is no
standalone `--help` or `--version` command at this revision; invoking without a
valid operation returns the JSON usage error (see the cookbook).

Run `dcc-compute capabilities` to list the operations and request schemas
compiled into the current binary. Use `-` for JSON on stdin. The
[shared client guide](bindings/README.md) covers Rust, C, C++17, Python
and Node.js. CLI and MCP use the same handlers. The material preset helper
is available via CLI/ABI only. A no-default-features build exposes no kernels.

See [mesh](docs/mesh-contract.md), [particles](docs/particle-contract.md),
[texture](docs/texture-contract.md) and [integration](docs/integration-architecture.md).
Native node integration and distribution remain tracked in [#2](https://github.com/dcc-mcp/dcc-compute/issues/2).
The existing Core mesh-ops [#3161](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161)
remains a separate host-integration gate.

The opt-in static broad-phase reference benchmark compares identical precomputed
AABBs and requires exact candidate-set equality:

```sh
cargo test --release -p dcc-compute-mesh spatial_benchmark -- --ignored --nocapture
```

This is a synthetic index microbenchmark, not end-to-end DCC or simulation speed.
License: MIT.
