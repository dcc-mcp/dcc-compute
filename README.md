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

| Cargo CLI feature profile | MCP tools | Library-only capabilities |
| --- | ---: | --- |
| Default (`mesh`, `particles`) | 5 | Mesh AABB/mesh-contact/XPBD; particle index, WCSPH, checkpoints |
| `--no-default-features --features mesh` | 4 | Mesh AABB/mesh-contact/XPBD |
| `--no-default-features --features particles` | 1 | Particle index, WCSPH, checkpoints |
| `--no-default-features` | 0 | None in this CLI artifact |

See [mesh contract](docs/mesh-contract.md), [particle contract](docs/particle-contract.md)
and [integration architecture](docs/integration-architecture.md). Native host
registration, stable C/DLL ABI, packaged Python/Node/C++ bindings, plugins and
graph/node execution remain proposed work in [#2](https://github.com/dcc-mcp/dcc-compute/issues/2).
The existing Core mesh-ops [#3161](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161)
remains a separate host-integration gate.

The opt-in static broad-phase reference benchmark compares identical precomputed
AABBs and requires exact candidate-set equality:

```sh
cargo test --release -p dcc-compute-mesh spatial_benchmark -- --ignored --nocapture
```

This is a synthetic index microbenchmark, not end-to-end DCC or simulation speed.
License: MIT.
