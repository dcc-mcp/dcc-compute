# dcc-compute

Host-neutral Rust kernels for geometry, animation, simulation and media.
Run one operation on explicit data and receive a report or a new editable
result. A host adapter owns scene reads and writes. The SDK uses a
versioned JSON ABI. Pin a release and discover its installed operations
before use.

Download the [latest SDK](https://github.com/dcc-mcp/dcc-compute/releases/latest)
for Windows or Linux x86-64. Choose the full or mesh-only archive, or use
the offline source kit to rebuild from Rust. See the
[release and verification guide](docs/deploy.md#sdk-releases).

## Start here

```sh
vx cargo run --locked -p dcc-compute-cli -- capabilities
vx cargo run --locked -p dcc-compute-cli -- mesh distance examples/mesh/distance.json
vx cargo run --locked -p dcc-compute-cli --all-features -- render compare examples/render/compare.json
```

The distance example follows a folded strip. The far end is 1 cm away in
space and 4.01 m away along its edges. It stays outside the 1.2 m selection.
The [cookbook](docs/agent-cookbook.md) checks every compiled operation
against a real CLI and stdio MCP child. No account or user asset is needed.

| Goal | Entry point |
| --- | --- |
| Find an algorithm and its limits | [Capability map by issue](docs/capabilities.md) |
| Call from Rust, C, C++, Python or Node.js | [Client examples](bindings/README.md) and [ABI](docs/interoperability.md) |
| Deploy selected features and clients | [Build, relocate and verify](docs/deploy.md) or [export offline Rust sources](docs/deploy.md#offline-rust-source-kit) |
| Add an independent extension | [Trusted stdio example](examples/extensions/README.md) |
| Author a native host graph | [Node ports and Blender Geometry Nodes](docs/node-ports.md) |
| Extend a core operation | [Architecture](docs/integration-architecture.md) and [conformance](docs/agent-cookbook.md#add-a-kernel) |

## Profiles

The default CLI has `mesh`, `particles` and `texture`. The mesh feature
also provides geometry-based rig, strand and scatter operations. Texture
includes material semantics. Add `scene`, `motion`, `render` and `media`
as needed. Use `--no-default-features` for an empty registry or add
`--features mesh` for a geometry-only build. A media plan requires a
separate provider to execute. No transport loads host plugins automatically.

Use `dcc-compute mcp-serve` for read-only stdio calls. Operations that have
no advertised tool, such as `texture preset`, remain available by CLI and
ABI. The older `dcc-compute-mesh-c` inspection library still has its own
header, symbols and release rules. Integration with the
[Core host adapter](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161)
has a separate verification process.

Optional `cloth` exposes [orthotropic membrane mechanics](docs/cloth.md) without enabling the mesh transport catalogue.

Optional `soft-body` adds [tetrahedral elastic response and mapped skin](docs/soft-body.md).

Optional `rigid` adds [rigid sphere contacts and breakable bonds](docs/rigid.md).

Optional `volume` adds [tiled gas transport and pressure projection](docs/volume.md).

## Development

```sh
vx cargo fmt --all -- --check
vx cargo test --workspace --locked
vx cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
```

The [mesh](docs/mesh-contract.md), [particle](docs/particle-contract.md)
and [texture](docs/texture-contract.md) contracts document numerical
conventions and baseline fixtures. An opt-in static broad-phase benchmark
checks exact equality on precomputed AABB candidate sets.

```sh
vx cargo test --release -p dcc-compute-mesh spatial_benchmark -- --ignored --nocapture
```

[MIT license](LICENSE)
