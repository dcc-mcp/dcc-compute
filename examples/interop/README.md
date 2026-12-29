# Cross-language consumers

These examples invoke the same read-only mesh inspection contract through the
published Rust artifacts. They are smoke consumers, not duplicate algorithms.

Build the shared library and CLI from the repository root:

```sh
cargo build -p dcc-compute-mesh-c --release --locked
cargo build -p dcc-compute-cli --release --locked
```

Run the C ABI from Python 3.7 or newer:

```sh
python examples/interop/consumer.py \
  target/release/dcc_compute_mesh_c.dll \
  examples/mesh/static-crossing.json
```

Run the same fixture from Node.js 18 or newer through the CLI JSON bridge:

```sh
node examples/interop/consumer.mjs \
  target/release/dcc-compute.exe \
  examples/mesh/static-crossing.json
```

On Linux and macOS, substitute the shared-library suffix and executable path
produced by Cargo. The JSON envelope, stable IDs, units and revision are the
same across Rust, C, C++, Python, Node.js and MCP. The Python example uses the
versioned C ABI directly. Node.js intentionally uses the CLI bridge until a
real consumer justifies a separately distributed N-API package.
