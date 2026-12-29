# Cross-platform JSON clients

See [local deployment](../docs/deploy.md) for a relocatable CMake package,
independent Python and Node.js folders, profile checks and a typed Rust example.
Use [the offline source kit](../docs/deploy.md#offline-rust-source-kit) for
builds without registry access. [Python, Node and native extensions](../examples/extensions/README.md)
run through an explicit, pinned package contract.

Use [node ports](../docs/node-ports.md) to discover input types, required
features, output projections and examples from the installed backend.
The Blender example authors an editable native group from a surface field.

Build once per target and profile, then distribute the selected binary and client.
The examples use [vx](https://github.com/loonghao/vx) to run Rust tools.
With the Rust toolchain already on PATH, omit the `vx` prefix.

```sh
vx cargo build --release --locked -p dcc-compute-cli --no-default-features --features mesh --target-dir target/mesh
target/mesh/release/dcc-compute capabilities
target/mesh/release/dcc-compute mesh correspondence - < examples/mesh/correspondence.json
```

Windows produces `dcc_compute_cli.dll` and `dcc_compute_cli.dll.lib` for MSVC,
Linux uses `libdcc_compute_cli.so` and macOS uses `libdcc_compute_cli.dylib`.
Append `.exe` on Windows. Select exact trusted binary paths and keep the source
revision with the resulting artifact. The native library embeds the same
operation table used by CLI and MCP. Rust can use typed kernel crates directly
or `dcc_compute_cli::invoke(domain, command, args)`.

## Rust

With the `mesh` feature, the CLI crate re-exports `ContactRequest` and
`ContactQuery`. The mesh crate provides `Snapshot` and `SweepRequest`.
Use Serde to forward one typed request as the operation's JSON arguments.

```rust
use dcc_compute_cli::{invoke, ContactQuery, ContactRequest};

let request = ContactRequest {
    schema_version: 1,
    query: ContactQuery::StaticEe {
        edge_a: [[0., 0., 0.], [1., 0., 0.]],
        edge_b: [[0.5, -1., 0.], [0.5, 1., 0.]],
        tolerance_m: 1e-5,
    },
};
let args = serde_json::to_value(&request).unwrap();
let response = invoke("mesh", "contact", args);
assert_eq!(response["ok"], true);
assert_eq!(response["report"]["min_distance_m"], 0.);
```

To send the same request by stdin, serialize `request` with
`serde_json::to_vec` and run `dcc-compute mesh contact -`.
The [contract tests](../crates/dcc-compute-cli/tests/mesh_contract.rs)
compare Rust and CLI results for inspection, sweeps and contacts.

## Python

```python
import json
from pathlib import Path
from bindings.python.dcc_compute import Compute
compute = Compute("target/mesh/release/dcc_compute_cli.dll")
data = json.loads(Path("examples/mesh/correspondence.json").read_text())
receipt = compute.invoke("mesh", "correspondence", data)
if receipt["ok"]:
    print([row["status"] for row in receipt["report"]["results"]])
```

The standard-library ctypes client raises on transport failure and returns
operation refusals as JSON. Python 3.7.9 was exercised on Windows. CI uses 3.12.

## Node.js

```js
import { invokeRaw } from "./bindings/node/dcc_compute.mjs";
import { readFileSync } from "node:fs";
console.log(invokeRaw("./target/mesh/release/dcc-compute",
    "mesh", "correspondence", readFileSync("examples/mesh/correspondence.json", "utf8")));
```

The client runs a synchronous CLI subprocess with a 30 second timeout. Use it
off the UI thread. Use `invokeRaw` with a lossless parser for large integer IDs.
The object helper uses JS numbers. Process failures throw.

## C11 and C++17

Include [dcc_compute.h](../crates/dcc-compute-cli/include/dcc_compute.h) and
link the library. The [C++ wrapper](cpp/dcc_compute.hpp) releases the slot with
the originating library even if copying the bytes throws.

```cpp
auto caps = dcc_compute::invoke(R"({"command":"capabilities"})");
auto bad = dcc_compute::invoke(R"({"domain":"mesh","command":"inspect","arguments":{}})");
assert(caps.status == 0 && bad.status == 4);
```

ABI 1 uses the platform C calling convention, a 32-bit unsigned ABI number,
counted UTF-8 input and a pointer/size_t output slot. Call
`dcc_compute_abi_version` first. Send one object with `domain`, `command` and
inline `arguments`, or the single discovery command above. CLI and C input
limit is 16 MiB, MCP input limit 4 MiB per line. The C output limit of 64 MiB
applies to serialized bytes only. Use trusted, bounded workloads. Status 0
or 4 returns a counted JSON envelope. Release any populated buffer before
reusing the slot. Never copy ownership or free with a different allocator.
The original mesh inspection ABI has a different layout and free function.

Discovery returns enabled operations, their version, input schema, and MCP
name where available. Domain schemas evolve independently of ABI version.
Check the domain report for units, source revisions and uncertainty.
See [the CI matrix](../.github/workflows/checks.yml) for compiler commands
and positive/negative parity tests.
