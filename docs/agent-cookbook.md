# Agent cookbook

Use a trusted checkout and run from the repository root. Each operation
accepts an inline JSON value and returns one envelope. Domain code has
no implicit access to the active DCC scene. Inspect capabilities first.

## Build and verify a profile

The CLI binary is `dcc-compute` on Linux and macOS. Append `.exe` on
Windows. The examples below use a shell that accepts forward slashes.
Keep profile directories separate.

```sh
vx cargo build --locked --release -p dcc-compute-cli --target-dir target/default
vx python examples/smoke.py target/default/release/dcc-compute --features mesh particles texture

vx cargo build --locked --release -p dcc-compute-cli --no-default-features --features mesh --target-dir target/mesh
vx python examples/smoke.py target/mesh/release/dcc-compute --features mesh

vx cargo build --locked --release -p dcc-compute-cli --no-default-features --target-dir target/empty
vx python examples/smoke.py target/empty/release/dcc-compute --features

vx cargo build --locked --release -p dcc-compute-cli --all-features --target-dir target/full
vx python examples/smoke.py target/full/release/dcc-compute --features mesh particles texture scene motion render media cloth soft-body rigid volume
```

The [smoke program](../examples/smoke.py) reads the registry's fixture
paths and checks each valid input, an empty-object refusal, unchanged
fixtures, MCP discovery, node ports and tool annotations. It checks the
full CLI and MCP results except per-run scene timings. It also checks an
unknown tool. Run it without `--features` for discovery alone followed
by the same fixture tests. The expected counts for this revision are
shown below. Treat a deployed binary's catalogue as authoritative.

| Cargo features | Operations | MCP tools |
| --- | ---: | ---: |
| none | 0 | 0 |
| mesh | 15 | 15 |
| particles | 2 | 2 |
| texture | 7 | 6 |
| default | 24 | 23 |
| all | 33 | 32 |

## CLI receipts

```sh
vx cargo run --locked -p dcc-compute-cli -- capabilities
vx cargo run --locked -p dcc-compute-cli -- mesh inspect examples/mesh/static-crossing.json
vx cargo run --locked -p dcc-compute-cli -- mesh swept examples/mesh/swept-reentry.json
vx cargo run --locked -p dcc-compute-cli -- mesh contact examples/mesh/contact-swept-vf.json
vx cargo run --locked -p dcc-compute-cli -- mesh reference-projection examples/mesh/reference-contour.json
vx cargo run --locked -p dcc-compute-cli -- mesh correspondence examples/mesh/correspondence.json
vx cargo run --locked -p dcc-compute-cli -- particles neighbors examples/particles/neighbor-query.json
vx cargo run --locked -p dcc-compute-cli -- particles dynamics examples/particles/dynamics.json
vx cargo run --locked -p dcc-compute-cli -- texture preset examples/texture/preset.json
```

Substitute `-` for the fixture path to read UTF-8 JSON from stdin.
Success exits 0 with `{"ok":true,"report":...}` on stdout. A valid report
can still identify a collision, an unknown region, a failed quality gate
or an unmet target. Inspect that status before taking any action. A
disabled operation, invalid request or unsupported input exits 2 with a
JSON error containing `ok=false`, `error_code` and `message` on stderr.

The following command intentionally exceeds the neighbor output budget.
An application should surface the refusal and keep the source unchanged.

```sh
vx cargo run --locked -p dcc-compute-cli -- particles neighbors examples/particles/budget-reject.json
```

See the [capability map](capabilities.md) for the remaining domain
examples and quality limits. Read a request's complete schema before
changing units, input revision, frame, tolerance or visibility assumptions.

## MCP stdio

Start the selected executable with `mcp-serve`. Send one UTF-8 JSON-RPC
message per line. Begin with `initialize`, check the negotiated version
and send `notifications/initialized`. The supported protocols are
2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05. A client offered an
unfamiliar version should check compatibility before proceeding.

1. Read `tools/list`. Locate the exact tool name in the compiled registry.
   Each entry provides `inputSchema` and a versioned node descriptor.
2. Pass the fixture's contents as `params.arguments` to `tools/call`.
   No adapter path or wrapper object is needed.
3. Inspect `result.isError`. The two newer protocols expose
   `structuredContent` as well as the JSON string in `content[0].text`.
   An unknown or disabled tool returns JSON-RPC error `-32602`.
4. Close stdin. The server exits on EOF. Input frames are capped at 4 MiB.
   Use the native API for larger jobs. The CLI and counted ABI accept
   16 MiB input. The ABI also caps the serialized response at 64 MiB.

For batch applications, use the [client guide](../bindings/README.md),
[typed Rust example](../crates/dcc-compute-cli/examples/typed-distance.rs)
or [native graph adapter](node-ports.md). Verify stable IDs and revision
immediately before any write, preserve the original scene and reopen the
saved result. Use a calibrated camera and explicit uncertainty for image
comparisons. Archive native evidence separately from the source tree.

## Add a kernel

1. Define the smallest useful result. Record IDs, units, coordinate space,
   input revision, budget, uncertainty and supported attributes. Add a
   synthetic positive fixture and at least one negative before making a
   wider numerical claim.
2. Implement the typed function once in a domain crate. Verify against an
   independent reference. Bind it to a Cargo feature in the CLI package.
3. Add the input schema and a real example. Add one entry in
   [the registry](../crates/dcc-compute-cli/src/lib.rs) with the typed
   handler, feature, tool, node specification and example path. Reuse the
   CLI, MCP and ABI dispatch paths. Expose no placeholder tool.
4. Exercise enabled and disabled profiles, schema discovery, refusal,
   read-only inputs and numerical parity. Update the capability map,
   tests and performance notes. Run the workspace checks and the smoke
   program above. For a separate vendor executable see the
   [explicit extension contract](../examples/extensions/README.md).

Retain unknown additive output fields when forwarding a receipt. Breaking
input, semantic or ownership changes require a versioned migration or
explicit refusal. Keep host selection, filesystem access and editing in
the adapter.
