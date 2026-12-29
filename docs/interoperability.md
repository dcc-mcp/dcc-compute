# Platform-neutral interoperability

The computation kernels live in Rust crates with no DCC host dependency. The
Rust SDK is the source of truth. The CLI, MCP stdio server, C ABI and language
examples call that SDK instead of copying an algorithm into each transport.

## Current boundaries

| Consumer | Boundary | Ownership | Status |
| --- | --- | --- | --- |
| Rust | typed crate APIs | Rust values owned by the caller | available |
| CLI | versioned JSON stdin/files | process owns its buffers | available |
| MCP | JSON-RPC over stdio | one request and one response | available |
| C/C++ | `dcc-compute-mesh-c` C ABI | caller frees returned buffer with the paired function | experimental slice |
| Python | `ctypes` over the C ABI | Python owns copied input, ABI owns output until freed | example |
| Node.js | subprocess JSON bridge | child process owns transport buffers | example |
| Plugins | versioned manifest and executable/MCP entry point | plugin process owns its state | contract direction |

The C ABI uses fixed-width status codes, a `#[repr(C)]` buffer descriptor, an
explicit ABI version query, bounded input bytes, and a paired free function.
Rust panics are caught at the boundary. Rust layout types never cross the ABI.
The current slice exposes read-only mesh inspection only. A consumer must query
capabilities and refuse an operation that is not compiled into the selected
artifact.

## Plugin direction

Third-party extensions should begin as an out-of-process capability. A plugin
declares a manifest containing a contract version, operation IDs, input and
output schema references, executable or MCP entry point, supported platforms,
resource limits and provenance. The host validates the manifest before
invocation, passes a bounded request, and treats malformed, unsupported or
timed-out output as an explicit failure. Plugin code must not gain implicit
access to a DCC scene or load an untrusted in-process library.

An in-process ABI is a later optimization. It needs a real consumer, a stable
allocator and release rule, capability negotiation, crash isolation policy and
Windows/Linux ABI tests before it should be added.

## Compatibility rule

Every consumer compatibility test compares the complete structured envelope,
including `ok`, `error_code`, stable IDs, units, revision and bounded report
fields. It does not compare formatted log text. Inputs are read-only and carry
their schema version, source revision and unit convention.
