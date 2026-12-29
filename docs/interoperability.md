# Platform-neutral interoperability

The computation kernels live in Rust crates with no DCC host dependency. The
Rust SDK is the source of truth. The CLI, MCP stdio server, C ABI and language
examples call that SDK instead of copying an algorithm into each transport.

## Current boundaries

See [binary conventions and client examples](../bindings/README.md). The
operation table backs Rust JSON dispatch, MCP discovery, the CLI and the
versioned C ABI. Call compiled operations via C++17 or Python ctypes, or run
the same executable from Node.js. Check `capabilities` before dispatch.
The older three-field mesh-only C ABI remains available for inspect.

A Windows x64 release measurement at the introduction of the generic ABI
used a fresh target directory, installed Rust 1.98.0 and cached sources.
Mesh alone built in 18.64 seconds including the tool wrapper. Its CLI was
1,290,752 bytes and the DLL 1,171,968 bytes, excluding debug symbols. Direct
dependencies were mesh, serde and serde_json. It listed six mesh commands
and refused particles. The three-domain CLI was 1,572,864 bytes and DLL
1,454,592 bytes. With the mesh DLL loaded, 200 sequential Python 3.7.9
ctypes calls on static-crossing.json (including JSON conversion) had
P50 0.053 ms and P95 0.079 ms after one warm-up. Re-measure for each target
and workload.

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
