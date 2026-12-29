# Platform-neutral interoperability

Use typed Rust APIs for in-process Rust applications. The CLI, read-only
MCP child and versioned C ABI dispatch through a single registry. Choose
the [profile and client](deploy.md) needed on each target.

## ABI 1

Use [dcc_compute.h](../crates/dcc-compute-cli/include/dcc_compute.h) with
the `dcc_compute_cli` shared library. The older `dcc_compute_mesh_c`
inspection library has a different entry point and owner type. Never mix
their headers, result slots or free functions.

1. Query `dcc_compute_abi_version()`. Pass version 1 to `dcc_compute_call`.
2. Supply a readable UTF-8 byte span and a separate zero-initialized
   `DccComputeBuffer` for each call. Keep input alive until return.
   The input limit is 16 MiB and the output limit is 64 MiB.
3. Copy exactly `len` bytes from a populated output, including an operation
   error. No terminator is promised. Release the original slot through
   `dcc_compute_free` from that same loaded library. Never release a copied
   pointer or unload the library before its buffers are freed.

| Status | Meaning |
| ---: | --- |
| 0 | Successful dispatch. Check report quality independently. |
| 1 | Null or invalid required pointer |
| 2 | ABI version mismatch |
| 3 | Input or output size outside the transport limit |
| 4 | JSON or operation refusal. Copy the populated error. |
| 5 | Internal failure |

Discover the registry with `{"command":"capabilities"}`. For ordinary
calls pass `domain`, `command` and an inline `arguments` object. For
example, supply the contents of [distance.json](../examples/mesh/distance.json)
as arguments to `mesh`, `distance`. Check [the client guide](../bindings/README.md)
for compiled C++17, Python ctypes and Node subprocess usage.

## Verification

[Parity tests](../bindings/tests/parity.py) use one checked-in fixture
per compiled command plus a refusal. All clients compare the same
envelope including IDs, units, revision, uncertainty and failure data.
The scene index's measured timings are checked separately. A record
that changes a supported numerical input requires fresh validation.

The [node descriptor](node-ports.md) is exposed by the same registry.
The [trusted extension example](../examples/extensions/README.md) runs
in a separately approved process. It requires explicit registration and
does not add arbitrary native libraries to the ABI.
