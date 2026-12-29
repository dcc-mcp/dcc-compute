# Integration architecture: independent compute modules (proposal)

Status: proposed interface direction; tracked in
[architecture issue #2](https://github.com/dcc-mcp/dcc-compute/issues/2). The mesh,
particle and texture reference kernels, native Rust SDKs, feature-selective
unified CLI and nine read-only stdio MCP tools are implemented in the default
profile. The mesh C ABI is an experimental inspect slice, with Python and
Node.js consumer examples over the same contract.
This
document does not declare a packaged C++, Python or Node SDK, general DLL
coverage, plugin loading,
rigging, motion, simulation or media production ready.

## One kernel, independent consumers

Keep a Rust workspace of concrete computation modules. Each module owns its
versioned typed input, result, units, capability description and deterministic
tests. Implement an operation once in its module; the SDK, CLI, MCP and future
bindings all call that implementation and return the same receipt. Adapters
own host data extraction and explicit scene editing. Compute APIs consume
caller-supplied snapshots; never invent a host scene or silently repair it.

Compile only the modules a consumer needs. Cargo features `mesh`, `particles`
and `texture` select actual dependencies; default enables all three. Mesh-only
advertises six tools,
particles-only one, and the transport-only profile none. Discovery lists only
compiled operations. No placeholder tools for missing capabilities, no
per-module agent/session manager. Establish artifact size, dependency closure,
cold startup and fixture timings for mesh-only before comparing a broader
profile. Unsupported operations must return a typed error rather than silently
load another module.

## Versioned native ABI

The experimental `dcc-compute-mesh-c` crate ships a separately versioned
C-compatible `cdylib` slice for read-only mesh inspection. The following is the
boundary contract. It is not a claim that every mesh operation has an ABI
export yet:

- An ABI-version query and compiled-capability query identify the binary and
  compatible schema revisions before any invocation. A mismatched requested
  ABI or schema is an explicit refusal.
- An invocation accepts a declared operation and caller-owned UTF-8 request
  bytes with explicit lengths; no implicit file access. It returns status
  codes and a structured result/error buffer with explicit length. Document
  nullability, byte encoding, integer widths, alignment, lifetimes and
  calling convention. The caller owns input until the synchronous call
  returns; only the library's matching free operation releases a library
  output buffer. No Rust allocator, Rust enum layout, Vec, String or panic
  may cross the ABI.
- These stateless calls need no context handle. If a future module requires
  a handle for a large stateful computation, define its create/use/release,
  ownership, thread-safety and versioning separately; no global implicit
  state or cross-module session assumptions.
- C++ should have a small RAII wrapper over the C ABI and buffer lifecycle.
  Python can use subprocess JSON or ctypes for Python 3.7 compatibility;
  PyO3/abi3 is an optional modern distribution with its minimum explicitly
  tested, not a reason to drop Python 3.7 consumers. Optional Node.js N-API
  bindings should use the same operation contract and explicit ownership.
  None of these wrappers should implement geometry again.

Acceptance per binding: build a real library/artifact, invoke both successful
and malformed fixture inputs independently, compare normalized receipts to
Rust SDK/CLI/MCP, verify version mismatch, ownership/free, error codes and
repeated calls. Test target architectures and applicable real runtime
versions (including Python 3.7 subprocess/ctypes). Record dependencies, bytes
and timings; no ABI claim from only compilation.

## Third-party capability extension (future)

Begin with an out-of-process plugin manifest specifying stable plugin and
operation IDs, version and ABI/schema compatibility, executable entry
point/transport, typed input/output schemas and side-effect annotations.
Use an explicit trusted executable/configuration and provenance policy;
never discover and execute an arbitrary downloaded or untrusted DLL. A plugin
can exchange versioned JSON through CLI or MCP without introducing an
independent scheduler, registry of host scenes, or session engine.
Discovery exposes only successfully validated, available, enabled capabilities.

Acceptance: implement one independently authored sample plugin using the
published contract; invoke it through an explicit opt-in out-of-process
adapter and compare its fixture receipt, reject manifest/version/schema
mismatch, missing implementation, and unavailable or unapproved executable.
Verify a feature-minimal build has no dependency on that plugin or unrelated
computation modules. Do not ship an auto-loader or capability stub before
this gate.

## Operation and graph contracts (extension direction, not a shipped runtime)

The existing CLI/MCP schemas are the public request boundary for implemented
operations. Reuse those schema files; do not maintain duplicate transport
schemas. A new operation has a stable domain/operation ID, declared version,
input and result schemas, feature membership, resource/precision policy and
side-effect declaration. Add one implementation with deterministic fixtures
and explicit unsupported/invalid responses, then call it through the SDK,
CLI and MCP registrations. Check discovery and refusal in all four profiles.

A future graph/node adapter should map typed inputs and outputs to ports with
stable IDs, units, coordinate space, revision and ownership. Document whether
ports carry an immutable value or an owned result; keep errors and partial or
uncertain statuses separate from successful data. Validate a graph at its
boundary, and refuse incompatible feature/schema/ABI versions rather than
silently substituting tools. Preserve unknown additive fields when forwarding
compatible receipts; incompatible semantics require a new version and explicit
migration. Host edit nodes must be separately authorized by the host adapter,
with input revision/target readback and undo or a new asset; a Compute receipt
is not authorization to mutate a live scene. This is an acceptance direction
for [#2](https://github.com/dcc-mcp/dcc-compute/issues/2), not a node editor,
plugin loader, or scheduler supplied by this workspace.

## Delivery and integration gates

1. Maintain Rust/CLI/MCP reference fixture parity and explicit errors; run the [agent cookbook](agent-cookbook.md) against a pinned build and keep capability counts/schema checks current.
2. Independently verify real Blender/Maya snapshot identity and readback via
   existing Core mesh-ops adapter paths, and robust numerical oracle coverage.
3. Add a small actual ABI/binding and validate it with the existing capability-selective build gate in
   dedicated reviewed changes; measure, do not extrapolate.
4. Add an opt-in out-of-process plugin example. Larger algorithms remain
   separate modules once implemented and measured.
