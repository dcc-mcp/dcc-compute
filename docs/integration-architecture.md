# Integration architecture

A domain crate owns each algorithm. It accepts explicit values, validates
its numerical domain and returns an owned report. A transport may convert
bytes, deserialize a request, select the registered handler and serialize
the result. It may not reconstruct a scene, repair input or implement an
alternative solver.

## Boundaries

| Layer | Responsibility | Source |
| --- | --- | --- |
| Domain crates | Typed math, budgets, units, uncertainty, stable IDs and revision | [Workspace](../Cargo.toml) |
| Operation registry | Feature, callable handler, schema, example and node specification | [Registry](../crates/dcc-compute-cli/src/lib.rs) |
| Transports | UTF-8 files or stdin, MCP frames, counted native buffers | [CLI](../crates/dcc-compute-cli/src/main.rs), [MCP](../crates/dcc-compute-cli/src/mcp.rs), [ABI](../crates/dcc-compute-cli/src/ffi.rs) |
| Clients | Selecting an explicit binary, owning buffers and interpreting results | [Bindings](../bindings/README.md) |
| Host adapter | Read evaluated data, retain source identity, authorize edits and verify saved assets | [Geometry Nodes example](../examples/blender/distance_group.py) |
| Provider adapter | Discover a supported backend and run approved work with budgets | [Denoising](denoise-provider.md) |

## Selection and versioning

The CLI package enables mesh, particles and texture by default. The scene,
motion, render and media crates are optional. A domain name may differ
from its feature, so read the feature on each entry. With no features the
registry has zero callable operations. Disabled operations return an
explicit error. Use the [deployment guide](deploy.md) to verify dependency
trees, build size and independently installed clients.

Version these contracts separately.

- ABI version describes the calling convention, status and buffer lifetime.
- Operation version describes request and result semantics. Respect nested
  schema and recipe algorithm versions where present.
- A node descriptor version describes how an adapter locates input and
  result ports. The kernel never schedules a host evaluation.
- A plugin manifest version describes a separately approved executable.
  Its availability is independent of compiled backend operation discovery.

Preserve unknown additive output fields. Incompatible semantics need a
new version or an explicit unsupported result. An ABI mismatch must fail
before reading application data. [Interoperability](interoperability.md)
covers ownership and cross-language verification.

## Host transactions

1. Capture an authorized snapshot, its source revision, stable identities,
   unit scale, coordinate system and frame. Check for missing required
   attributes and unsupported topology during extraction.
2. Select a compiled operation and validate the response against its contract.
   A successful call may report unknown, unreliable or partial values.
3. Recheck the target revision before a write. Preserve the source. Apply
   only supported fields to a separate object or an authorized undoable edit.
4. Re-evaluate, save and reopen. Verify IDs, references, physical error and
   editability independently. Store native projects and recordings outside
   version control.

The [Blender example](node-ports.md) demonstrates explicit distance
evaluation followed by an editable native modifier. Other hosts still need
their own adapter and evidence. A cache belongs to the host. Key it by
kernel build, operation version and canonical computational inputs.
Discard stale or failed results. Keep display layout and timing samples
outside reuse decisions.

## Extensions

Use [explicit stdio registration](../examples/extensions/README.md) for
a trusted external operation. Current conformance tests cover the checked
manifest, executable digest, bounded value ports and timeout handling.
This is a local trust decision, without a sandbox for hostile code.
Do not scan the environment for executables or load plugin libraries
implicitly. Keep process lifetime and authorizations in the existing host
router. No additional scheduler, scene registry or graph editor is needed.

Feature changes must pass the [cookbook](agent-cookbook.md) and
[CI matrix](../.github/workflows/checks.yml). Manually verified local
host support does not imply a release or registration in
[Core](https://github.com/dcc-mcp/dcc-mcp-core/issues/3161).
