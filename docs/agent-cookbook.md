# Agent and extension developer cookbook (schema 1)

This guide covers the experimental workspace at a caller-pinned source revision
(workspace version `0.0.0`).
Use a pinned source build; no packaged stable ABI or external SDK is assumed.
The executable examples below are a smoke recipe, not a claim that every
command was run on a real DCC host. The source revision's existing Compute checks run
[52136460687](https://github.com/dcc-mcp/dcc-compute/actions/runs/52136460687)
(attempt 2) passed Linux, Windows, macOS and repository contract. Running the
new cookbook against its exact binary remains a separate acceptance check.

## 1. Build one capability profile

Run from the repository root with the CI-tested Rust `1.98.1` toolchain. Use
separate target directories when retaining multiple profiles. These are the
actual Cargo features (not runtime names or a plugin selector):

```sh
cargo build --locked -p dcc-compute-cli --release --target-dir target/docs-both
cargo build --locked -p dcc-compute-cli --release --no-default-features --features mesh --target-dir target/docs-mesh
cargo build --locked -p dcc-compute-cli --release --no-default-features --features particles --target-dir target/docs-particles
cargo build --locked -p dcc-compute-cli --release --no-default-features --target-dir target/docs-none
```

The executable is `target/docs-<profile>/release/dcc-compute` (append `.exe`
on Windows). The CLI has positional subcommands, not a dedicated `--help` or
`--version` switch. With no arguments it exits 2, returning one JSON error on
stderr containing the usage message. MCP initialize returns `serverInfo`
with version `0.0.0`; retain your pinned commit or artifact digest with results.
There is no installed host discovery, user account or environment setup in
these commands.

| CLI arguments (after executable) | MCP tool | Feature | Authoritative schema file in `crates/dcc-compute-cli/schemas/` |
| --- | --- | --- | --- |
| `mesh inspect input.json` | `compute_mesh_ops__inspect_quality` | mesh | `mesh-inspect.json` |
| `mesh swept input.json` | `compute_mesh_ops__inspect_swept_primitives` | mesh | `mesh-swept.json` |
| `mesh contact input.json` | `compute_mesh_ops__query_contacts` | mesh | `mesh-contact.json` |
| `mesh reference-projection input.json` | `compute_mesh_ops__project_reference` | mesh | `mesh-reference-projection.json` |
| `mesh correspondence input.json` | `compute_mesh_ops__query_surface_correspondence` | mesh | `mesh-correspondence.json` |
| `particles neighbors input.json` | `compute_particle_ops__inspect_neighbors` | particles | `particle-neighbors.json` |

Tools/list counts: default = 9; mesh-only = 6; particles-only = 1; none = 0.
An unavailable compiled domain reports an explicit error rather than silently
loading another module. The schema files, `tools/list` and typed Rust boundary
are the sources of truth; this table is checked by the smoke recipe below.

## 2. CLI receipts and actual synthetic operations

Use the executable in the profile directory, or substitute
`cargo run --locked -p dcc-compute-cli --` for `dcc-compute` to use the default
build. For example:

```sh
dcc-compute mesh inspect examples/mesh/topology-broadphase.json
dcc-compute mesh swept examples/mesh/swept-reentry.json
dcc-compute mesh contact examples/mesh/contact-static-vf.json
dcc-compute mesh contact examples/mesh/contact-swept-vf.json
dcc-compute particles neighbors examples/particles/neighbor-query.json
dcc-compute particles neighbors examples/particles/budget-reject.json
```

On success stdout is one compact `{"ok":true,"report":{...}}` JSON object;
findings/partial/uncertain states belong to the report and do not imply that
its input is invalid. On invalid or unsupported request, exit 2, no successful
stdout, stderr `{"ok":false,"error_code":"invalid_or_unsupported_input","message":"..."}`.
The message is diagnostic text, not a stable enum. A host should not interpret
nonzero exit as a result to apply. The last command is an intentional budget
refusal. Other refusal cases below mutate only temporary fixture copies to
schema version 99, preserving the originals. Use the supplied smoke recipe to
create the calibrated projection input and invoke its actual CLI operation.

Expected fields (source contract, not a substitute for the full receipt):

- `mesh inspect`: topology fixture has 7 input vertices, 5 faces, 3 valid faces,
  3 indexed components including the isolated vertex, 3 broad-phase candidates,
  `pairs_checked=0`. Duplicate/invalid/degenerate are separately counted.
- `mesh swept`: four explicit intervals; the first is `contact_or_grazing`,
  the second `separated_reference`, then the same pair re-enters contact.
- `mesh contact`: static vertex on triangle is `coplanar_overlap`. Swept fixture
  is a linear crossing with analytic contact time 0.5, and reports intervals
  in `[0,1]`, distance, uncertainty and evaluation count.
- `mesh reference-projection`: 100x100 calibrated synthetic square, 1,600
  reference, candidate and intersection pixels, IoU 1.0, no extra/missing pixels.
- `mesh correspondence`: the checked-in fixture returns one `matched`, one
  `ambiguous` seam result with two stable face identities, and one `unmapped`
  max-distance refusal. The result also reports physical distance, barycentric
  coordinates and indexed candidate counts.
- `particles neighbors`: rows in requested original ID order 90,100,5;
  neighbors for 90 are 2,5,80; ID 100 is empty. Exact radius inclusion and
  distinct coincident IDs are intentional.

## 3. MCP stdio: discovery and payloads

Launch the selected executable with `mcp-serve`; input and output are compact
UTF-8 newline-delimited JSON-RPC frames. The child accepts no arbitrary host
query, file pathname, raw image, network request or command execution. After
initialize, check the negotiated protocol, then send
`notifications/initialized`. Use `tools/list` to discover compiled operations
and their `inputSchema`. For `tools/call`, set `params.name` and inline the
fixture JSON object as `params.arguments` (not a path or a wrapper object).

- Supported protocol versions: 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05.
  Unsupported requested version returns the highest supported; a client must
  decide compatibility before proceeding. The smoke checks 2025-11-25.
- `result.content[0].text` contains the same JSON body as the CLI. On the two
  newer protocols, `result.structuredContent` is the same object; older
  protocols are text-only. `result.isError=true` means typed input refusal.
  Unknown/disabled tool is JSON-RPC `-32602`, not a successful empty report.
- One frame limit 4 MiB; no pagination cursor, streaming job, async task,
  persistent scene registry or network service. The child exits on EOF.
  Host callers should own bounded subprocess lifetime and use library bulk APIs
  for large queries instead of increasing transport limits.

### Copy-pastable executable smoke (Python standard library 3.7+)

Save the following code as `docs_smoke.py` in a disposable directory or in the
repository root, then run it **from the repository root**. It is a subprocess
consumer, not a new Python SDK, and requires an actual pinned executable.
For Windows use the `.exe` path. The script creates calibrated and negative
JSON fixtures in a temporary directory, runs every enabled CLI operation and
MCP tool through the real executable, compares the returned schemas with the
checked-in files, and checks disabled tools in the other profiles. It does not
write any project or scene file.

```python
import copy
import json
import pathlib
import subprocess
import sys
import tempfile

exe = str(pathlib.Path(sys.argv[1]).resolve())
profile = sys.argv[2]
assert profile in ("both", "mesh", "particles", "none")
root = pathlib.Path.cwd()
mesh = profile in ("both", "mesh")
particles = profile in ("both", "particles")
schema_dir = root / "crates/dcc-compute-cli/schemas"

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def run(args):
    return subprocess.run([exe] + args, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=30)

def check_report(op, report):
    if op == "inspect":
        assert report["input_vertices"] == 7 and report["input_faces"] == 5
        assert report["evaluated_valid_faces"] == 3 and report["pairs_checked"] == 0
        assert report["components"]["component_count"] == 3
        assert report["broad_phase"]["candidate_pair_count"] == 3
    elif op == "swept":
        rows = report["intervals"]
        assert len(rows) == 4 and rows[0]["status"] == "contact_or_grazing"
        assert rows[1]["status"] == "separated_reference"
        assert rows[0]["pair_id"] == rows[2]["pair_id"]
    elif op == "contact":
        assert report["kind"] == "coplanar_overlap"
    elif op == "reference-projection":
        assert report["status"] == "evaluated" and report["geometry_iou"] == 1.0
        assert report["reference_pixels"] == report["intersection_pixels"] == 1600
        assert report["candidate_pixels"] == 1600
        assert report["extra"]["pixel_count"] == report["missing"]["pixel_count"] == 0
    elif op == "correspondence":
        rows = report["results"]
        assert [row["status"] for row in rows] == ["matched", "ambiguous", "unmapped"]
        assert rows[0]["barycentric"] == [0.5, 0.25, 0.25]
        assert len(rows[1]["tie_face_ids"]) == 2
    elif op == "neighbors":
        rows = report["rows"]
        assert [row["source_id"] for row in rows] == [90, 100, 5]
        assert rows[0]["neighbor_ids"] == [2, 5, 80] and rows[1]["neighbor_ids"] == []

# Reproduce the calibrated square oracle in crates/dcc-compute-mesh/src/reference_projection.rs.
projection = {
    "schema_version": 1, "revision": "rev-1", "unit": "meters",
    "image_width": 100, "image_height": 100,
    "camera": {"focal_px": [1000, 1000], "principal_px": [50, 50],
               "position": [50, 50, -1000], "right": [1, 0, 0],
               "up": [0, -1, 0], "forward": [0, 0, 1],
               "calibration_id": "cam-synth-1"},
    "expected_calibration_id": "cam-synth-1",
    "scale_known": True, "camera_calibrated": True,
    "reference_mask": {"kind": "bboxes", "boxes": [[30, 30, 70, 70]]},
    "candidate_faces": [
        {"object_id": "obj", "face_id": "10",
         "vertices": [[30, 30, 0], [70, 70, 0], [70, 30, 0]]},
        {"object_id": "obj", "face_id": "11",
         "vertices": [[30, 30, 0], [30, 70, 0], [70, 70, 0]]}],
    "provenance": "synthetic-oracle"
}

with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    proj = tmp / "projection.json"
    proj.write_text(json.dumps(projection), encoding="utf-8")
    cases = [
        ("mesh", "inspect", "compute_mesh_ops__inspect_quality",
         "mesh-inspect.json", root / "examples/mesh/topology-broadphase.json", mesh),
        ("mesh", "swept", "compute_mesh_ops__inspect_swept_primitives",
         "mesh-swept.json", root / "examples/mesh/swept-reentry.json", mesh),
        ("mesh", "contact", "compute_mesh_ops__query_contacts",
         "mesh-contact.json", root / "examples/mesh/contact-static-vf.json", mesh),
        ("mesh", "reference-projection", "compute_mesh_ops__project_reference",
         "mesh-reference-projection.json", proj, mesh),
        ("mesh", "correspondence", "compute_mesh_ops__query_surface_correspondence",
         "mesh-correspondence.json", root / "examples/mesh/correspondence.json", mesh),
        ("particles", "neighbors", "compute_particle_ops__inspect_neighbors",
         "particle-neighbors.json", root / "examples/particles/neighbor-query.json", particles),
    ]
    request = lambda i, method, p: {"jsonrpc": "2.0", "id": i,
                                    "method": method, "params": p}
    messages = [request(1, "initialize", {
        "protocolVersion": "2025-11-25", "capabilities": {},
        "clientInfo": {"name": "docs-smoke", "version": "1"}}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        request(2, "tools/list", {})]
    receipts = []
    usage = run([])
    assert usage.returncode == 2 and not usage.stdout
    assert json.loads(usage.stderr)["error_code"] == "invalid_or_unsupported_input"
    for i, (domain, op, name, schema, path, enabled) in enumerate(cases, 3):
        before = path.read_bytes()
        args = load(path)
        result = run([domain, op, str(path)])
        messages.append(request(i, "tools/call", {"name": name, "arguments": args}))
        if not enabled:
            assert result.returncode == 2 and not result.stdout
            error = json.loads(result.stderr)
            assert error["error_code"] == "invalid_or_unsupported_input"
            assert "not enabled" in error["message"]
            receipts.append((i, None, None))
        else:
            assert result.returncode == 0, result.stderr
            receipt = json.loads(result.stdout)
            assert receipt["ok"] is True
            check_report(op, receipt["report"])
            bad = copy.deepcopy(args)
            if domain == "particles":
                bad["max_output_neighbors"] = 1
            else:
                bad["schema_version"] = 99
            bad_file = tmp / (op + "-refused.json")
            bad_file.write_text(json.dumps(bad), encoding="utf-8")
            fail = run([domain, op, str(bad_file)])
            assert fail.returncode == 2 and not fail.stdout
            error = json.loads(fail.stderr)
            assert error["ok"] is False and "report" not in error
            assert error["error_code"] == "invalid_or_unsupported_input"
            messages.append(request(i + 10, "tools/call", {"name": name, "arguments": bad}))
            receipts.append((i, result.stdout.decode("utf-8").rstrip("\r\n"), error))
        assert path.read_bytes() == before

    # Real stdio child, bounded invocation, EOF closes it. The initialized
    # notification produces no response. Match each response by JSON-RPC ID.
    wire = "".join(json.dumps(m) + "\n" for m in messages).encode("utf-8")
    server = subprocess.run([exe, "mcp-serve"], input=wire,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=30)
    assert server.returncode == 0, server.stderr
    replies = [json.loads(line) for line in server.stdout.splitlines()]
    by_id = {r["id"]: r for r in replies}
    assert len(replies) == len(by_id) == len(messages) - 1
    assert by_id[1]["result"]["protocolVersion"] == "2025-11-25"
    tools = {t["name"]: t for t in by_id[2]["result"]["tools"]}
    assert set(tools) == {name for _, _, name, _, _, yes in cases if yes}
    for _, _, name, schema, _, yes in cases:
        if yes:
            assert tools[name]["inputSchema"] == load(schema_dir / schema)
            assert tools[name]["annotations"]["readOnlyHint"] is True
    for i, text, error in receipts:
        if text is None:
            assert by_id[i]["error"]["code"] == -32602
            assert "not enabled" in by_id[i]["error"]["message"]
        else:
            body = by_id[i]["result"]
            assert body["isError"] is False
            assert body["content"][0]["text"] == text
            assert body["structuredContent"] == json.loads(text)
            bad = by_id[i + 10]["result"]
            assert bad["isError"] is True and bad["structuredContent"] == error
    print(profile, "tools", sorted(tools), "CLI/MCP contract passed")
```

Example smoke invocations with all four already-built executables:

```sh
python docs_smoke.py target/docs-both/release/dcc-compute both
python docs_smoke.py target/docs-mesh/release/dcc-compute mesh
python docs_smoke.py target/docs-particles/release/dcc-compute particles
python docs_smoke.py target/docs-none/release/dcc-compute none
```

The smoke assertions above are intended to be run on the pinned binary, not
reported as passed when only the Markdown is inspected. Existing regression
coverage includes `crates/dcc-compute-cli/tests/mcp_contract.rs`,
`mesh_contract.rs`, mesh projection oracle tests and `crates/dcc-compute-particles/tests/neighbors.rs`.
In particular, projection's full CLI/MCP transport smoke is an explicit
additional gate rather than inferred from its Rust oracle and discovery test.

## 4. Native Rust usage vs planned bindings

Use the same typed operations with a local path dependency on the concrete
crate in a consumer workspace pinned to the exact repository revision. For
example the public `dcc_compute_mesh::{Snapshot, inspect}` accepts a schema-1
snapshot; `dcc_compute_mesh::sweep(SweepRequest)` accepts explicit intervals.
The typed contact APIs and `reference_projection::project_reference` are
listed in [mesh contract](mesh-contract.md); `dcc_compute_particles::inspect_neighbors`
uses `NeighborRequest`. Deserialization from a file is the consumer's explicit
boundary, not a kernel responsibility. One minimal Rust inspection pattern:

```rust
let snapshot: dcc_compute_mesh::Snapshot = serde_json::from_str(raw_json)?;
let report = dcc_compute_mesh::inspect(snapshot)?;
let receipt = serde_json::to_value(report)?;
```

Here `raw_json` is the caller's known fixture string and this snippet belongs
in a Rust function returning a compatible `Result`; it is not a Cargo
subcommand. The Rust library tests exercise these APIs directly. SPH/XPBD and
explicit checkpoints are native library-only surfaces; see the domain
contracts, do not call a nonexistent `particles sph`, `mesh xpbd`, or MCP tool.
Rust is the current native SDK. Python 3.7+ and Node can consume the CLI via
subprocess JSON today; that is not a shipped binding package. Stable C/C++ ABI,
ctypes/N-API wrappers, plugin manifest/registration and graph/node execution
are future acceptance work, not installable features; see
[integration architecture](integration-architecture.md) and [#2 extension contract](https://github.com/dcc-mcp/dcc-compute/issues/2#issuecomment-8125674583).

## 5. Add a read-only operation: developer lifecycle

1. Define the actual domain feature, stable operation ID, versioned typed
   input/result, units, coordinate space/revision, IDs, uncertainty/limits,
   result ownership and refusal behavior. A graph adapter can map these to
   typed input/output ports; no graph runtime or plugin registry exists yet.
2. Implement once in the appropriate kernel. Validate external input at the
   boundary, then pass typed values. Add a synthetic positive fixture and an
   explicit negative (invalid version, unsupported case or resource limit).
   Preserve user data; don't implement scene extraction or modification here.
3. Add the versioned input schema under CLI `schemas/`; register the feature
   conditionally in `main.rs` and `mcp.rs` so discovery lists only the compiled
   implementation. Do not create a placeholder or duplicate algorithm in
   transport. Reuse receipt shape, annotations and the input schema. Add
   SDK/CLI/actual stdio parity, feature-disabled refusal, schema discovery and
   input-unchanged tests alongside existing contracts.
4. Update this guide and the domain docs with one callable fixture and one
   refusal, explicit coverage/uncertainty and evidence from the exact build.
   Run workspace fmt/test and feature-profile contract tests from `checks.yml`;
   run the smoke recipe on that binary. Add performance claims only after
   same-input correctness and bounded measurement, not compiler success.
5. Treat additive compatible report fields as extensions: consumers retaining
   receipts should preserve them. Semantic/schema/ABI-breaking changes need
   explicit version and migration/rejection. For a future independent plugin,
   specify stable plugin+operation identity, version/compatibility, trusted
   explicit executable registration, schemas, side effects and conformance;
   reject unknown/missing/unapproved backends, not silently fall back. This is
   proposed work in #2, not an available loader.

For a real Blender/Maya/Houdini/other host, this is an **adapter recipe**, not
completed host acceptance: acquire a snapshot using the existing authorized
DCC/Core adapter, including stable source IDs, world-space evaluated geometry
and required units, keep immutable source revision, call Compute, then map
findings/results back only to that revision. Validate a fresh readback before
any separately approved host modification. Keep the original asset and
receipt; a proposed edit should produce a separately editable version or use
an explicit undoable host action. Native save/reopen, IDs, calibration, output
quality and actual application behavior must be verified in each supported
host before claiming integration. A static demo card or green library CI is
not proof of native DCC operation.
