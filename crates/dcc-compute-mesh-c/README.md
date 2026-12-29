# dcc-compute-mesh-c

Experimental versioned C ABI slice for `dcc_compute_mesh::inspect` only.

## Scope

- Wraps the existing read-only `dcc_compute_mesh::inspect` implementation without duplicating geometry algorithms.
- Uses UTF-8 JSON byte spans (`input_ptr`, `input_len`) and returns the same `{"ok":true,"report":...}` / `{"ok":false,"error_code":"...","message":"..."}` envelope used by the CLI and MCP server.
- No Rust layout or panic crosses the FFI boundary (`#[repr(C)]` struct, `catch_unwind`).
- Does **not** alter `dcc-compute-mesh`, `dcc-compute-cli`, or feature-selective build profiles.
- Python 3.7, Node, plugin discovery, and native host node wrappers remain future slices.

## Ownership and limits

- Header: `include/dcc_compute_mesh_c.h` (C99/C11 and C++17 `extern "C"` compatible).
- ABI version: query `dcc_compute_mesh_c_abi_version()` and pass it to `dcc_compute_mesh_c_inspect_json`. Currently `1`.
- Maximum input bytes: query `dcc_compute_mesh_c_max_input_bytes()`. Currently `16 * 1024 * 1024` (16 MiB).
- Anti-amplification snapshot bounds (checked before calling `dcc_compute_mesh::inspect`, returning `DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE` when exceeded):
  - `DCC_COMPUTE_MESH_C_MAX_ID_BYTES = 256` UTF-8 bytes per `revision`, `object.id`, `vertex.id`, `face.id`, or `face.component_id`.
  - `DCC_COMPUTE_MESH_C_MAX_OBJECTS = 4096`.
  - `DCC_COMPUTE_MESH_C_MAX_VERTICES = 100000` (total across all objects).
  - `DCC_COMPUTE_MESH_C_MAX_FACES = 100000` (total across all objects).
- Output buffers are **not** guaranteed to be NUL-terminated; read `buf.len` bytes from `buf.data`.
- Release every populated buffer with `dcc_compute_mesh_c_buffer_free(&buf)`. Calling it with `NULL`, a zeroed struct, or an already-freed struct is a safe no-op.

## Error codes

| Code | Name | Meaning |
| --- | --- | --- |
| `0` | `DCC_COMPUTE_MESH_C_OK` | Success; `out_buffer` contains `{"ok":true,"report":...}` |
| `1` | `DCC_COMPUTE_MESH_C_ERR_NULL_POINTER` | `out_buffer` or `input_ptr` was null |
| `2` | `DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH` | Requested ABI version != runtime version |
| `3` | `DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8` | Input bytes were not valid UTF-8 |
| `4` | `DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE` | `input_len > dcc_compute_mesh_c_max_input_bytes()` |
| `5` | `DCC_COMPUTE_MESH_C_ERR_INVALID_JSON` | JSON failed to parse as `dcc_compute_mesh::Snapshot` |
| `6` | `DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT` | Empty input or rejected by `dcc_compute_mesh::inspect` |
| `7` | `DCC_COMPUTE_MESH_C_ERR_SERIALIZE` | Output JSON serialization failed |
| `8` | `DCC_COMPUTE_MESH_C_ERR_PANIC` | Rust panic caught at the FFI boundary |

## Schema and numerical boundary

The input and output JSON schemas match `crates/dcc-compute-cli/schemas/mesh-inspect.json` and `dcc_compute_mesh::inspect`:

- World-space triangle surface checks only (`topology`, `normals`, `static_contact`, `broad_phase`).
- Ordinary `f64` reference predicates with explicit `tolerance_m` (> 0, finite), `unit` (`meters`, `centimeters`, `millimeters`), and caller-supplied `revision` and stable IDs.
- No enclosed-volume containment, no physical penetration depth, and no geometry repair. `uncertain` is not clean.

## Build and run C/C++ consumers

```sh
cargo build -p dcc-compute-mesh-c --release --locked
cc -std=c11 -Wall -Wextra -Werror -Icrates/dcc-compute-mesh-c/include \
  crates/dcc-compute-mesh-c/examples/consumer.c -o target/consumer_c
c++ -std=c++17 -Wall -Wextra -Werror -x c++ -Icrates/dcc-compute-mesh-c/include \
  crates/dcc-compute-mesh-c/examples/consumer.c -o target/consumer_cpp
```

Run with the built shared library and positive fixture:

```sh
# Linux
target/consumer_c target/release/libdcc_compute_mesh_c.so examples/mesh/static-crossing.json
# macOS
target/consumer_c target/release/libdcc_compute_mesh_c.dylib examples/mesh/static-crossing.json
# Windows
target/consumer_c target/release/dcc_compute_mesh_c.dll examples/mesh/static-crossing.json
```

The consumer program verifies:
- Positive inspection (`triangle_crossing` present, JSON envelope printed to stdout for CLI/MCP parity comparison)
- Repeated deterministic calls and idempotent paired frees
- Negative cases: ABI version mismatch, null pointers, empty input, oversized input, malformed JSON, invalid UTF-8, and unsupported `schema_version` (also see `examples/malformed-schema.json`).

The repository also includes a Python `ctypes` consumer and a Node.js CLI JSON
bridge under `examples/interop`. The Python example uses this C ABI directly.
The Node.js example intentionally uses the existing CLI boundary until a real
consumer justifies a separately distributed N-API package.
