# Trusted extensions over stdio

Install by copying the two files in `surface-review/` into a host-owned
directory, preserving LF line endings. A local agent can inspect the package
without starting any code in it. Run from the checkout for this example.

```sh
vx python bindings/python/extension.py examples/extensions/surface-review/manifest.json 5e733c1bde193443c12cf14fa5ad59eb22f8a31fc36789051487648fca05d201
```

Add `route_for_review` as the final argument and supply this object on stdin.

```json
{"revision":"r1","query_ids":["p","q","r"],"statuses":["matched","ambiguous","unmapped"]}
```

Expect `accepted=["p"]`, `review=["q"]` and `unmapped=["r"]` in the report.
The adapter groups original query IDs from a correspondence report. The
result is a proposal. The host must check revision and retain ownership of
edits. Unknown statuses, duplicate IDs and inconsistent arrays fail. Run
`vx python bindings/tests/extension_contract.py PATH_TO_CLI` to exercise an
installed copy on an actual kernel result.

The caller selects one reviewed path and an independent digest from its
allowlist. The SHA-256 input concatenates the manifest byte length as an
unsigned 8-byte big-endian integer, the manifest bytes and the entry bytes.
Never accept the pin from an untrusted package. A new implementation requires
a newly approved pin. The host validates each invocation and runs a private
copy of exactly those bytes. Version 1 uses Python in isolated mode.
On Windows the runner uses the virtual environment's base interpreter to
keep the guest and the process handle under the same PID. This avoids
leaving the interpreter running after an output limit or timeout.
It propagates only OS/temp variables, no project credentials. There is no
automatic path search, native library loading or change to the main MCP server.

For version 1, use a reverse-domain plugin ID, one named operation and
`main.py`. Each input/output port map declares required scalar fields or
homogeneous arrays of string, integer, number or boolean. Names are lower-case
ASCII identifiers. Arrays have up to 16,384 entries. Strings are 1–256 UTF-8
bytes. One JSON object is written per process, maximum 1 MiB each way. The
input has protocol, operation, version and arguments. Output is the port
object alone on stdout. A nonzero exit, timeout (default 5 s), extra fields
or invalid JSON fail the invocation. The CLI wraps valid output in a standard
success envelope. An input mismatch yields exit 2 and `extension_refused`.

**Trust boundary.** Isolation separates the plugin from the host address space.
It is not an OS sandbox. A read-only declaration is a contract with reviewed
code. Only run trusted packages without subprocesses. Resource enforcement
beyond these transport bounds belongs to the host. No persistent session
or task scheduler is installed.

## Node and native guests

The same host also supports `dcc-compute/stdio-2` with `version` 2.
All port, revision, pin, timeout and read-only rules above still apply.
This adds two explicit runtime choices. The host is still a small Python
module or a subprocess that speaks JSON. Neither protocol registers code
in the kernel or the MCP catalog.

| Entry | Caller option | Package bytes | Example |
| --- | --- | ---: | --- |
| `main.py` (v1) | No additional option | 1 MiB | [Surface triage](surface-review/main.py) |
| `main.mjs` (v2) | `--node ABSOLUTE_NODE_EXECUTABLE` | 1 MiB | [Pose quality](weight-review/main.mjs) |
| `main.exe` on Windows, `main` elsewhere (v2) | `--native` | 16 MiB | [Card twist](card-review/src/main.rs) |

The entry size limits apply to a single file. Requests, responses and
manifests remain bounded to 1 MiB each. A package cannot supply runtime
arguments or the Node path. An integrator must trust the runtime executable,
its installation, the guest bytes and the operating system dependencies
separately. The pin covers only the manifest and the guest entry. Use
signed distribution and trusted installations as appropriate for the host.
A process boundary is not a security sandbox.

### Review fitted weights with Node

The [manifest](weight-review/manifest.json) names a single policy operation.
Pass only rows with a proposal. A peak that exceeds the caller's budget
or a regression goes to review. Other rows are classified as improved or
unchanged. This decision does not apply the proposal. Preserve IDs as
strings and keep integer fields within the exact JavaScript range.

```sh
python bindings/python/extension.py examples/extensions/weight-review/manifest.json 856f73bbcb192ff844622fee5d8b2c364322b67de40bf697e4421c2d4c5992a8 review_fit --node ABSOLUTE_NODE_EXECUTABLE
```

For example, send the following object on standard input.

```json
{"revision":"sample","ids":["heel","edge"],"before_m":[0.002,0.005],"after_m":[0.001,0.004],"peak_m":[0.001,0.009],"limit_m":0.008}
```

Expect `heel` under `improved` and `edge` under `review`.

### Review a hair-card result in a compiled process

Build this independent example package in its own target directory. Its
only direct dependency is the JSON codec. Reusing an SDK build directory
for a different feature selection can overwrite its shared library.
Stage the executable for
the intended OS and architecture into a new directory. Append `.exe` to
the build path on Windows. [Staging](stage_card.py) prints a digest for
inspection. It never adds the package to a trust store. Approve the pin
independently after review of the build and the installed manifest.

```sh
vx cargo build -p card-review --release --locked --target-dir target/guest
python examples/extensions/stage_card.py target/guest/release/card-review NEW_DIRECTORY
python bindings/python/extension.py NEW_DIRECTORY/manifest.json APPROVED_PIN
python bindings/python/extension.py NEW_DIRECTORY/manifest.json APPROVED_PIN review_twist --native
```

The last command reads a revision, increasing sample times, angle errors
and a threshold from standard input.

```json
{"revision":"ribbon-1","times_s":[0.1,0.2,0.3],"errors_deg":[0,9,3],"limit_deg":5}
```

The response reports one flagged sample, a peak of 9 degrees at 0.2 s
and the original revision. The [C++ example](anchor-review/main.cpp) uses
the same process contract without depending on the Rust ABI.
Build a standalone executable with system dependencies available in the
host's restricted child environment. No adjacent data files are copied.

The Python API uses `invoke(..., node=trusted_path)` or
`invoke(..., allow_native=True)`. The
[integration tests](../../bindings/tests/guest_contract.py) run both
guests on real reports, verify malformed and untrusted inputs fail, and
check both the module and command-line paths.

### Compare two attachment reports in C++17

The optional [anchor-review](anchor-review/manifest.json) guest compares two
[mesh follow](../../docs/surface-follow.md) reports. It matches by anchor ID
even if the host changes row order. It returns lost, restored and still
blocked IDs in the current order. Replacing the object, binding revision,
topology revision or ID set refuses the comparison. The adapter must
preserve those identities and supply reports in the intended order.

This guest alone needs CMake 3.18+, a C++17 compiler and the
`nlohmann/json.hpp` headers (tested with 3.12.0). Supply an existing include
directory with `-DNLOHMANN_INCLUDE_DIR=...` if it is outside the normal search
paths. No header download or additional dependency is part of a kernel build.

```sh
cmake -S examples/extensions/anchor-review -B target/anchor -DCMAKE_BUILD_TYPE=Release
cmake --build target/anchor --config Release
python bindings/tests/anchor_guest.py target/release/dcc-compute target/anchor/bin/Release/anchor-review
```

Use a CLI with the mesh feature. Append `.exe` to the two executable paths
on Windows. The [test](../../bindings/tests/anchor_guest.py) invokes the CLI
on adjacent triangles, reverses a different face in each frame, changes
row order and checks both the transitions and refusal cases.

For your own native guest, use [stage_native.py](stage_native.py) with
`EXECUTABLE NEW_DIRECTORY MANIFEST_TEMPLATE`. Supply a reviewed stdio-2
template with entry `main`. Staging selects the platform filename, validates
the package without executing it and prints a fingerprint. Compare it to
your independently approved value before invoking the guest with
`--native`. Existing directories are refused.

When the manual macOS SDK check is selected, it also builds both native
guests. Only that optional check installs the hash-pinned
[header package](anchor-review/headers.txt) into its own build directory.
The one-day guest artifact includes the staged examples, their fingerprints,
the [C++ notices](anchor-review/NOTICE.txt) and the offline workspace with
Rust dependency licenses. These fingerprints identify the builds tested by
CI. Your application still owns the trust decision.
