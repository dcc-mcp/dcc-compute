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
copy of exactly those bytes using its Python interpreter in isolated mode.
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
