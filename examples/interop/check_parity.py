"""Cross-language parity and error-readback check for mesh inspection.

Runs C11, C++17, Python 3.7+ (ctypes over the shared library), and Node.js
(CLI JSON bridge) against the same fixture and negative inputs, asserting:
- identical JSON envelopes for the positive fixture across all four surfaces
- explicit error readback (`ok: false`, expected `error_code`) for malformed
  schema, empty input, malformed JSON, invalid UTF-8, oversized input, and ABI
  version mismatch (direct C ABI consumers)
"""

from __future__ import annotations

import ast
import ctypes
import json
import pathlib
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple


ROOT = pathlib.Path(__file__).resolve().parents[2]
POSITIVE_FIXTURE = ROOT / "examples" / "mesh" / "static-crossing.json"
MALFORMED_SCHEMA = ROOT / "crates" / "dcc-compute-mesh-c" / "examples" / "malformed-schema.json"
PYTHON_CONSUMER = ROOT / "examples" / "interop" / "consumer.py"
NODE_CONSUMER = ROOT / "examples" / "interop" / "consumer.mjs"


class Buffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
    ]


def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _parse_json_stream(label: str, raw_text: str, proc: subprocess.CompletedProcess) -> dict:
    raw = (raw_text or "").strip()
    if not raw:
        raise AssertionError(
            f"{label}: empty JSON stream (rc={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r})"
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"{label}: output is not valid JSON ({exc}): {raw!r}"
        ) from exc
    if not isinstance(data, dict):
        raise AssertionError(f"{label}: expected JSON object, got {type(data).__name__}")
    return data


def _parse_json_stdout(label: str, proc: subprocess.CompletedProcess) -> dict:
    return _parse_json_stream(label, proc.stdout, proc)


def _check_python_37_syntax(path: pathlib.Path) -> None:
    source = path.read_text(encoding="utf-8")
    try:
        ast.parse(source, filename=str(path), feature_version=(3, 7))
    except TypeError:
        # Running on Python 3.7 itself where feature_version is not supported.
        ast.parse(source, filename=str(path))


def _check_c_abi_direct_errors(library_path: str) -> None:
    library = ctypes.CDLL(library_path)
    abi_version = library.dcc_compute_mesh_c_abi_version
    abi_version.restype = ctypes.c_uint32
    max_input_bytes = library.dcc_compute_mesh_c_max_input_bytes
    max_input_bytes.restype = ctypes.c_size_t
    inspect_json = library.dcc_compute_mesh_c_inspect_json
    inspect_json.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_size_t,
        ctypes.POINTER(Buffer),
    ]
    inspect_json.restype = ctypes.c_int32
    buffer_free = library.dcc_compute_mesh_c_buffer_free
    buffer_free.argtypes = [ctypes.POINTER(Buffer)]
    buffer_free.restype = None

    ver = int(abi_version())
    max_bytes = int(max_input_bytes())

    def call_raw(req_ver: int, payload: bytes, declared_len: Optional[int] = None) -> Tuple[int, Dict]:
        length = len(payload) if declared_len is None else declared_len
        buf = (ctypes.c_ubyte * max(len(payload), 1)).from_buffer_copy(payload or b"\x00")
        out = Buffer()
        rc = int(inspect_json(req_ver, buf, length, ctypes.byref(out)))
        try:
            if not out.data or not out.len:
                raise AssertionError(f"C ABI returned empty buffer for rc={rc}")
            raw = ctypes.string_at(out.data, out.len).decode("utf-8")
            return rc, json.loads(raw)
        finally:
            buffer_free(ctypes.byref(out))

    cases = [
        ("abi_mismatch", ver + 1, b"{}", None, 2, "abi_version_mismatch"),
        ("empty_input", ver, b"", 0, 6, "invalid_or_unsupported_input"),
        ("oversized_input", ver, b"{}", max_bytes + 1, 4, "input_too_large"),
        ("malformed_json", ver, b"{not valid json", None, 5, "invalid_or_unsupported_input"),
        ("invalid_utf8", ver, b"\xff\xfe\xfd", None, 3, "invalid_utf8"),
    ]
    for name, req_ver, payload, declared_len, expected_rc, expected_code in cases:
        rc, body = call_raw(req_ver, payload, declared_len)
        if rc != expected_rc:
            raise AssertionError(f"ctypes/{name}: expected rc={expected_rc}, got {rc}")
        if body.get("ok") is not False:
            raise AssertionError(f"ctypes/{name}: expected ok=false, got {body!r}")
        if body.get("error_code") != expected_code:
            raise AssertionError(
                f"ctypes/{name}: expected error_code={expected_code!r}, got {body!r}"
            )


def _assert_negative_envelope(
    label: str,
    proc: subprocess.CompletedProcess,
    expected_code: str,
    use_stderr: bool = False,
) -> None:
    if proc.returncode == 0:
        raise AssertionError(f"{label}: expected non-zero exit code, got 0")
    raw = proc.stderr if use_stderr else proc.stdout
    body = _parse_json_stream(label, raw, proc)
    if body.get("ok") is not False:
        raise AssertionError(f"{label}: expected ok=false, got {body!r}")
    if body.get("error_code") != expected_code:
        raise AssertionError(
            f"{label}: expected error_code={expected_code!r}, got {body!r}"
        )


def main() -> int:
    if len(sys.argv) != 5:
        print(
            "usage: python check_parity.py <shared-library> <cli-binary> <consumer-c> <consumer-cpp>",
            file=sys.stderr,
        )
        return 2

    shared_lib, cli_bin, consumer_c, consumer_cpp = sys.argv[1:5]

    _check_python_37_syntax(PYTHON_CONSUMER)
    _check_python_37_syntax(pathlib.Path(__file__))

    positive_runs = [
        ("c11", [consumer_c, shared_lib, str(POSITIVE_FIXTURE)]),
        ("cpp17", [consumer_cpp, shared_lib, str(POSITIVE_FIXTURE)]),
        ("python", [sys.executable, str(PYTHON_CONSUMER), shared_lib, str(POSITIVE_FIXTURE)]),
        ("node", ["node", str(NODE_CONSUMER), cli_bin, str(POSITIVE_FIXTURE)]),
        ("cli", [cli_bin, "mesh", "inspect", str(POSITIVE_FIXTURE)]),
    ]

    envelopes = {}
    for label, cmd in positive_runs:
        proc = _run(cmd)
        if proc.returncode != 0:
            raise AssertionError(
                f"{label}/positive: rc={proc.returncode}, stderr={proc.stderr!r}, stdout={proc.stdout!r}"
            )
        body = _parse_json_stdout(f"{label}/positive", proc)
        if body.get("ok") is not True:
            raise AssertionError(f"{label}/positive: expected ok=true, got {body!r}")
        envelopes[label] = body

    baseline = envelopes["cli"]
    for label in ("c11", "cpp17", "python", "node"):
        if envelopes[label] != baseline:
            raise AssertionError(
                f"{label}/positive: envelope mismatch against cli baseline"
            )

    # Python ctypes negative cases (same shared library).
    py_bad_schema = _run(
        [sys.executable, str(PYTHON_CONSUMER), shared_lib, str(MALFORMED_SCHEMA)]
    )
    if py_bad_schema.returncode != 6:
        raise AssertionError(
            f"python/malformed_schema: expected rc=6, got {py_bad_schema.returncode}"
        )
    _assert_negative_envelope(
        "python/malformed_schema", py_bad_schema, "invalid_or_unsupported_input"
    )
    _check_c_abi_direct_errors(shared_lib)

    # Node CLI bridge negative cases (same CLI binary; CLI emits errors on stderr).
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        empty_file = tmp / "empty.json"
        empty_file.write_bytes(b"")
        bad_json_file = tmp / "bad.json"
        bad_json_file.write_text("{not valid json", encoding="utf-8")

        for name, fixture in (
            ("malformed_schema", MALFORMED_SCHEMA),
            ("empty_input", empty_file),
            ("malformed_json", bad_json_file),
        ):
            proc = _run(["node", str(NODE_CONSUMER), cli_bin, str(fixture)])
            _assert_negative_envelope(
                f"node/{name}",
                proc,
                "invalid_or_unsupported_input",
                use_stderr=True,
            )

    print("PASS: cross-language parity and error-readback checks succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
