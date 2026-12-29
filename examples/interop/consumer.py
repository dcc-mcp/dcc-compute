"""Python 3.7+ consumer for the experimental mesh C ABI.

The JSON input and output are the same contract used by the Rust SDK and CLI.
The script deliberately keeps ownership at the ABI boundary and does not
reimplement any mesh algorithm.
"""

from __future__ import annotations

import ctypes
import json
import pathlib
import sys


class Buffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
    ]


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: python consumer.py <shared-library-path> <fixture-json-path>",
            file=sys.stderr,
        )
        return 2

    library = ctypes.CDLL(sys.argv[1])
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

    payload = pathlib.Path(sys.argv[2]).read_bytes()
    if len(payload) > max_input_bytes():
        print("fixture exceeds the ABI input limit", file=sys.stderr)
        return 3

    input_bytes = (ctypes.c_ubyte * len(payload)).from_buffer_copy(payload)
    output = Buffer()
    status = inspect_json(
        abi_version(), input_bytes, len(payload), ctypes.byref(output)
    )
    try:
        if not output.data or not output.len:
            print(json.dumps({"ok": False, "status": status}), end="\n")
        else:
            raw = ctypes.string_at(output.data, output.len)
            print(raw.decode("utf-8"))
    finally:
        buffer_free(ctypes.byref(output))
    return 0 if status == 0 else status


if __name__ == "__main__":
    raise SystemExit(main())
