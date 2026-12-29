"""Standard-library client for the version 1 Compute library."""
import ctypes as c
import json
from pathlib import Path


class _Buffer(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_size_t)]


class Compute:
    """The library path is chosen explicitly by the embedding host."""

    def __init__(self, library):
        self.lib = c.CDLL(str(Path(library).resolve(strict=True)))
        version = self.lib.dcc_compute_abi_version
        version.argtypes = []
        version.restype = c.c_uint32
        if version() != 1:
            raise RuntimeError("Unsupported Compute ABI")
        self.call = self.lib.dcc_compute_call
        self.call.argtypes = [c.c_uint32, c.c_char_p, c.c_size_t, c.POINTER(_Buffer)]
        self.call.restype = c.c_int32
        self.release = self.lib.dcc_compute_free
        self.release.argtypes = [c.POINTER(_Buffer)]
        self.release.restype = None

    def _send(self, payload):
        data = json.dumps(payload, allow_nan=False, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        out = _Buffer()
        status = self.call(1, data, len(data), c.byref(out))
        try:
            if status not in (0, 4) or not out.data:
                raise RuntimeError("Compute transport status {}".format(status))
            return json.loads(c.string_at(out.data, out.length).decode("utf-8"))
        finally:
            self.release(c.byref(out))

    def capabilities(self):
        return self._send({"command": "capabilities"})["report"]

    def invoke(self, domain, command, arguments):
        return self._send({"domain": domain, "command": command, "arguments": arguments})
