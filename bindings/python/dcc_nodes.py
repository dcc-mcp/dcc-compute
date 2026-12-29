"""Explicit, cacheable Compute calls for trusted host adapters. Python 3.7+."""
import hashlib
import json
from pathlib import Path

if __package__:
    from .dcc_compute import Compute
else:
    from dcc_compute import Compute


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Node:
    """Keep one immutable backend path per installed build."""

    def __init__(self, library, domain, command):
        path = Path(library).resolve(strict=True)
        self._digest = _digest(path)
        self._sdk = Compute(path)
        self._operation = (domain, command)
        manifest = self._sdk.capabilities()
        match = next((op for op in manifest["operations"]
                      if (op["domain"], op["command"]) == self._operation), None)
        if match is None:
            raise LookupError("Compute operation is unavailable")
        self.descriptor = match.get("node", {})
        if (manifest["abi_version"] != 1 or self.descriptor.get("version") != 1
                or self.descriptor.get("operation_version") != 1
                or self.descriptor.get("evaluation") != "explicit_read_only"):
            raise RuntimeError("Unsupported node contract")
        self.input_schema = match["input_schema"]

    def cache_key(self, arguments):
        """Host-local key. Supply only kernel arguments, including input revision."""
        key = [self._digest, self._operation, self.descriptor["operation_version"],
               arguments]
        raw = json.dumps(key, sort_keys=True, allow_nan=False, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def compute(self, arguments):
        result = self._sdk.invoke(*self._operation, arguments)
        if not result["ok"]:
            raise ValueError(result["message"])
        return result["report"]
