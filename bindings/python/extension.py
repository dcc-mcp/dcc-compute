"""Explicit, pinned, out-of-process extensions for trusted local agents."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading

LIMIT = 1024 * 1024
NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
ID = re.compile(r"[a-z][a-z0-9_-]{0,47}(?:\.[a-z][a-z0-9_-]{0,47})+")
PORTS = {"string": str, "integer": int, "number": float, "boolean": bool}


def read(path):
    with path.open("rb") as src:
        data = src.read(LIMIT + 1)
    if not data or len(data) > LIMIT:
        raise ValueError("Invalid package file size")
    return data


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON field")
        result[k] = v
    return result


def encode(obj):
    data = json.dumps(obj, allow_nan=False, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    if len(data) > LIMIT:
        raise ValueError("Message exceeds 1 MiB")
    return data


def validate_ports(ports):
    if type(ports) is not dict or not 1 <= len(ports) <= 32:
        raise ValueError("Missing or invalid port schema")
    for key, typ in ports.items():
        if (not NAME.fullmatch(key) or type(typ) is not str or
                (typ not in PORTS and not (typ.endswith("[]") and typ[:-2] in PORTS))):
            raise ValueError("Unsupported port schema")


def validate(obj, ports):
    if type(obj) is not dict or obj.keys() != ports.keys():
        raise ValueError("Unexpected port set")
    for name, kind in ports.items():
        value = obj[name]
        if kind.endswith("[]"):
            if type(value) is not list or len(value) > 16384:
                raise ValueError("Expected bounded array")
            items, scalar = value, kind[:-2]
        else:
            items, scalar = (value,), kind
        for item in items:
            if scalar == "number":
                if type(item) not in (int, float) or not math.isfinite(item):
                    raise ValueError("Expected finite number")
            elif type(item) is not PORTS[scalar]:
                raise ValueError("Invalid value for " + name)
            if scalar == "string" and not 1 <= len(item.encode("utf-8")) <= 256:
                raise ValueError("Invalid string size")


def decode(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique)


def load(manifest, trusted_package):
    """Discovery validates the exact installed bytes and never runs a child."""
    path = Path(manifest).resolve(strict=True)
    raw = read(path)
    desc = decode(raw)
    keys = {"protocol", "plugin", "version", "operation", "entry", "read_only",
            "input", "output"}
    if (type(desc) is not dict or desc.keys() != keys or
            desc["protocol"] != "dcc-compute/stdio-1" or
            desc["read_only"] is not True or type(desc["version"]) is not int or
            desc["version"] != 1 or type(desc["plugin"]) is not str or
            not ID.fullmatch(desc["plugin"]) or type(desc["operation"]) is not str or
            not NAME.fullmatch(desc["operation"]) or desc["entry"] != "main.py"):
        raise ValueError("Unsupported extension manifest")
    validate_ports(desc["input"])
    validate_ports(desc["output"])
    entry = path.with_name("main.py").resolve(strict=True)
    if entry.parent != path.parent:
        raise ValueError("Entry must remain in the installed package")
    source = read(entry)
    pin = hashlib.sha256(len(raw).to_bytes(8, "big") + raw + source).hexdigest()
    if pin != trusted_package:
        raise ValueError("Extension is not in the caller's trusted package set")
    return desc, source


def discover(manifest, trusted_package):
    return load(manifest, trusted_package)[0]


def invoke(manifest, trusted_package, operation, arguments, timeout=5):
    desc, source = load(manifest, trusted_package)
    if operation != desc["operation"]:
        raise ValueError("Unregistered operation")
    if not 0 < timeout <= 30:
        raise ValueError("Timeout must be within 30 seconds")
    validate(arguments, desc["input"])
    request = encode(dict(protocol=desc["protocol"], operation=operation,
                          version=desc["version"], arguments=arguments))
    with tempfile.TemporaryDirectory() as temp:
        # Run the bytes actually validated. Do not reopen a mutable entry point.
        main = Path(temp) / "main.py"
        main.write_bytes(source)
        environment = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP")
                       if k in os.environ}
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        with tempfile.TemporaryFile() as stdin:
            stdin.write(request)
            stdin.seek(0)
            with subprocess.Popen([sys.executable, "-I", "-S", str(main)], cwd=temp,
                                  stdin=stdin, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, env=environment, **options) as child:
                received = bytearray()

                def drain():
                    received.extend(child.stdout.read(LIMIT + 1))
                    if len(received) > LIMIT:
                        child.kill()

                reader = threading.Thread(target=drain, daemon=True)
                reader.start()
                try:
                    status = child.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    child.kill()
                    child.wait()
                    raise ValueError("Extension timed out") from exc
                reader.join(timeout=timeout)
                if status or reader.is_alive() or len(received) > LIMIT:
                    raise ValueError("Extension failed or exceeded its output limit")
    body = decode(received)
    validate(body, desc["output"])
    return body


def main(argv):
    if len(argv) not in (3, 4):
        raise ValueError("Usage: extension.py manifest.json trusted-pin [operation]")
    if len(argv) == 3:
        return discover(argv[1], argv[2])
    request = sys.stdin.buffer.read(LIMIT + 1)
    if len(request) > LIMIT:
        raise ValueError("Request too large")
    return invoke(argv[1], argv[2], argv[3], decode(request))


if __name__ == "__main__":
    try:
        print(json.dumps({"ok": True, "report": main(sys.argv)}, allow_nan=False))
    except (ValueError, OSError, OverflowError, RecursionError) as error:
        print(json.dumps({"ok": False, "error_code": "extension_refused",
                          "message": str(error)}), file=sys.stderr)
        sys.exit(2)
