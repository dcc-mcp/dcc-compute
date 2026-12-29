"""Stage a native v2 extension from a reviewed manifest and executable."""
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import extension


def install(executable, target, template):
    """Return a fingerprint for independent approval. Never launch the guest."""
    program = Path(executable).resolve(strict=True)
    if not program.is_file():
        raise ValueError("Expected a locally built executable")
    desc = extension.decode(extension.read(Path(template)))
    if (type(desc) is not dict or desc.get("protocol") != "dcc-compute/stdio-2"
            or desc.get("entry") not in ("main", "main.exe")):
        raise ValueError("Expected a native stdio-2 manifest template")
    source = extension.read(program, extension.EXECUTABLE_LIMIT)
    desc["entry"] = extension.NATIVE_ENTRY
    manifest = (json.dumps(desc, indent=2) + "\n").encode("utf-8")
    pin = extension.package_pin(manifest, source)
    target = Path(target).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        (stage / desc["entry"]).write_bytes(source)
        path = stage / "manifest.json"
        path.write_bytes(manifest)
        extension.discover(path, pin)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)
    return pin


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Usage: stage_native.py EXECUTABLE NEW_DIRECTORY MANIFEST_TEMPLATE")
    print(install(*sys.argv[1:]))
