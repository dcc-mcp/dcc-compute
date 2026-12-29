"""Stage a reviewed native card-review build. Never registers or runs it."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import extension


def install(executable, target):
    program = Path(executable).resolve(strict=True)
    if not program.is_file():
        raise ValueError("Expected a locally built executable")
    source = extension.read(program, extension.EXECUTABLE_LIMIT)
    template = Path(__file__).with_name("card-review") / "manifest.json"
    desc = json.loads(template.read_bytes())
    desc["entry"] = extension.NATIVE_ENTRY
    manifest = (json.dumps(desc, indent=2) + "\n").encode("utf-8")
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=False)
    (target / desc["entry"]).write_bytes(source)
    (target / "manifest.json").write_bytes(manifest)
    return extension.package_pin(manifest, source)


if __name__ == "__main__":
    print(install(*sys.argv[1:]))
