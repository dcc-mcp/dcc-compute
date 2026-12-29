"""Local integration probe for an explicitly trusted media application and library."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def run(library, application, description):
    request_file = Path(description).resolve(strict=True)
    app = Path(application).resolve(strict=True)
    request = json.loads(request_file.read_text(encoding="utf8"))
    reply = Compute(library).invoke("media", "denoise-plan", request)
    if not reply["ok"]:
        raise ValueError(reply["message"])
    plan = reply["report"]
    job = plan["job"]
    root = request_file.parent
    src = root / job["input"]
    dst = root / job["output"]
    expected = plan["required_source_sha256"]
    if src.is_symlink() or src.resolve(strict=True).parent != root or os.path.lexists(str(dst)):
        raise ValueError("Expected a local source and a fresh output")
    if src.stat().st_size > job["limits"]["max_input_mb"] * 1024 * 1024 or digest(src) != expected:
        raise ValueError("Source size or identity mismatch")
    with tempfile.NamedTemporaryFile(dir=str(root), suffix=".json", delete=False) as stream:
        stream.write(json.dumps(job).encode("utf8"))
        filename = Path(stream.name)
    try:
        def call(mode):
            result = subprocess.run([str(app), mode, str(filename)], check=True,
                                    stdout=subprocess.PIPE, cwd=str(root))
            return json.loads(result.stdout)

        probe = call("plan")
        if not (probe["success"] and probe["schema_version"] == 1 and
                probe["backend"] == job["backend"] and probe["source_sha256"] == expected and
                [probe["expected_width"], probe["expected_height"]] == plan["expected_size"] and
                probe["limits"] == job["limits"] and probe["media"]["format_name"] == "exr"):
            raise ValueError("Media provider plan does not match the request")
        receipt = call("run")
        output = receipt["output_media"]
        if not (receipt["success"] and receipt["status"] == "completed" and
                receipt["backend"]["id"] == job["backend"] and
                receipt["source_unchanged"] and receipt["source_sha256"] == digest(src) == expected and
                receipt["verification"]["pixel_decode"] and receipt["verification"]["dimensions"] and
                [output["width"], output["height"]] == plan["expected_size"] and
                output["color_transfer"] == "linear" and output["pixel_format"] == "gbrapf32le" and
                receipt["output_sha256"] == digest(dst)):
            raise ValueError("Unexpected provider output. Do not promote this derivative.")
        return {"revision": plan["revision"], "source_sha256": expected,
                "output_sha256": receipt["output_sha256"], "limits": job["limits"],
                "backend": receipt["backend"]["id"], "resource_receipt": receipt["resource_receipt"]}
    finally:
        filename.unlink()


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:])))
