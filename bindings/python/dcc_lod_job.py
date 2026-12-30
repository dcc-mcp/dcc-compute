"""File-job client for isolated host integrations. Uses only the standard library."""
from pathlib import Path
import json
import subprocess


def execute(worker, request, report, timeout=300):
    """Run an operator-selected executable, never one taken from asset data."""
    program = Path(worker).expanduser().resolve(strict=True)
    source = Path(request).expanduser().resolve(strict=True)
    target = Path(report).expanduser().resolve()
    if target.exists() or not target.parent.is_dir():
        raise ValueError("Choose a new report in an existing directory")
    try:
        run = subprocess.run([str(program), str(source), str(target)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("LOD worker timed out after {} seconds".format(timeout)) from exc
    if run.returncode:
        raise RuntimeError(run.stderr.decode("utf-8", "replace")[:512] or "worker failed")
    result = json.loads(target.read_bytes())
    if result.get("review", {}).get("accepted") is not True:
        raise ValueError("Missing successful quality review")
    return {"revision": result["revision"], "faces": result["after"]["faces"],
            "accepted": True, "quad_candidates": len(result.get("quad_candidates", []))}
