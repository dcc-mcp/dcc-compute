"""Check the archive produced from the current committed tree in a new directory."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import source_kit


def verify_doc_links(root, records):
    """Check repository-relative inline links, including the documented CI recipe."""
    root = root.resolve(strict=True)
    for name in sorted(records):
        if name.startswith("vendor/") or not name.endswith(".md"):
            continue
        document = root / name
        for href in re.findall(r"\]\(([^)\n]+)\)", document.read_text(encoding="utf-8")):
            link = urlsplit(href)
            if link.scheme or link.netloc or not link.path:
                continue
            target = document.parent / unquote(link.path)
            target.resolve(strict=True).relative_to(root)


def verify(path):
    with tempfile.TemporaryDirectory() as moved:
        work = Path(moved)
        # The caller supplies only the archive this process generated.
        with ZipFile(path) as package:
            assert package.testzip() is None
            assert all(name.startswith("dcc-compute/") for name in package.namelist())
            package.extractall(work)
        root = work / "dcc-compute"
        manifest = json.loads((root / "source-kit.json").read_bytes())
        records = {p.relative_to(root).as_posix(): source_kit.file_record(p)
                   for p in root.rglob("*") if p.is_file() and p.name != "source-kit.json"}
        assert manifest["files"] == records
        verify_doc_links(root, records)
        assert manifest["dependencies"] and all(
            item in records for dep in manifest["dependencies"] for item in dep["notices"])
        empty = work / "cargo"
        empty.mkdir()
        env = dict(os.environ, CARGO_HOME=str(empty), CARGO_NET_OFFLINE="true")
        info = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--format-version=1", "--frozen", "--all-features"],
            cwd=str(root), env=env))
        for p in info["packages"]:
            Path(p["manifest_path"]).resolve().relative_to(root.resolve())
        assert not (empty / "registry" / "src").exists()
        print("Verified relocated workspace, file inventory and offline metadata")
        return manifest


def main():
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "source kit.zip"
        summary = source_kit.build(output)
        manifest = verify(output)
        assert len(manifest["files"]) == summary["files"]
        assert manifest["source_revision"] == summary["revision"]
        try:
            source_kit.build(output)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Overwrote an existing source kit")


if __name__ == "__main__":
    main()
