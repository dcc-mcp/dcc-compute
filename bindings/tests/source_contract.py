"""Check the archive produced from the current committed tree in a new directory."""
import argparse
import io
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


def verify_source_bytes(root, revision):
    """Compare the exported files to Git objects, independent of checkout rules."""
    cwd = str(source_kit.ROOT)
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", "--name-only", revision, "--", *source_kit.SOURCE],
        cwd=cwd)
    names = [source_kit.relative_name(p.decode("utf-8")) for p in listing.split(b"\0") if p]
    assert names
    query = "".join(revision + ":" + name.as_posix() + "\n" for name in names)
    blobs = io.BytesIO(subprocess.check_output(
        ["git", "cat-file", "--batch"], input=query.encode("utf-8"), cwd=cwd))
    for name in names:
        _, kind, size = blobs.readline().split()
        expected = blobs.read(int(size))
        if kind != b"blob" or blobs.read(1) != b"\n" or expected != (root / name).read_bytes():
            raise AssertionError("Export differs from committed source: " + str(name))
    assert not blobs.read(1)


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


def verify(path, compile_tests=False):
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
        verify_source_bytes(root, manifest["source_revision"])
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
        if compile_tests:
            env["CARGO_TARGET_DIR"] = str(work / "build")
            subprocess.run(["cargo", "test", "--frozen", "-p", "dcc-compute-mesh",
                            "--test", "lod_review"], cwd=root, env=env, timeout=300, check=True)
        assert not (empty / "registry" / "src").exists()
        print("Verified relocated workspace, file inventory and offline metadata")
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Retain the kit after an offline build and test")
    target = parser.parse_args().output
    if not __debug__:
        raise RuntimeError("Source checks require Python assertions")
    if target:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent if target else None) as folder:
        ready = Path(folder) / "source kit"
        ready.mkdir()
        output = ready / "dcc-compute-source.zip"
        summary = source_kit.build(output)
        manifest = verify(output, compile_tests=bool(target))
        assert len(manifest["files"]) == summary["files"]
        assert manifest["source_revision"] == summary["revision"]
        try:
            source_kit.build(output)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Overwrote an existing source kit")
        if target:
            checksum = "{}  {}\n".format(summary["sha256"], output.name)
            (ready / "SHA256SUMS").write_bytes(checksum.encode("ascii"))
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            ready.rename(target)


if __name__ == "__main__":
    main()
