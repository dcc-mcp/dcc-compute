"""Export a committed Compute workspace with its locked Cargo dependencies."""
import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from .bundle import ROOT, file_record, relative_name, sdk_version, write_json
else:
    from bundle import ROOT, file_record, relative_name, sdk_version, write_json

SOURCE = ("Cargo.toml", "Cargo.lock", "LICENSE", "README.md", "bindings",
          "crates", "docs", "examples", ".gitattributes", ".github/workflows/checks.yml",
          ".github/workflows/release.yml")
CONFIG = """[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "vendor"

[net]
offline = true
"""


def checkout(dest, parent):
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=str(ROOT)).decode().strip()
    archive = parent / "source.zip"
    # The export must not acquire checkout-specific CRLF conversions.
    subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf",
                    "archive", "--format=zip", "-o", str(archive), revision, "--", *SOURCE],
                   cwd=str(ROOT), check=True)
    # Do not follow links or collect untracked files from the caller's checkout.
    with ZipFile(archive) as package:
        for item in package.infolist():
            if item.is_dir():
                continue
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Source symlinks are unsupported")
            path = dest / relative_name(item.filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return revision


def dependencies(root, parent, version):
    subprocess.run(["cargo", "vendor", "--offline", "--locked", "--versioned-dirs", "vendor"],
                   cwd=str(root), stdout=subprocess.DEVNULL, check=True)
    (root / ".cargo").mkdir()
    config = CONFIG
    if version:
        config += f'\n[env]\nDCC_COMPUTE_SDK_VERSION = "{version}"\n'
    (root / ".cargo" / "config.toml").write_bytes(config.encode())
    # Test the final layout with no access to the build machine's Cargo cache.
    empty = parent / "empty-cargo-home"
    empty.mkdir()
    env = dict(os.environ, CARGO_HOME=str(empty), CARGO_NET_OFFLINE="true")
    result = subprocess.check_output(
        ["cargo", "metadata", "--all-features", "--locked", "--offline", "--format-version=1"],
        cwd=str(root), env=env)
    packages = json.loads(result)["packages"]
    vendors = []
    for package in packages:
        path = Path(package["manifest_path"]).resolve().relative_to(root.resolve())
        if package["source"] is not None:
            if path.parts[0] != "vendor":
                raise ValueError("Dependency was resolved outside the kit")
            notices = sorted({
                f.relative_to(root).as_posix()
                for pattern in ("LICENSE*", "COPYING*", "NOTICE*", "UNLICENSE*")
                for f in (root / path.parent).glob(pattern)
                if f.is_file()
            })
            if not notices and not package.get("license"):
                raise ValueError("Missing license files and metadata for " + package["name"])
            vendors.append(dict(name=package["name"], version=package["version"],
                                license=package["license"], notices=notices))
    return sorted(vendors, key=lambda p: (p["name"], p["version"]))


def write_archive(root, output):
    # Stable ordering, modes and timestamps. The final path must be new.
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
            if path.is_symlink():
                raise ValueError("Unexpected link in staged kit")
            if not path.is_file():
                continue
            entry = ZipInfo("dcc-compute/" + path.relative_to(root).as_posix())
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, path.read_bytes())


def build(output):
    output = Path(output).absolute()
    if os.path.lexists(str(output)):
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(output.parent)) as work:
        work = Path(work)
        root = work / "dcc-compute"
        root.mkdir()
        revision = checkout(root, work)
        version = sdk_version()
        vendors = dependencies(root, work, version)
        files = {p.relative_to(root).as_posix(): file_record(p)
                 for p in sorted(root.rglob("*")) if p.is_file()}
        meta = dict(format=1, source_revision=revision, dependencies=vendors, files=files)
        if version:
            meta["sdk_version"] = version
        write_json(root / "source-kit.json", meta)
        temp = work / "workspace.zip"
        write_archive(root, temp)
        with temp.open("rb") as src, output.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return dict(revision=revision, dependencies=len(vendors), files=len(files), **file_record(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(build(parser.parse_args().output), sort_keys=True))
