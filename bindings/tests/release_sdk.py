"""Promote tested SDK archives to a stable GitHub release without repacking."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import verify_delivery
from bundle import file_record, stable_version


def version(tag):
    if not tag.startswith("v"):
        raise ValueError("Expected a vMAJOR.MINOR.PATCH tag")
    return stable_version(tag[1:])


def asset_names(tag):
    version(tag)
    targets = [f"{system}-x86_64-{profile}.tar.gz"
               for system in ("windows", "linux") for profile in ("full", "mesh")]
    return {name: f"dcc-compute-sdk-{tag}-{name}" for name in targets + ["source-offline.zip"]}


def check_assets(directory, tag, checksum):
    files = verify_delivery.check_files(directory, set(asset_names(tag).values()))
    files["SHA256SUMS"] = file_record(directory / "SHA256SUMS")
    if files["SHA256SUMS"]["sha256"] != checksum:
        raise ValueError("Release checksum list differs from the verified build")
    return files


def stage(inputs, directory, tag, revision):
    names = asset_names(tag)
    archives = verify_delivery.verify(inputs, revision, version(tag))
    if archives.keys() != names.keys():
        raise ValueError("Unexpected set of release archives")
    directory.mkdir()
    checks = []
    for key, name in sorted(names.items(), key=lambda item: item[1]):
        shutil.copyfile(archives[key], directory / name)
        checks.append(file_record(archives[key])["sha256"] + "  " + name + "\n")
    data = "".join(checks).encode("ascii")
    (directory / "SHA256SUMS").write_bytes(data)
    return check_assets(directory, tag, hashlib.sha256(data).hexdigest())


def gh(*args):
    return subprocess.check_output(["gh", *args], timeout=180)


def api(path):
    return json.loads(gh("api", "repos/{owner}/{repo}/" + path))


def check_tag(tag, revision):
    obj = api("git/ref/tags/" + tag)["object"]
    if obj["type"] == "tag":
        obj = api("git/tags/" + obj["sha"])["object"]
    if obj["type"] != "commit" or obj["sha"] != revision:
        raise ValueError("Remote tag does not point at the verified commit")


def find_release(tag):
    pages = json.loads(gh("api", "--paginate", "--slurp", "repos/{owner}/{repo}/releases?per_page=100"))
    matches = [item for page in pages for item in page if item["tag_name"] == tag]
    if len(matches) > 1:
        raise ValueError("Ambiguous release tag")
    return matches[0] if matches else None


def check_uploads(release, expected):
    """Check every uploaded byte, including on interrupted-run retries."""
    missing = set(expected)
    for asset in release["assets"]:
        name = asset["name"]
        if name not in missing or asset["state"] != "uploaded" or asset["size"] != expected[name]["bytes"]:
            raise ValueError("Unexpected or incomplete release asset: " + name)
        path = "repos/{owner}/{repo}/releases/assets/" + str(asset["id"])
        data = gh("api", path, "--header", "Accept: application/octet-stream")
        if hashlib.sha256(data).hexdigest() != expected[name]["sha256"]:
            raise ValueError("Uploaded asset differs from verified input: " + name)
        missing.remove(name)
    return sorted(missing)


def publish(directory, tag, revision, expected):
    version(tag)
    check_tag(tag, revision)
    title = "DCC Compute SDK " + tag
    notes = (
        "Windows and Linux x86-64 SDKs include the CLI, C/C++, Python, Node.js and mesh worker. "
        "Choose `full` for all operations or `mesh` for geometry workflows.\n\n"
        "For offline Rust builds use the `source-offline.zip` asset with vendored dependencies. "
        "Verify downloaded archives against `SHA256SUMS`.\n\n"
        f"Source commit `{revision}`."
    )
    release = find_release(tag)
    if release is None:
        gh("release", "create", tag, "--draft", "--verify-tag", "--target", revision,
           "--title", title, "--notes", notes)
        release = find_release(tag)
    if (not release or release["name"] != title or release["prerelease"]
            or (release["body"] or "").replace("\r\n", "\n").strip() != notes):
        raise ValueError("Existing release does not match the requested SDK")
    missing = check_uploads(release, expected)
    if missing:
        if not release["draft"]:
            raise ValueError("Refusing to modify a published release")
        gh("release", "upload", tag, *(str(directory / name) for name in missing))
        release = api("releases/" + str(release["id"]))
        if check_uploads(release, expected):
            raise ValueError("Incomplete draft release")
    check_tag(tag, revision)
    if release["draft"]:
        gh("release", "edit", tag, "--verify-tag", "--draft=false")
    public = api("releases/tags/" + tag)
    if (public["id"] != release["id"] or public["draft"] or public["prerelease"]
            or public["tag_name"] != tag or check_uploads(public, expected)):
        raise ValueError("Published release verification failed")
    print(public["html_url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "release"
        expected = stage(args.inputs, folder, args.tag, args.revision)
        if args.publish:
            publish(folder, args.tag, args.revision, expected)
            if output := os.environ.get("GITHUB_OUTPUT"):
                with open(output, "a", encoding="utf-8") as stream:
                    print("checksum=" + expected["SHA256SUMS"]["sha256"], file=stream)
                    print("revision=" + args.revision, file=stream)
        print("Verified checksum list", expected["SHA256SUMS"]["sha256"])


if __name__ == "__main__":
    main()
