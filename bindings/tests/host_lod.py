"""Optional batch checks for the host examples shipped in a trusted SDK."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def maya(root, worker, source, report):
    import maya.standalone
    from fbx_contract import export_panel
    sys.path.insert(0, str(root / "examples/maya"))
    import lod_roundtrip

    lod_roundtrip.start()
    try:
        from maya import cmds

        plugin = cmds.loadPlugin(str(root / "examples/maya/lod_command.py"), quiet=True)[0]
        try:
            before = (cmds.file(query=True, sceneName=True), cmds.ls(long=True))
            cmds.dccComputeLod(worker=worker, request=source, report=report)
            if before != (cmds.file(query=True, sceneName=True), cmds.ls(long=True)):
                raise RuntimeError("Command changed the scene")
        finally:
            cmds.unloadPlugin(plugin)
        export_panel(lod_roundtrip, Path(report))
        # Two distinct deformers can both have a weight at index zero.
        # An ambiguous export must fail before it can overwrite any sample.
        panel = cmds.polyPlane(subdivisionsX=1, subdivisionsY=1, constructionHistory=False)[0]
        targets = [cmds.duplicate(panel)[0] for _ in range(2)]
        cmds.select(clear=True)
        cmds.skinCluster(cmds.joint(), panel, toSelectedBones=True)
        for target in targets:
            cmds.blendShape(target, panel, after=True)
        try:
            lod_roundtrip.sample({"components": {"panel": panel}, "end_frame": 0})
        except ValueError as error:
            if "multiple blend shape deformers" not in str(error):
                raise
        else:
            raise AssertionError("Multiple blend shape deformers were accepted")
    finally:
        maya.standalone.uninitialize()


def blender(root, worker, source, report):
    import bpy

    if not bpy.app.background:
        raise RuntimeError("Run in a fresh background process")
    spec = importlib.util.spec_from_file_location("lod_operator", root / "examples/blender/lod_operator.py")
    operator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = operator
    spec.loader.exec_module(operator)
    operator.register()
    try:
        before = list(bpy.context.scene.objects)
        status = bpy.ops.mesh.dcc_compute_lod(worker=worker, request=source, report_path=report)
        if status != {"FINISHED"} or before != list(bpy.context.scene.objects):
            raise RuntimeError("Operator failed or changed the scene")
    finally:
        operator.unregister()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=["maya", "blender"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--blender", help="Read Maya exports back with this Blender executable")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    host = args.host
    if args.blender and host != "maya":
        parser.error("--blender requires the Maya test")
    root = args.directory.resolve(strict=True)
    sys.path.insert(0, str(root / "python"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lod_contract import job
    from dcc_compute import Compute

    manifest = json.loads((root / "bundle.json").read_bytes())
    worker = root / manifest["lod_worker"]
    request = job(root / "examples/mesh/decimate-attributes.json")
    expected = Compute(root / manifest["library"]).invoke("mesh", "decimate", request)
    if not expected["ok"] or not expected["report"]["review"]["accepted"]:
        raise RuntimeError("Synthetic reference failed review")
    with tempfile.TemporaryDirectory(prefix="host job ") as folder:
        source = Path(folder) / "input.json"
        report = Path(folder) / "output.json"
        source.write_text(json.dumps(request), encoding="utf-8")
        adapter = {"maya": maya, "blender": blender}[host]
        adapter(root, str(worker), str(source), str(report))
        if json.loads(report.read_bytes()) != expected["report"]:
            raise RuntimeError("Host report disagrees with the installed library")
        print(host, "reviewed job matches the SDK", manifest["source_revision"], flush=True)
        if args.blender:
            script = Path(__file__).resolve().with_name("fbx_contract.py")
            subprocess.run([args.blender, "-b", "--factory-startup", "--disable-autoexec",
                            "--python-exit-code", "1", "--python", str(script), "--", str(report)],
                           check=True, timeout=180)


if __name__ == "__main__":
    main()
