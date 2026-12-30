"""Blender operator for the shared, out-of-process LOD solver."""
import bpy
from dcc_lod_job import execute

bl_info = {"name": "DCC Compute Mesh Decimate", "author": "DCC Buddy",
           "version": (0, 1, 0), "blender": (4, 5, 0), "category": "Mesh"}


class DCCCOMPUTE_OT_lod(bpy.types.Operator):
    bl_idname = "mesh.dcc_compute_lod"
    bl_label = "DCC Compute Mesh Decimate"
    bl_description = "Run a reviewed mesh file job without altering the active scene"

    worker: bpy.props.StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    request: bpy.props.StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    report_path: bpy.props.StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})

    def execute(self, context):
        try:
            receipt = execute(*(bpy.path.abspath(p) for p in
                                (self.worker, self.request, self.report_path)))
        except (OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, "Validated {} triangles".format(receipt["faces"]))
        return {"FINISHED"}


def register():
    bpy.utils.register_class(DCCCOMPUTE_OT_lod)


def unregister():
    bpy.utils.unregister_class(DCCCOMPUTE_OT_lod)
