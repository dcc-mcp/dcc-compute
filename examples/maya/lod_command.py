"""Maya Python command plug-in for the shared, out-of-process LOD solver."""
import json
import maya.api.OpenMaya as om
from dcc_lod_job import execute


def maya_useNewAPI():
    pass


class LodCommand(om.MPxCommand):
    name = "dccComputeLod"
    flags = [("-wk", "-worker"), ("-rq", "-request"), ("-rp", "-report")]

    @staticmethod
    def syntax_creator():
        syntax = om.MSyntax()
        for short, long_name in LodCommand.flags:
            syntax.addFlag(short, long_name, om.MSyntax.kString)
        return syntax

    def doIt(self, args):
        parser = om.MArgDatabase(self.syntax(), args)
        if not all(parser.isFlagSet(k) for k, _ in self.flags):
            raise ValueError("Expected worker, request and report")
        result = execute(*(parser.flagArgumentString(k, 0) for k, _ in self.flags))
        self.setResult(json.dumps(result))


def initializePlugin(plugin):
    om.MFnPlugin(plugin).registerCommand(
        LodCommand.name, LodCommand, LodCommand.syntax_creator)


def uninitializePlugin(plugin):
    om.MFnPlugin(plugin).deregisterCommand(LodCommand.name)
