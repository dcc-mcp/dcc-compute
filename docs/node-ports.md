# Versioned node ports and native geometry

`dcc-compute capabilities` exposes a descriptor under each compiled
operation's `node` key. Rust, the counted ABI, Python and Node.js use the
same registry. MCP tools expose the same value at
`_meta["dcc-compute/node"]`. A CLI-only operation has a null tool name.
A missing entry means unavailable. Invoking a disabled operation returns
the documented refusal envelope. No descriptor advertises a live callback.

## Read the descriptor

- Check descriptor version 1, operation version 1 and the compiled feature.
  Use the domain and command together as identity. The `example` path
  resolves under the repository's `examples/` directory.
- Inputs point into the advertised input schema. Follow `schema_pointer`
  relative to that schema, including references and unions. A type of
  `schema` means the full referenced definition is needed. The source port
  holds the primary data or identity. Preserve IDs from that data.
- A units value beginning with `/` is a JSON Pointer into the request.
  Other values describe the base quantity. Names such as `radius_m`,
  `dt_s` and `threshold` retain the operation-specific definitions. A
  null revision or time field has no top-level binding. Nested revisions,
  such as the two endpoints of a swept interval, still apply.
- On success the entire report is available as an object, alongside a
  typed projection of its primary field. The two outputs refer to the same
  report. Output pointers start at the envelope root. Inspect partial,
  unknown, shortfall and diagnostic states before writing any changes.
- All kernels consume explicit values. The adapter owns attribute
  preservation, coordinate conversion, cache policy and scene changes.
  Transport byte limits do not replace operation-specific constraints.
  Use the host's existing task/permission router for any external work.

The [standard library Python helper](../bindings/python/dcc_nodes.py)
uses the compiled library digest, domain, command, operation version and
a sorted representation of all inputs for a local cache key. Keep the
installed library immutable and create a new handle when upgrading.
Include source revision, geometry, IDs, units and physical parameters.
Keep node labels and viewport positions outside the request. Only cache
successful results and exclude the volatile output pointers listed under
`cache_exclude`. The helper performs no implicit caching or discovery.

## Blender Geometry Nodes example

Use Blender 5.2 with a disposable metre scene, an explicit trusted library
built with `mesh`, and a checkout matching the library. Pass the checkout
directory and library path as arguments to the function below. The
[adapter](../examples/blender/distance_group.py) has no registration or
startup side effects.

```python
def example(checkout, library):
    import bpy
    import json
    from pathlib import Path
    import runpy
    import sys
    from types import SimpleNamespace

    root = Path(checkout).resolve(strict=True)
    sys.path.insert(0, str(root / "bindings/python"))
    from dcc_nodes import Node

    adapter = SimpleNamespace(**runpy.run_path(str(root / "examples/blender/distance_group.py")))
    scene = bpy.context.scene
    if scene.unit_settings.scale_length != 1:
        raise ValueError("Convert scene coordinates to metres first")
    fixture = json.loads((root / "examples/mesh/distance.json").read_bytes())
    node = Node(library, "mesh", "distance")
    source = adapter.fixture_object(fixture, scene.collection)
    bpy.context.view_layer.update()
    request = adapter.snapshot(source, bpy.context.evaluated_depsgraph_get(),
                               fixture["revision"], fixture["sources"], 0.4)
    output, before = adapter.create_output(node, request, scene.collection)
    output.location.x = 3
    request["radius_m"] = 1.2
    after = adapter.refresh(node, request, output)
    adapter.set_height(output, 0.75)
    bpy.context.view_layer.update()
    assert before["vertices"] != after["vertices"]
    return source, output
```

The adapter reads evaluated triangles and their point and face ID layers.
It rejects missing or duplicated mappings. It creates a separate mesh in
world coordinates with a `compute_weight` point attribute. A native group
reads that attribute and offsets Z by weight times the exposed height.
The group and weights remain editable after reopening without Compute.
Changing the kernel's radius requires explicit `refresh`. Geometry or
revision changes require a new output. This example projects positions,
triangles and IDs only. It does not copy UVs, materials, normals, other
modifiers or arbitrary attributes. Use the underlying typed request for
component filters and seams.

## Verification

```sh
vx cargo test -p dcc-compute-cli --all-features --locked --test node_ports
vx cargo test -p dcc-compute-cli --no-default-features --locked --test node_ports
vx python bindings/tests/node_contract.py LIBRARY
```

Each compiled descriptor resolves against its checked-in fixture and a
real report. The cross-language parity test invokes every available
fixture and an invalid request. An additional Blender 5.2 run used 713
points and 1,320 triangles. The selected set grew from 34 to 492 points
as radius increased from 0.55 to 2.37 m. Both requests matched the CLI
and MCP. After reopening, a readback checked every ID and displacement
at 1.82 m, at 0.275 m and after restoring the first height, with a
2 µm tolerance. This run covers the explicit Blender adapter.

## Move one installed node between hosts

The [Blender control](../examples/blender/distance_readback.py) and
[Maya control](../examples/maya/distance_cluster.py) both load the Python
client, library and folded-strip input from a verified, extracted SDK
directory. Use a trusted SDK built for this OS and architecture with the
Python client and the mesh feature. The comparison script and adapters
are in the source checkout. All outputs go to new directories.

```sh
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python examples/blender/distance_readback.py -- SDK_DIRECTORY NEW_BLENDER_DIRECTORY
mayapy -B examples/maya/distance_cluster.py SDK_DIRECTORY NEW_MAYA_DIRECTORY
python examples/interop/fold_control.py NEW_BLENDER_DIRECTORY NEW_MAYA_DIRECTORY
```

Run Maya using the standalone Python supplied with a licensed installation.
The tests used a separate temporary Maya preferences directory. The example
uses Maya API points in centimetres. The adapter converts them to metres
for the shared distance node, checks the revision and stable IDs, and
writes cluster weights to a separate output. The cluster handle remains
editable. Its initial X translation is only a display offset. In Blender,
the adapter authors the existing Geometry Nodes group on a duplicate.
Neither host requires the other to run.

Both examples save and reopen the initial 1.2 m radius and edited 2.4 m
radius. They set the displacement to −0.30 m, −0.05 m and then −0.30 m
again. Each host checks weights and displacements against the
[known edge paths](../examples/interop/fold_control.py) and refuses a
stale input. In a Windows x64 test with Blender 5.2.3 and Maya 2026 the
number of nonzero weights increased from 3 to 6. The maximum displacement
difference was below 1.2e-8 m across 72 ID-matched observations. The
1 cm spatial gap from `a0` to `e0` is a 4.01 m edge path. That rear tip
stayed unchanged at both radii. Mesh-only and full packages were checked
separately. These are explicit evaluations, with no live host callback.
