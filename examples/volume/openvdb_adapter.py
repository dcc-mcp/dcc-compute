"""OpenVDB interchange for a trusted, explicitly selected Compute grid.

Run in a host Python with NumPy and the openvdb module. Retain the input
recipe and JSON state separately for double-precision continuation.
"""
import json
from pathlib import Path

import numpy as np
import openvdb as vdb


# The velocity components live at distinct faces of a MAC cell.
FIELDS = ("density", "temperature_delta_k", "velocity_delta_x",
          "velocity_delta_y", "velocity_delta_z")


def fields(state):
    shape = tuple(state["resolution"])
    if (len(shape) != 3 or any(n < 4 or n > 128 or n % 4 for n in shape)
            or int(np.prod(shape)) > 65536):
        raise ValueError("Invalid volume shape")
    values = np.zeros((5,) + shape, dtype=np.float32)
    seen = set()
    for tile in state["tiles"]:
        base = tile["origin"]
        if len(base) != 3 or any(k < 0 or k >= n or k % 4 for k, n in zip(base, shape)):
            raise ValueError("Invalid tile origin")
        for voxel in tile["cells"]:
            i = voxel["index"]
            if not 0 <= i < 64:
                raise ValueError("Invalid local cell index")
            p = (base[0] + i % 4, base[1] + i//4 % 4, base[2] + i//16)
            if p in seen:
                raise ValueError("Duplicate input coordinate")
            seen.add(p)
            values[:, p[0], p[1], p[2]] = (voxel["density_kg_m3"],
                                            voxel["temperature_delta_k"],
                                            *voxel["velocity_delta_m_s"])
    if not np.isfinite(values).all() or values[0].min() < 0:
        raise ValueError("Invalid field values")
    return values


def offset(state, field):
    return tuple(x + state["voxel_m"] * (1. if k + 2 == field else 0.5)
                 for k, x in enumerate(state["origin_m"]))


def metadata(state):
    data = {k: state[k] for k in ("revision", "step_index", "time_s", "origin_m",
                                  "resolution", "voxel_m", "background_m_s")}
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write(path, state):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    grids = []
    for i, values in enumerate(fields(state)):
        grid = vdb.FloatGrid()
        grid.name = FIELDS[i]
        if i == 0:
            grid.gridClass = vdb.GridClass.FOG_VOLUME
        transform = vdb.createLinearTransform(state["voxel_m"])
        transform.postTranslate(offset(state, i))
        grid.transform = transform
        grid["compute_simulation"] = metadata(state)
        grid.copyFromArray(values)
        grids.append(grid)
    vdb.write(str(path), grids=grids)


def verify(path, state):
    """Read each saved grid afresh, including its transform and metadata."""
    for i, expected in enumerate(fields(state)):
        grid = vdb.read(str(path), FIELDS[i])
        if grid["compute_simulation"] != metadata(state):
            raise ValueError("Stale simulation state")
        anchor = np.asarray(offset(state, i))
        transform = grid.transform
        for axis in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            point = anchor + state["voxel_m"] * np.asarray(axis)
            if not np.allclose(transform.indexToWorld(axis), point, rtol=0., atol=1e-10):
                raise ValueError("Incorrect grid sampling transform")
        actual = np.empty_like(expected)
        grid.copyToArray(actual)
        if (not np.array_equal(expected, actual)
                or grid.activeVoxelCount() != np.count_nonzero(expected)):
            raise ValueError("Grid readback mismatch for " + FIELDS[i])
    return True
