"""Read LINEMOD evaluation data from a local BOP layout. No network or scene access."""
import json
import re

import numpy as np
from PIL import Image


def read_model(path):
    # The BOP LM evaluation mesh is little-endian XYZ with indexed triangles.
    with path.open("rb") as stream:
        header = []
        for _ in range(40):
            line = stream.readline(256).decode("ascii").strip()
            if line == "end_header":
                break
            if not line.startswith("comment "):
                header.append(line)
        else:
            raise ValueError("Incomplete PLY header")
        if (len(header) != 8 or header[:2] != ["ply", "format binary_little_endian 1.0"]
                or header[3:6] != ["property float x", "property float y", "property float z"]
                or header[7] != "property list uchar int vertex_indices"):
            raise ValueError("Expected the BOP LM models_eval PLY layout")

        def count(line, part):
            match = re.fullmatch("element " + part + " ([0-9]+)", line)
            if not match or not 1 <= int(match[1]) <= 50000:
                raise ValueError("Bad model element count")
            return int(match[1])

        n, m = count(header[2], "vertex"), count(header[6], "face")
        points = np.fromfile(stream, dtype="<f4", count=n*3).astype(np.float64).reshape(n, 3)
        faces = np.fromfile(stream, dtype=[("count", "u1"), ("indices", "<i4", (3,))], count=m)
        indices = faces["indices"]
        if (len(faces) != m or not np.all(faces["count"] == 3)
                or not np.isfinite(points).all() or indices.min() < 0 or indices.max() >= n):
            raise ValueError("Invalid indexed mesh")
        return points, indices.copy()


def read_view(root, number):
    scene = root / "test" / "000012"

    def entry(file):
        return json.loads((scene / file).read_bytes())[str(number)]

    camera = entry("scene_camera.json")
    gt, = entry("scene_gt.json")
    if gt["obj_id"] != 12:
        raise ValueError("Unexpected model identity")

    def raster(kind):
        stem = "{:06d}".format(number)
        if kind.startswith("mask"):
            stem += "_000000"
        with Image.open(scene / kind / (stem + ".png")) as image:
            if image.size != (640, 480):
                raise ValueError("Unexpected sensor dimensions")
            return np.array(image)

    rgb = raster("rgb")
    depth = raster("depth").astype(np.float64) * camera["depth_scale"]
    mask = raster("mask") != 0
    visible = raster("mask_visib") != 0
    if (not mask.any() or not visible.any() or (visible & ~mask).any()
            or depth.shape != mask.shape or rgb.shape != mask.shape + (3,)):
        raise ValueError("Invalid BOP view")
    yy, xx = np.nonzero(mask)
    # Keep a 32-pixel context around the annotated silhouette throughout the edit.
    x0, y0 = int(xx.min()) - 32, int(yy.min()) - 32
    x1, y1 = int(xx.max()) + 33, int(yy.max()) + 33
    if x0 < 0 or y0 < 0 or x1 > 640 or y1 > 480:
        raise ValueError("Reference too close to the sensor edge")
    window = np.s_[y0:y1, x0:x1]
    rotation = np.asarray(gt["cam_R_m2c"]).reshape(3, 3)
    origin = np.linalg.solve(rotation, -np.asarray(gt["cam_t_m2c"]))
    fx, skew, cx, cross_axis, fy, cy, a, b, c = camera["cam_K"]
    if (skew, cross_axis, a, b, c) != (0, 0, 0, 0, 1):
        raise ValueError("Expected zero-skew pinhole calibration")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or np.linalg.det(rotation) < 0:
        raise ValueError("Expected a proper object-to-camera rotation")
    label = "lm12-{:06d}".format(number)
    cal = dict(focal_px=[fx, fy], principal_px=[cx + 0.5 - x0, cy + 0.5 - y0],
               right=rotation[0].tolist(), up=(-rotation[1]).tolist(),
               forward=rotation[2].tolist(), position=origin.tolist(), calibration_id=label)

    def binary(values):
        return dict(kind="binary", values=values[window].astype(np.uint8).ravel().tolist())

    request = dict(schema_version=1, revision="width-study-v1", unit="millimeters",
                   camera=cal, expected_calibration_id=label, camera_calibrated=True,
                   scale_known=True, image_width=x1-x0, image_height=y1-y0,
                   reference_mask=binary(mask), occluded_mask=binary(mask & ~visible),
                   provenance="BOP LM, Hinterstoisser et al., ACCV 2012, CC BY 4.0")
    return request, depth[window], visible[window], [x0,y0,x1,y1]


def triangles(points, faces, factor):
    positions = points.copy()
    positions[:, 0] *= factor
    vertices = positions.round(4).tolist()
    return [dict(object_id="lm12", face_id=str(i), vertices=[vertices[j] for j in tri])
            for i, tri in enumerate(faces.tolist())]


def evaluate(sdk, view, candidates):
    request = dict(view[0], candidate_faces=candidates)
    reply = sdk.invoke("mesh", "reference-contour", request)
    if not reply["ok"]:
        raise ValueError(reply["message"])
    result = reply["report"]
    if result["calibration_status"] != "calibrated":
        raise ValueError("Unverified calibration: " + str(result["calibration_status"]))
    field = result["contour"]
    depth = np.asarray(field["depth"], dtype=float).reshape(view[1].shape)
    if np.isfinite(depth[[0, -1], :]).any() or np.isfinite(depth[:, [0, -1]]).any():
        raise ValueError("Candidate left the fixed measurement region")
    return result, depth


def compare(view, before, after):
    sensor, visible = view[1], view[2]
    support = visible & (sensor > 0) & np.isfinite(before[1]) & np.isfinite(after[1])
    if not support.any():
        raise ValueError("No common valid depths")

    def measurements(pair):
        report, depth = pair
        distances = np.abs(sensor[support] - depth[support])
        contour = report["contour"]
        return dict(iou=report["geometry_iou"], extra=report["extra"]["pixel_count"],
                    missing=report["missing"]["pixel_count"],
                    p95_px=max(contour[name]["p95_px"] for name in
                               ("candidate_to_reference", "reference_to_candidate")),
                    depth_median_mm=float(np.median(distances)),
                    depth_p95_mm=float(np.percentile(distances, 95)))

    return dict(common_depth_count=int(support.sum()), visible_pixels=int(visible.sum()),
                unknown=before[0]["unknown_unscored_pixels"], before=measurements(before),
                after=measurements(after))
