# Monocular Camera Tracking (First Slice)

`dcc_compute_render::camera_track` provides a deterministic, pure-Rust (`f64`) monocular camera-motion estimator and relative camera-track contract with no OpenUSD runtime dependency.

## Scope

- Tracks supplied 2D image observations with source timestamps, explicit intrinsics/distortion hypothesis, foreground exclusion masks, and per-observation confidence.
- Explicitly carries coordinate handedness, world up axis, lens convention (`pinhole_open_cv` / `pinhole_open_gl`), pixel-center convention (`half_integer` / `integer`), timebase, scale ambiguity (`relative_unknown_metric`), and chosen `creative_scale`. Input `uv` observations always use a top-left image pixel origin (`+u` right, `+v` down); `lens_convention` defines the 3D camera-local axes (`+Y down, +Z forward` for OpenCV; `+Y up, -Z forward` for OpenGL).
- Strictly separates `holdout_track_ids` from two-view essential-matrix consensus initialization, DLT triangulation, and Gauss-Newton bundle refinement so independent holdout reprojection residuals (`median_px`, `p95_px`, `rmse_px`, `max_px`, `coverage`) are never contaminated by training.
- Classifies degenerate and negative sequences honestly: `rejected_static`, `rejected_low_parallax`, `rejected_moving_foreground`, and `rejected_underconstrained`, while emitting rolling-shutter and planar-degeneracy warnings.
- Exports both row-major 4x4 `world_to_camera` and `camera_to_world` matrices per frame (in the requested right-handed `up_axis` world frame), plus an optional dependency-free `export_camera_usda` camera-only USDA writer (converting OpenCV camera-to-world matrices to `UsdGeomCamera`'s `+Y up, -Z forward` local frame before transposing for USD row-vector multiplication, and writing `focalLength`, `horizontalAperture`, `verticalAperture`, `horizontalApertureOffset`, and `verticalApertureOffset` from `(fx, fy, cx, cy)`).

## CLI / MCP

Invoke via `dcc-compute render track-camera examples/render/track-camera.json` or MCP tool `compute_render_ops__track_camera`.

## Limitations

- Geometry is strictly relative; never claims absolute metric scale, dense scene depth, or physical lens calibration unless explicitly provided as calibrated input.
- Only `right_handed` coordinate conventions and strictly increasing `frame_index` values are supported.
- `export_camera_usda` supports pinhole intrinsics only (`distortion: none`); Brown-Conrady distorted requests are explicitly rejected until observations are undistorted prior to export.
- Public fixtures are synthetic only; no private footage or assets are included.
