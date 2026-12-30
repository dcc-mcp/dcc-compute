//! Read-only host-neutral calibrated reference projection and geometry discrepancy assessment.
//!
//! Computes deterministic silhouette IoU, extra/missing discrepancy bounding boxes with stable
//! candidate face attribution, landmark reprojection errors, and explicit uncertainty/calibration
//! status. Appearance/texture differences are tracked separately and never treated as geometry
//! discrepancies. Never infers unknown camera pose/scale, fabricates single-photo depth, or
//! mutates candidate geometry.
use crate::{cross, dot, finite, len, sub, Unit, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
pub mod contour;

/// Camera calibration and projection parameters (pinhole model).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    /// Focal length in pixels `[fx, fy]`.
    pub focal_px: [f64; 2],
    /// Principal point in pixels `[cx, cy]`.
    pub principal_px: [f64; 2],
    /// World-space camera origin in snapshot units.
    pub position: V,
    /// Unit-length camera right axis in world space.
    pub right: V,
    /// Unit-length camera up axis in world space (points toward -y in image space).
    pub up: V,
    /// Unit-length camera forward axis in world space (points into scene, +z).
    pub forward: V,
    /// Optional explicit calibration signature to verify camera identity.
    #[serde(default)]
    pub calibration_id: Option<String>,
}

/// Binary pixel mask specification in image coordinates (`[0, width) x [0, height)`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MaskSpec {
    /// Inclusive-min, exclusive-max axis-aligned boxes `[x0, y0, x1, y1]`.
    Bboxes { boxes: Vec<[u32; 4]> },
    /// Row-major binary pixels (`0` = outside, non-zero = inside), length `width * height`.
    Binary { values: Vec<u8> },
}

/// Visibility state of a landmark observation.
#[derive(Debug, Copy, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LandmarkVisibility {
    Visible,
    Occluded,
    Hidden,
    Unknown,
}

/// Reference 2D landmark paired with an optional 3D world-space anchor.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Landmark {
    pub id: String,
    pub position_px: [f64; 2],
    #[serde(default)]
    pub world_position: Option<V>,
    pub visibility: LandmarkVisibility,
}

/// Candidate mesh triangle with stable identifiers for read-only projection.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedFaceInput {
    pub object_id: String,
    pub face_id: String,
    #[serde(default)]
    pub component_id: Option<String>,
    pub vertices: [V; 3],
    /// Optional explicit backface flag from the caller/adapter.
    #[serde(default)]
    pub is_backface: Option<bool>,
}

/// Input snapshot for read-only calibrated reference projection.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceProjectionInput {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub image_width: u32,
    pub image_height: u32,
    /// Optional calibrated camera. If absent, pose is marked unknown and never inferred.
    #[serde(default)]
    pub camera: Option<Camera>,
    /// Whether the world scale is known. Defaults to true.
    #[serde(default = "default_true")]
    pub scale_known: bool,
    /// Whether the camera calibration is verified. Defaults to true.
    #[serde(default = "default_true")]
    pub camera_calibrated: bool,
    /// Optional expected camera calibration ID to detect mismatch.
    #[serde(default)]
    pub expected_calibration_id: Option<String>,
    /// Reference silhouette mask.
    pub reference_mask: MaskSpec,
    /// Optional mask of occluded/hidden/unobservable pixels (excluded from scoring).
    #[serde(default)]
    pub occluded_mask: Option<MaskSpec>,
    /// Optional candidate appearance/texture signature (kept strictly separate from geometry).
    #[serde(default)]
    pub candidate_appearance_id: Option<String>,
    /// Optional reference appearance/texture signature (kept strictly separate from geometry).
    #[serde(default)]
    pub reference_appearance_id: Option<String>,
    /// Optional landmarks for pixel reprojection error reporting.
    #[serde(default)]
    pub landmarks: Vec<Landmark>,
    /// Candidate mesh faces in snapshot units.
    pub candidate_faces: Vec<ProjectedFaceInput>,
    /// Optional caller-supplied assumptions.
    #[serde(default)]
    pub assumptions: Vec<String>,
    /// Optional provenance metadata string.
    #[serde(default)]
    pub provenance: Option<String>,
    /// IoU threshold below which a calibrated camera is flagged as `calibration_mismatch`.
    #[serde(default = "default_mismatch_iou")]
    pub mismatch_iou_threshold: f64,
}

fn default_true() -> bool {
    true
}

fn default_mismatch_iou() -> f64 {
    0.05
}

/// Per-landmark reprojection result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandmarkError {
    pub id: String,
    pub visibility: LandmarkVisibility,
    pub scored: bool,
    pub projected_px: Option<[f64; 2]>,
    pub reprojection_error_px: Option<f64>,
    pub reason: Option<String>,
}

/// Discrepancy region summary using half-open image bounding box `[x0, y0, x1, y1]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscrepancyRegion {
    pub pixel_count: usize,
    pub bbox: Option<[u32; 4]>,
    pub face_ids: Vec<String>,
}

/// Explicit uncertainty or calibration finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UncertaintyEntry {
    pub code: String,
    pub message: String,
}

/// Output report for read-only calibrated reference projection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceProjectionReport {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub status: String,
    pub calibration_status: String,
    pub image_width: u32,
    pub image_height: u32,
    pub reference_pixels: usize,
    pub candidate_pixels: usize,
    pub intersection_pixels: usize,
    pub union_pixels: usize,
    pub geometry_iou: Option<f64>,
    pub extra: DiscrepancyRegion,
    pub missing: DiscrepancyRegion,
    pub unknown_unscored_pixels: usize,
    pub backfacing_faces_skipped: usize,
    pub appearance_change_detected: bool,
    pub appearance_note: String,
    pub landmarks: Vec<LandmarkError>,
    pub mean_reprojection_error_px: Option<f64>,
    pub max_reprojection_error_px: Option<f64>,
    pub assumptions: Vec<String>,
    pub provenance: Option<String>,
    pub uncertainty: Vec<UncertaintyEntry>,
    pub read_only: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contour: Option<contour::ContourReport>,
}

/// Maximum allowed pixel count (`width * height`) for projection buffers to bound memory use.
pub const MAX_IMAGE_PIXELS: usize = 4096 * 4096;

fn rasterize_mask(spec: &MaskSpec, width: u32, height: u32) -> Result<Vec<bool>, String> {
    let total = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    if total > MAX_IMAGE_PIXELS {
        return Err(format!(
            "image dimensions {width}x{height} ({total} pixels) exceed maximum allowed {MAX_IMAGE_PIXELS} pixels"
        ));
    }
    let mut out = vec![false; total];
    match spec {
        MaskSpec::Bboxes { boxes } => {
            let mut remaining = MAX_IMAGE_PIXELS * 4;
            for b in boxes {
                let [x0, y0, x1, y1] = *b;
                if x0 > x1 || y0 > y1 || x1 > width || y1 > height {
                    return Err("mask bbox out of image bounds".into());
                }
                remaining = remaining
                    .checked_sub((x1 - x0) as usize * (y1 - y0) as usize)
                    .ok_or("mask work budget exceeded")?;
                for y in y0..y1 {
                    let row = y as usize * width as usize;
                    for x in x0..x1 {
                        out[row + x as usize] = true;
                    }
                }
            }
        }
        MaskSpec::Binary { values } => {
            if values.len() != total {
                return Err(format!(
                    "binary mask length {} does not match image size {}",
                    values.len(),
                    total
                ));
            }
            for (i, v) in values.iter().enumerate() {
                out[i] = *v != 0;
            }
        }
    }
    Ok(out)
}

fn validate_camera(cam: &Camera) -> Result<(), String> {
    if cam.focal_px.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("camera focal_px must be positive and finite".into());
    }
    if cam.principal_px.iter().any(|v| !v.is_finite()) {
        return Err("camera principal_px must be finite".into());
    }
    if !finite(cam.position) || !finite(cam.right) || !finite(cam.up) || !finite(cam.forward) {
        return Err("camera vectors must be finite".into());
    }
    if len(cam.right) <= 1e-12 || len(cam.up) <= 1e-12 || len(cam.forward) <= 1e-12 {
        return Err("camera axes must be non-zero".into());
    }
    const EPS: f64 = 1e-3;
    if (len(cam.right) - 1.0).abs() > EPS
        || (len(cam.up) - 1.0).abs() > EPS
        || (len(cam.forward) - 1.0).abs() > EPS
    {
        return Err("camera axes must be unit-length".into());
    }
    if dot(cam.right, cam.up).abs() > EPS
        || dot(cam.right, cam.forward).abs() > EPS
        || dot(cam.up, cam.forward).abs() > EPS
    {
        return Err("camera axes must be orthogonal".into());
    }
    Ok(())
}

fn project_point(cam: &Camera, p: V) -> Option<([f64; 2], f64)> {
    let rel = sub(p, cam.position);
    let x = dot(rel, cam.right);
    let y = dot(rel, cam.up);
    let z = dot(rel, cam.forward);
    if !z.is_finite() || z <= 1e-9 {
        return None;
    }
    let u = cam.principal_px[0] + cam.focal_px[0] * (x / z);
    let v = cam.principal_px[1] - cam.focal_px[1] * (y / z);
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    Some(([u, v], z))
}

fn edge_fn(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Evaluates read-only calibrated reference projection and returns structured discrepancies.
pub fn project_reference(
    input: ReferenceProjectionInput,
) -> Result<ReferenceProjectionReport, String> {
    project(input, false)
}

pub fn project_contours(
    input: ReferenceProjectionInput,
) -> Result<ReferenceProjectionReport, String> {
    if u64::from(input.image_width) * u64::from(input.image_height) > 262144 {
        return Err("contour image exceeds pixel budget".into());
    }
    project(input, true)
}

pub(crate) fn raster_triangle(
    [p0, p1, p2]: [[f64; 2]; 3],
    width: u32,
    height: u32,
    work: &mut u64,
    mut visit: impl FnMut(usize, [f64; 3]),
) -> Result<(), String> {
    let area = edge_fn(p0, p1, p2);
    if !area.is_finite() {
        return Err("unrepresentable projected area".into());
    }
    if area.abs() <= 1e-12 {
        return Ok(());
    }

    let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as u32;
    let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().min(width as f64) as u32;
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as u32;
    let max_y = p0[1].max(p1[1]).max(p2[1]).ceil().min(height as f64) as u32;

    *work = work
        .checked_sub(
            u64::from(max_x.saturating_sub(min_x)) * u64::from(max_y.saturating_sub(min_y)),
        )
        .ok_or("projection work budget exceeded")?;
    for y in min_y..max_y {
        let py = y as f64 + 0.5;
        for x in min_x..max_x {
            let px = x as f64 + 0.5;
            let w0 = edge_fn(p1, p2, [px, py]) / area;
            let w1 = edge_fn(p2, p0, [px, py]) / area;
            let w2 = edge_fn(p0, p1, [px, py]) / area;
            if w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9 {
                visit(y as usize * width as usize + x as usize, [w0, w1, w2]);
            }
        }
    }
    Ok(())
}

fn project(
    mut input: ReferenceProjectionInput,
    include_contour: bool,
) -> Result<ReferenceProjectionReport, String> {
    if input.schema_version != 1 || input.revision.is_empty() {
        return Err("schema_version must be 1 and revision must be non-empty".into());
    }
    if input.image_width == 0 || input.image_height == 0 {
        return Err("image_width and image_height must be positive".into());
    }
    if !input.mismatch_iou_threshold.is_finite()
        || !(0.0..=1.0).contains(&input.mismatch_iou_threshold)
    {
        return Err("mismatch_iou_threshold must be finite within [0, 1]".into());
    }

    let ref_mask = rasterize_mask(&input.reference_mask, input.image_width, input.image_height)?;
    let occluded = match &input.occluded_mask {
        Some(m) => rasterize_mask(m, input.image_width, input.image_height)?,
        None => vec![false; ref_mask.len()],
    };

    let appearance_change_detected = match (
        input.reference_appearance_id.as_deref(),
        input.candidate_appearance_id.as_deref(),
    ) {
        (Some(r), Some(c)) => r != c,
        _ => false,
    };

    let mut uncertainty = Vec::new();
    let mut assumptions = std::mem::take(&mut input.assumptions);
    assumptions.push("read_only_calibrated_pinhole_projection".into());
    assumptions.push("appearance_and_texture_changes_excluded_from_geometry_iou".into());

    if !input.scale_known {
        uncertainty.push(UncertaintyEntry {
            code: "unknown_scale".into(),
            message: "World scale is marked unknown; scale was not inferred.".into(),
        });
    }

    let Some(cam) = input.camera.as_ref() else {
        uncertainty.push(UncertaintyEntry {
            code: "unknown_pose".into(),
            message: "Camera pose is missing; projection skipped without inferring pose or single-photo depth.".into(),
        });
        let ref_px = ref_mask
            .iter()
            .zip(occluded.iter())
            .filter(|(r, o)| **r && !**o)
            .count();
        let unknown_px = occluded.iter().filter(|o| **o).count();
        return Ok(ReferenceProjectionReport {
            schema_version: 1,
            revision: input.revision,
            unit: input.unit,
            status: "unknown_pose".into(),
            calibration_status: "unknown_pose".into(),
            image_width: input.image_width,
            image_height: input.image_height,
            reference_pixels: ref_px,
            candidate_pixels: 0,
            intersection_pixels: 0,
            union_pixels: ref_px,
            geometry_iou: None,
            extra: DiscrepancyRegion {
                pixel_count: 0,
                bbox: None,
                face_ids: Vec::new(),
            },
            missing: DiscrepancyRegion {
                pixel_count: 0,
                bbox: None,
                face_ids: Vec::new(),
            },
            unknown_unscored_pixels: unknown_px,
            backfacing_faces_skipped: 0,
            appearance_change_detected,
            appearance_note: if appearance_change_detected {
                "Appearance signature differs; geometry is unaffected.".into()
            } else {
                "No appearance difference flagged.".into()
            },
            landmarks: Vec::new(),
            mean_reprojection_error_px: None,
            max_reprojection_error_px: None,
            assumptions,
            provenance: input.provenance,
            uncertainty,
            read_only: true,
            contour: None,
        });
    };

    validate_camera(cam)?;

    let mut calibration_mismatch = !input.camera_calibrated;
    if !input.camera_calibrated {
        uncertainty.push(UncertaintyEntry {
            code: "uncalibrated_camera".into(),
            message: "Camera calibration is flagged as unverified.".into(),
        });
    }
    if let Some(expected) = input.expected_calibration_id.as_deref() {
        match cam.calibration_id.as_deref() {
            Some(actual) if actual == expected => {}
            Some(actual) => {
                calibration_mismatch = true;
                uncertainty.push(UncertaintyEntry {
                    code: "calibration_id_mismatch".into(),
                    message: format!(
                        "Expected calibration id '{expected}' does not match camera '{actual}'."
                    ),
                });
            }
            None => {
                calibration_mismatch = true;
                uncertainty.push(UncertaintyEntry {
                    code: "calibration_id_missing".into(),
                    message: format!(
                        "Expected calibration id '{expected}' but camera calibration_id is missing."
                    ),
                });
            }
        }
    }

    let total = ref_mask.len();
    let mut depth_buf = vec![f64::INFINITY; total];
    let mut face_buf: Vec<Option<&str>> = vec![None; total];
    let mut backfacing_faces_skipped = 0usize;

    let mut seen_fids = BTreeSet::new();
    let mut work = 128_000_000_u64;
    for f in &input.candidate_faces {
        if include_contour && f.object_id.trim().is_empty() {
            return Err("missing contour object identity".into());
        }
        if f.face_id.is_empty() || !seen_fids.insert(f.face_id.as_str()) {
            return Err("missing or duplicate candidate face_id".into());
        }
        if f.vertices.iter().any(|v| !finite(*v)) {
            return Err("candidate face vertex is non-finite".into());
        }
        let n = cross(
            sub(f.vertices[1], f.vertices[0]),
            sub(f.vertices[2], f.vertices[0]),
        );
        let center = [
            (f.vertices[0][0] + f.vertices[1][0] + f.vertices[2][0]) / 3.0,
            (f.vertices[0][1] + f.vertices[1][1] + f.vertices[2][1]) / 3.0,
            (f.vertices[0][2] + f.vertices[1][2] + f.vertices[2][2]) / 3.0,
        ];
        let to_cam = sub(cam.position, center);
        let auto_backface = len(n) > 1e-12 && dot(n, to_cam) < 0.0;
        if f.is_backface.unwrap_or(auto_backface) {
            backfacing_faces_skipped += 1;
            continue;
        }

        let (Some((p0, z0)), Some((p1, z1)), Some((p2, z2))) = (
            project_point(cam, f.vertices[0]),
            project_point(cam, f.vertices[1]),
            project_point(cam, f.vertices[2]),
        ) else {
            if include_contour {
                return Err("unprojectable triangle in contour request".into());
            }
            continue;
        };

        raster_triangle(
            [p0, p1, p2],
            input.image_width,
            input.image_height,
            &mut work,
            |idx, [w0, w1, w2]| {
                let inv_z = w0 / z0 + w1 / z1 + w2 / z2;
                if !inv_z.is_finite() || inv_z <= 0.0 {
                    return;
                }
                let z = 1.0 / inv_z;

                if z < depth_buf[idx]
                    || (z == depth_buf[idx]
                        && face_buf[idx].is_some_and(|id| f.face_id.as_str() < id))
                {
                    depth_buf[idx] = z;
                    face_buf[idx] = Some(f.face_id.as_str());
                }
            },
        )?;
    }

    let mut reference_pixels = 0usize;
    let mut candidate_pixels = 0usize;
    let mut intersection_pixels = 0usize;
    let mut union_pixels = 0usize;
    let mut unknown_unscored_pixels = 0usize;

    let mut extra_count = 0usize;
    let mut extra_bbox: Option<[u32; 4]> = None;
    let mut extra_faces = BTreeSet::new();

    let mut missing_count = 0usize;
    let mut missing_bbox: Option<[u32; 4]> = None;

    for y in 0..input.image_height {
        let row = y as usize * input.image_width as usize;
        for x in 0..input.image_width {
            let idx = row + x as usize;
            if occluded[idx] {
                unknown_unscored_pixels += 1;
                continue;
            }
            let r = ref_mask[idx];
            let c_face = face_buf[idx];
            let c = c_face.is_some();
            if r {
                reference_pixels += 1;
            }
            if c {
                candidate_pixels += 1;
            }
            if r && c {
                intersection_pixels += 1;
            }
            if r || c {
                union_pixels += 1;
            }
            if c && !r {
                extra_count += 1;
                if let Some(fid) = c_face {
                    extra_faces.insert(fid.to_string());
                }
                extra_bbox = Some(match extra_bbox {
                    Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1)],
                    None => [x, y, x + 1, y + 1],
                });
            }
            if r && !c {
                missing_count += 1;
                missing_bbox = Some(match missing_bbox {
                    Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1)],
                    None => [x, y, x + 1, y + 1],
                });
            }
        }
    }

    let geometry_iou = if union_pixels > 0 {
        Some(intersection_pixels as f64 / union_pixels as f64)
    } else {
        None
    };

    if reference_pixels > 0 && (candidate_pixels > 0 || !input.candidate_faces.is_empty()) {
        if let Some(iou) = geometry_iou {
            if iou < input.mismatch_iou_threshold {
                calibration_mismatch = true;
                uncertainty.push(UncertaintyEntry {
                    code: "calibration_mismatch".into(),
                    message: format!(
                        "Projected silhouette IoU ({iou:.4}) is below threshold ({:.4}); camera pose or calibration mismatch suspected.",
                        input.mismatch_iou_threshold
                    ),
                });
            }
        }
    }

    let mut lm_reports = Vec::with_capacity(input.landmarks.len());
    let mut lm_errors = Vec::new();
    for lm in &input.landmarks {
        if lm.visibility != LandmarkVisibility::Visible {
            lm_reports.push(LandmarkError {
                id: lm.id.clone(),
                visibility: lm.visibility,
                scored: false,
                projected_px: None,
                reprojection_error_px: None,
                reason: Some("landmark_not_visible_unscored".into()),
            });
            continue;
        }
        let Some(wp) = lm.world_position else {
            lm_reports.push(LandmarkError {
                id: lm.id.clone(),
                visibility: lm.visibility,
                scored: false,
                projected_px: None,
                reprojection_error_px: None,
                reason: Some("missing_world_position".into()),
            });
            continue;
        };
        match project_point(cam, wp) {
            Some((proj, _)) => {
                let dx = proj[0] - lm.position_px[0];
                let dy = proj[1] - lm.position_px[1];
                let err = (dx * dx + dy * dy).sqrt();
                lm_errors.push(err);
                lm_reports.push(LandmarkError {
                    id: lm.id.clone(),
                    visibility: lm.visibility,
                    scored: true,
                    projected_px: Some(proj),
                    reprojection_error_px: Some(err),
                    reason: None,
                });
            }
            None => {
                lm_reports.push(LandmarkError {
                    id: lm.id.clone(),
                    visibility: lm.visibility,
                    scored: false,
                    projected_px: None,
                    reprojection_error_px: None,
                    reason: Some("landmark_behind_camera".into()),
                });
            }
        }
    }

    let (mean_reprojection_error_px, max_reprojection_error_px) = if lm_errors.is_empty() {
        (None, None)
    } else {
        let sum: f64 = lm_errors.iter().sum();
        let max = lm_errors.iter().copied().fold(0.0_f64, f64::max);
        (Some(sum / lm_errors.len() as f64), Some(max))
    };

    let calibration_status = if calibration_mismatch {
        "calibration_mismatch"
    } else if !input.scale_known {
        "unknown_scale"
    } else {
        "calibrated"
    };

    let status = if calibration_mismatch {
        "calibration_mismatch"
    } else if !input.scale_known {
        "uncertain_scale"
    } else {
        "evaluated"
    };

    let appearance_note = if appearance_change_detected {
        "Appearance signature differs from reference; geometry IoU is computed solely from silhouette projection.".into()
    } else {
        "No appearance difference detected.".into()
    };

    let contour = if include_contour && !calibration_mismatch {
        Some(contour::evaluate(
            &input, &ref_mask, &occluded, &face_buf, &depth_buf,
        )?)
    } else {
        None
    };
    Ok(ReferenceProjectionReport {
        schema_version: 1,
        revision: input.revision,
        unit: input.unit,
        status: status.into(),
        calibration_status: calibration_status.into(),
        image_width: input.image_width,
        image_height: input.image_height,
        reference_pixels,
        candidate_pixels,
        intersection_pixels,
        union_pixels,
        geometry_iou,
        extra: DiscrepancyRegion {
            pixel_count: extra_count,
            bbox: extra_bbox,
            face_ids: extra_faces.into_iter().collect(),
        },
        missing: DiscrepancyRegion {
            pixel_count: missing_count,
            bbox: missing_bbox,
            face_ids: Vec::new(),
        },
        unknown_unscored_pixels,
        backfacing_faces_skipped,
        appearance_change_detected,
        appearance_note,
        landmarks: lm_reports,
        mean_reprojection_error_px,
        max_reprojection_error_px,
        assumptions,
        provenance: input.provenance,
        uncertainty,
        read_only: true,
        contour,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ortho_like_camera() -> Camera {
        // Place camera at z = -1000 with focal_px = 1000 so world coordinates at z = 0
        // map 1:1 to pixel coordinates (x, y) around image center (50, 50).
        Camera {
            focal_px: [1000.0, 1000.0],
            principal_px: [50.0, 50.0],
            position: [50.0, 50.0, -1000.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, -1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            calibration_id: Some("cam-synth-1".into()),
        }
    }

    fn quad_faces(
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        f0: &str,
        f1: &str,
    ) -> Vec<ProjectedFaceInput> {
        // Clockwise in image space (y down) so cross(v1-v0, v2-v0) points toward -z (toward camera).
        let a = [x0, y0, 0.0];
        let b = [x1, y0, 0.0];
        let c = [x1, y1, 0.0];
        let d = [x0, y1, 0.0];
        vec![
            ProjectedFaceInput {
                object_id: "obj".into(),
                face_id: f0.into(),
                component_id: None,
                vertices: [a, c, b],
                is_backface: None,
            },
            ProjectedFaceInput {
                object_id: "obj".into(),
                face_id: f1.into(),
                component_id: None,
                vertices: [a, d, c],
                is_backface: None,
            },
        ]
    }

    fn base_input(candidate_faces: Vec<ProjectedFaceInput>) -> ReferenceProjectionInput {
        ReferenceProjectionInput {
            schema_version: 1,
            revision: "rev-1".into(),
            unit: Unit::Meters,
            image_width: 100,
            image_height: 100,
            camera: Some(ortho_like_camera()),
            scale_known: true,
            camera_calibrated: true,
            expected_calibration_id: Some("cam-synth-1".into()),
            reference_mask: MaskSpec::Bboxes {
                boxes: vec![[30, 30, 70, 70]],
            },
            occluded_mask: None,
            candidate_appearance_id: None,
            reference_appearance_id: None,
            landmarks: Vec::new(),
            candidate_faces,
            assumptions: Vec::new(),
            provenance: Some("synthetic-oracle".into()),
            mismatch_iou_threshold: 0.05,
        }
    }

    #[test]
    fn oracle_1_exact_reference_mask_1600px_iou_1() {
        let r = project_reference(base_input(quad_faces(30., 30., 70., 70., "10", "11"))).unwrap();
        assert_eq!(r.status, "evaluated");
        assert_eq!(r.reference_pixels, 1600);
        assert_eq!(r.candidate_pixels, 1600);
        assert_eq!(r.intersection_pixels, 1600);
        assert_eq!(r.geometry_iou, Some(1.0));
        assert_eq!(r.extra.pixel_count, 0);
        assert_eq!(r.missing.pixel_count, 0);
    }

    #[test]
    fn oracle_2_extra_400px_bbox_and_stable_faces_20_21() {
        let mut faces = quad_faces(30., 30., 70., 70., "10", "11");
        faces.extend(quad_faces(70., 30., 80., 70., "20", "21"));
        let r = project_reference(base_input(faces)).unwrap();
        assert_eq!(r.reference_pixels, 1600);
        assert_eq!(r.extra.pixel_count, 400);
        assert_eq!(r.extra.bbox, Some([70, 30, 80, 70]));
        assert_eq!(r.extra.face_ids, vec!["20".to_string(), "21".to_string()]);
        assert_eq!(r.missing.pixel_count, 0);
    }

    #[test]
    fn oracle_3_missing_400px_bbox_no_candidate_face_attribution() {
        let r = project_reference(base_input(quad_faces(30., 30., 60., 70., "10", "11"))).unwrap();
        assert_eq!(r.reference_pixels, 1600);
        assert_eq!(r.missing.pixel_count, 400);
        assert_eq!(r.missing.bbox, Some([60, 30, 70, 70]));
        assert!(r.missing.face_ids.is_empty());
        assert_eq!(r.extra.pixel_count, 0);
    }

    #[test]
    fn oracle_4_wrong_camera_explicit_calibration_mismatch() {
        let mut inp = base_input(quad_faces(30., 30., 70., 70., "10", "11"));
        if let Some(cam) = inp.camera.as_mut() {
            cam.position[0] += 80.0;
            cam.calibration_id = Some("cam-wrong".into());
        }
        let r = project_reference(inp).unwrap();
        assert_eq!(r.status, "calibration_mismatch");
        assert_eq!(r.calibration_status, "calibration_mismatch");
        assert!(r
            .uncertainty
            .iter()
            .any(|u| u.code == "calibration_id_mismatch"));
    }

    #[test]
    fn oracle_5_texture_only_change_keeps_geometry_iou_1() {
        let mut inp = base_input(quad_faces(30., 30., 70., 70., "10", "11"));
        inp.reference_appearance_id = Some("tex-a".into());
        inp.candidate_appearance_id = Some("tex-b".into());
        let r = project_reference(inp).unwrap();
        assert_eq!(r.geometry_iou, Some(1.0));
        assert!(r.appearance_change_detected);
        assert_eq!(r.extra.pixel_count, 0);
        assert_eq!(r.missing.pixel_count, 0);
    }

    #[test]
    fn oracle_6_masked_hidden_and_backside_unknown_unscored() {
        let mut faces = quad_faces(30., 30., 70., 70., "10", "11");
        faces.push(ProjectedFaceInput {
            object_id: "obj".into(),
            face_id: "back-99".into(),
            component_id: None,
            vertices: [[70., 30., 1.], [80., 30., 1.], [80., 70., 1.]],
            is_backface: Some(true),
        });
        let mut inp = base_input(faces);
        inp.occluded_mask = Some(MaskSpec::Bboxes {
            boxes: vec![[30, 30, 40, 70]],
        });
        let r = project_reference(inp).unwrap();
        assert_eq!(r.unknown_unscored_pixels, 400);
        assert_eq!(r.backfacing_faces_skipped, 1);
        assert_eq!(r.reference_pixels, 1200);
        assert_eq!(r.geometry_iou, Some(1.0));
    }

    #[test]
    fn oracle_7_visible_landmark_2px_reprojection_error() {
        let mut inp = base_input(quad_faces(30., 30., 70., 70., "10", "11"));
        inp.landmarks = vec![
            Landmark {
                id: "lm-visible".into(),
                position_px: [52.0, 50.0],
                world_position: Some([50.0, 50.0, 0.0]),
                visibility: LandmarkVisibility::Visible,
            },
            Landmark {
                id: "lm-hidden".into(),
                position_px: [90.0, 90.0],
                world_position: Some([50.0, 50.0, 0.0]),
                visibility: LandmarkVisibility::Hidden,
            },
        ];
        let r = project_reference(inp).unwrap();
        assert_eq!(r.landmarks.len(), 2);
        assert!(r.landmarks[0].scored);
        let err = r.landmarks[0].reprojection_error_px.unwrap();
        assert!((err - 2.0).abs() < 1e-6);
        assert!(!r.landmarks[1].scored);
        assert!((r.mean_reprojection_error_px.unwrap() - 2.0).abs() < 1e-6);
        assert!((r.max_reprojection_error_px.unwrap() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn off_screen_wrong_camera_without_calibration_id_change_flags_mismatch() {
        let mut inp = base_input(quad_faces(30., 30., 70., 70., "10", "11"));
        if let Some(cam) = inp.camera.as_mut() {
            cam.position[0] += 80.0;
        }
        let r = project_reference(inp).unwrap();
        assert_eq!(r.candidate_pixels, 0);
        assert_eq!(r.geometry_iou, Some(0.0));
        assert_eq!(r.status, "calibration_mismatch");
        assert_eq!(r.calibration_status, "calibration_mismatch");
        assert!(r
            .uncertainty
            .iter()
            .any(|u| u.code == "calibration_mismatch"));
    }

    #[test]
    fn missing_camera_calibration_id_flags_mismatch_when_expected_is_set() {
        let mut inp = base_input(quad_faces(30., 30., 70., 70., "10", "11"));
        if let Some(cam) = inp.camera.as_mut() {
            cam.calibration_id = None;
        }
        let r = project_reference(inp).unwrap();
        assert_eq!(r.status, "calibration_mismatch");
        assert_eq!(r.calibration_status, "calibration_mismatch");
        assert!(r
            .uncertainty
            .iter()
            .any(|u| u.code == "calibration_id_missing"));
    }

    #[test]
    fn oversized_image_dimensions_are_rejected() {
        let mut inp = base_input(Vec::new());
        inp.image_width = 10_000;
        inp.image_height = 10_000;
        let err = project_reference(inp).unwrap_err();
        assert!(err.contains("exceed maximum allowed"));
    }

    #[test]
    fn perspective_correct_depth_resolves_slanted_occlusion() {
        // Camera at origin looking down +z.
        // Slanted triangle runs from z=1 (left, x=-1) to z=10 (right, x=1).
        // Under perspective, x/z at screen center (x_ndc = 0 => u = 50) gives z = 20/11 ≈ 1.818.
        // Under linear screen-space interpolation of z, center would wrongly be (1 + 10)/2 = 5.5.
        // Place a flat occluder quad at z = 3.0 covering the center pixel.
        // The slanted triangle must WIN at the center pixel (1.818 < 3.0).
        let cam = Camera {
            focal_px: [50.0, 50.0],
            principal_px: [50.0, 50.0],
            position: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, -1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            calibration_id: Some("cam-persp".into()),
        };
        let slanted = ProjectedFaceInput {
            object_id: "obj".into(),
            face_id: "slanted".into(),
            component_id: None,
            vertices: [[-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [10.0, 0.0, 10.0]],
            is_backface: Some(false),
        };
        let mut flat = quad_faces(-12.0, -12.0, 12.0, 12.0, "flat-a", "flat-b");
        for f in &mut flat {
            for v in &mut f.vertices {
                v[2] = 3.0;
            }
            f.is_backface = Some(false);
        }
        let mut faces = vec![slanted];
        faces.extend(flat);

        // Mask out every pixel except the center pixel (50, 50) so the assertion
        // verifies occlusion resolution strictly at the center pixel.
        let inp = ReferenceProjectionInput {
            schema_version: 1,
            revision: "rev-persp".into(),
            unit: Unit::Meters,
            image_width: 100,
            image_height: 100,
            camera: Some(cam),
            scale_known: true,
            camera_calibrated: true,
            expected_calibration_id: Some("cam-persp".into()),
            reference_mask: MaskSpec::Bboxes { boxes: Vec::new() },
            occluded_mask: Some(MaskSpec::Bboxes {
                boxes: vec![
                    [0, 0, 100, 50],
                    [0, 51, 100, 100],
                    [0, 50, 50, 51],
                    [51, 50, 100, 51],
                ],
            }),
            candidate_appearance_id: None,
            reference_appearance_id: None,
            landmarks: Vec::new(),
            candidate_faces: faces,
            assumptions: Vec::new(),
            provenance: None,
            mismatch_iou_threshold: 0.05,
        };
        let r = project_reference(inp).unwrap();
        // Slanted face must win over flat face at the center pixel (50, 50).
        assert_eq!(r.extra.pixel_count, 1);
        assert_eq!(r.extra.face_ids, vec!["slanted".to_string()]);
    }
}
