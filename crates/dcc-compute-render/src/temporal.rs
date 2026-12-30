//! Current-to-previous integer reprojection. Visibility and camera-space
//! correspondence are supplied by the frame producer, never inferred.
use super::{contains, dimensions, id, measure, Frame, Residual, Window};
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub revision: String,
    pub color: Frame,
    pub depth_m: Vec<Option<f64>>,
    pub object_ids: Vec<Option<u32>>,
}
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    Visible,
    Occluded,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    /// Absolute previous pixel in display coordinates (X right, Y down).
    pub previous_xy: [i32; 2],
    pub expected_previous_depth_m: Option<f64>,
    pub visibility: Visibility,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub previous: Layer,
    pub current: Layer,
    pub mapping: Vec<Mapping>,
    pub convention: String,
    pub depth_tolerance_m: f64,
    pub threshold: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tile: Option<Window>,
}
#[derive(Debug, Copy, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Matched,
    Disoccluded,
    Unknown,
    Invalid,
    OutOfBounds,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub previous_id: String,
    pub current_id: String,
    pub previous_s: f64,
    pub current_s: f64,
    pub camera_id: String,
    pub projection: String,
    pub convention: String,
    pub depth_tolerance_m: f64,
    pub threshold: f64,
    pub tile: Window,
    pub status: Vec<Status>,
    pub object_ids: Vec<Option<u32>>,
    pub previous_xy: Vec<[i32; 2]>,
    pub matched: usize,
    pub disoccluded: usize,
    pub unknown: usize,
    pub invalid: usize,
    pub out_of_bounds: usize,
    pub residual: Residual,
}
impl Layer {
    fn valid_shape(&self) -> Result<usize, String> {
        let n = self.color.validate()?;
        if self.depth_m.len() != n || self.object_ids.len() != n {
            return Err("incomplete structured frame".into());
        }
        Ok(n)
    }
    fn valid(&self, i: usize) -> bool {
        self.color.valid[i] && self.object_ids[i].is_some_and(|id| id > 0) && depth(self.depth_m[i])
    }
}
fn depth(d: Option<f64>) -> bool {
    d.is_some_and(|x| x.is_finite() && x > 0.)
}
fn pixel(w: Window, [x, y]: [i32; 2]) -> Option<usize> {
    if x < w[0] || x >= w[2] || y < w[1] || y >= w[3] {
        return None;
    }
    Some((y - w[1]) as usize * (w[2] - w[0]) as usize + (x - w[0]) as usize)
}
fn match_pixel(r: &Request, i: usize) -> (Status, Option<(usize, usize)>) {
    use Status::*;
    let m = &r.mapping[i];
    if !r.current.valid(i) {
        return (Invalid, None);
    }
    let Some(j) = pixel(r.previous.color.metadata.data_window, m.previous_xy) else {
        return (OutOfBounds, None);
    };
    match m.visibility {
        Visibility::Unknown => return (Unknown, None),
        Visibility::Occluded => return (Disoccluded, None),
        Visibility::Visible => {}
    }
    if !r.previous.valid(j) || !depth(m.expected_previous_depth_m) {
        return (Invalid, None);
    }
    if r.current.object_ids[i] != r.previous.object_ids[j]
        || (m.expected_previous_depth_m.unwrap() - r.previous.depth_m[j].unwrap()).abs()
            > r.depth_tolerance_m
    {
        return (Disoccluded, None);
    }
    (Matched, Some((j, i)))
}
pub fn reproject(r: Request) -> Result<Report, String> {
    let n = r.current.valid_shape()?;
    r.previous.valid_shape()?;
    let a = &r.previous.color;
    let b = &r.current.color;
    let mut meta = a.metadata.clone();
    meta.time_s = b.metadata.time_s;
    if r.schema_version != 1
        || !id(&r.revision)
        || r.previous.revision != r.revision
        || r.current.revision != r.revision
        || a.frame_id == b.frame_id
        || b.metadata.time_s <= a.metadata.time_s
        || meta != b.metadata
        || a.channels.keys().ne(b.channels.keys())
        || r.convention != "current_to_previous_xy_down"
        || !r.threshold.is_finite()
        || r.threshold < 0.
        || !r.depth_tolerance_m.is_finite()
        || r.depth_tolerance_m < 0.
        || r.mapping.len() != n
    {
        return Err("incompatible temporal frames, time, revision, mapping or tolerance".into());
    }
    let tile = r.tile.unwrap_or(meta.data_window);
    let (w, h) = dimensions(tile)?;
    if !contains(meta.data_window, tile) {
        return Err("tile outside current data window".into());
    }
    let mut pairs = Vec::with_capacity(w * h);
    let mut status = Vec::with_capacity(w * h);
    let mut object_ids = Vec::with_capacity(w * h);
    let mut previous_xy = Vec::with_capacity(w * h);
    for y in tile[1]..tile[3] {
        for x in tile[0]..tile[2] {
            let i = pixel(meta.data_window, [x, y]).expect("validated subwindow");
            let (s, p) = match_pixel(&r, i);
            status.push(s);
            pairs.push(p);
            object_ids.push(r.current.object_ids[i]);
            previous_xy.push(r.mapping[i].previous_xy)
        }
    }
    let count = |s| status.iter().filter(|&&v| v == s).count();
    let residual = measure(a, b, tile, &pairs, r.threshold);
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        previous_id: a.frame_id.clone(),
        current_id: b.frame_id.clone(),
        previous_s: a.metadata.time_s,
        current_s: b.metadata.time_s,
        camera_id: meta.camera_id,
        projection: meta.projection,
        convention: r.convention,
        depth_tolerance_m: r.depth_tolerance_m,
        threshold: r.threshold,
        tile,
        matched: count(Status::Matched),
        disoccluded: count(Status::Disoccluded),
        unknown: count(Status::Unknown),
        invalid: count(Status::Invalid),
        out_of_bounds: count(Status::OutOfBounds),
        status,
        object_ids,
        previous_xy,
        residual,
    })
}
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DepthUnit {
    CalibratedMetricM,
    RelativeUnitless,
}

#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProtectionKind {
    Unprotected,
    ProtectedOpaque,
    TrueHole,
    UncertainEdge,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProtectionCell {
    /// Stable region identity (> 0 required for `protected_opaque`, 0 for unprotected).
    pub region_id: u32,
    pub kind: ProtectionKind,
    /// Producer confidence in [0, 1] for this constraint classification.
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefineFrame {
    pub revision: String,
    pub color: Frame,
    /// Optional straight (unassociated) per-pixel alpha in [0, 1].
    pub alpha: Vec<Option<f64>>,
    /// Per-pixel depth in units declared by `depth_unit`.
    pub depth: Vec<Option<f64>>,
    /// Optional per-pixel unit-length normals in `normal_convention`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<Vec<Option<[f64; 3]>>>,
    pub object_ids: Vec<Option<u32>>,
    /// Per-pixel producer confidence in [0, 1].
    pub confidence: Vec<f64>,
    /// Optional explicit geometry-constraint protection mask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protection: Option<Vec<ProtectionCell>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MotionField {
    pub convention: String,
    /// Subpixel displacement (dx, dy) from current pixel (x, y) to previous (x + dx, y + dy).
    pub current_to_previous: Vec<Option<[f64; 2]>>,
    /// Optional reverse displacement (dx, dy) from previous pixel to current for FB consistency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_to_current: Option<Vec<Option<[f64; 2]>>>,
    pub visibility: Vec<Visibility>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefineParams {
    pub fb_consistency_px: f64,
    pub photometric_sigma: f64,
    pub depth_tolerance: f64,
    pub temporal_alpha_weight: f64,
    pub temporal_depth_weight: f64,
    pub temporal_normal_weight: f64,
    pub edge_gradient_threshold: f64,
    pub protected_max_update: f64,
    pub reset: bool,
    pub scene_cut_threshold: f64,
    pub align_relative_depth: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefineRequest {
    pub schema_version: u32,
    pub revision: String,
    pub previous: RefineFrame,
    pub current: RefineFrame,
    pub motion: MotionField,
    pub depth_unit: DepthUnit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_convention: Option<String>,
    pub params: RefineParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile: Option<Window>,
}

#[derive(Debug, Copy, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RefineStatus {
    Matched,
    Disoccluded,
    FbRejected,
    Unknown,
    Invalid,
    OutOfBounds,
    Reset,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DepthAlignment {
    pub scale: f64,
    pub shift: f64,
    pub support_count: usize,
    pub residual_mae_before: f64,
    pub residual_mae_after: f64,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct RegionSummary {
    pub total_pixels: usize,
    pub preserved_pixels: usize,
    pub updated_pixels: usize,
    pub recovered_dropout_pixels: usize,
    pub true_hole_pixels: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RefineDiagnostics {
    pub raw_alpha_warp_mae: Option<f64>,
    pub refined_alpha_warp_mae: Option<f64>,
    pub raw_depth_warp_mae: Option<f64>,
    pub refined_depth_warp_mae: Option<f64>,
    pub raw_normal_angle_mae_rad: Option<f64>,
    pub refined_normal_angle_mae_rad: Option<f64>,
    pub edge_alpha_warp_mae_raw: Option<f64>,
    pub edge_alpha_warp_mae_refined: Option<f64>,
    pub matched_support_count: usize,
    pub edge_support_count: usize,
    pub depth_rejected_count: usize,
    pub protected_summary: std::collections::BTreeMap<u32, RegionSummary>,
}

#[derive(Debug, Serialize)]
pub struct RefineReport {
    pub schema_version: u32,
    pub revision: String,
    pub previous_id: String,
    pub current_id: String,
    pub previous_s: f64,
    pub current_s: f64,
    pub camera_id: String,
    pub projection: String,
    pub convention: String,
    pub depth_unit: DepthUnit,
    pub normal_convention: Option<String>,
    pub tile: Window,
    pub reset_triggered: bool,
    pub reset_reason: Option<String>,
    pub status: Vec<RefineStatus>,
    pub matched: usize,
    pub disoccluded: usize,
    pub fb_rejected: usize,
    pub unknown: usize,
    pub invalid: usize,
    pub out_of_bounds: usize,
    pub reset_count: usize,
    pub temporal_confidence: Vec<f64>,
    pub edge_mask: Vec<bool>,
    pub alpha: Vec<Option<f64>>,
    pub depth: Vec<Option<f64>>,
    pub normal: Option<Vec<Option<[f64; 3]>>>,
    pub depth_alignment: Option<DepthAlignment>,
    pub diagnostics: RefineDiagnostics,
}

fn unit_interval(v: f64) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}

fn normal_valid(n: Option<[f64; 3]>) -> bool {
    n.is_some_and(|v| {
        v[0].is_finite()
            && v[1].is_finite()
            && v[2].is_finite()
            && (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() > 1e-12
    })
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn mean_opt(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}

struct BilinearTap {
    indices: [usize; 4],
    weights: [f64; 4],
}

fn bilinear_tap(w: Window, sx: f64, sy: f64) -> Option<BilinearTap> {
    if !sx.is_finite() || !sy.is_finite() {
        return None;
    }
    let x0 = w[0] as f64;
    let y0 = w[1] as f64;
    let x1 = (w[2] - 1) as f64;
    let y1 = (w[3] - 1) as f64;
    if sx < x0 || sy < y0 || sx > x1 || sy > y1 {
        return None;
    }
    let x_lo = sx.floor() as i32;
    let y_lo = sy.floor() as i32;
    let x_hi = (x_lo + 1).min(w[2] - 1);
    let y_hi = (y_lo + 1).min(w[3] - 1);
    let fx = sx - x_lo as f64;
    let fy = sy - y_lo as f64;
    let i00 = pixel(w, [x_lo, y_lo])?;
    let i10 = pixel(w, [x_hi, y_lo])?;
    let i01 = pixel(w, [x_lo, y_hi])?;
    let i11 = pixel(w, [x_hi, y_hi])?;
    Some(BilinearTap {
        indices: [i00, i10, i01, i11],
        weights: [
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        ],
    })
}

fn sample_f64_opt(tap: &BilinearTap, data: &[Option<f64>]) -> Option<f64> {
    let mut acc = 0.0;
    let mut wsum = 0.0;
    for k in 0..4 {
        let wt = tap.weights[k];
        if wt <= 0.0 {
            continue;
        }
        let v = data[tap.indices[k]]?;
        if !v.is_finite() {
            return None;
        }
        acc += wt * v;
        wsum += wt;
    }
    (wsum > 0.0).then_some(acc / wsum)
}

fn sample_f64(tap: &BilinearTap, data: &[f64]) -> Option<f64> {
    let mut acc = 0.0;
    let mut wsum = 0.0;
    for k in 0..4 {
        let wt = tap.weights[k];
        if wt <= 0.0 {
            continue;
        }
        let v = data[tap.indices[k]];
        if !v.is_finite() {
            return None;
        }
        acc += wt * v;
        wsum += wt;
    }
    (wsum > 0.0).then_some(acc / wsum)
}

fn sample_vec2_opt(tap: &BilinearTap, data: &[Option<[f64; 2]>]) -> Option<[f64; 2]> {
    let mut ax = 0.0;
    let mut ay = 0.0;
    let mut wsum = 0.0;
    for k in 0..4 {
        let wt = tap.weights[k];
        if wt <= 0.0 {
            continue;
        }
        let v = data[tap.indices[k]]?;
        if !v[0].is_finite() || !v[1].is_finite() {
            return None;
        }
        ax += wt * v[0];
        ay += wt * v[1];
        wsum += wt;
    }
    (wsum > 0.0).then_some([ax / wsum, ay / wsum])
}

fn sample_normal_opt(tap: &BilinearTap, data: &[Option<[f64; 3]>]) -> Option<[f64; 3]> {
    let mut acc = [0.0; 3];
    for k in 0..4 {
        let wt = tap.weights[k];
        if wt <= 0.0 {
            continue;
        }
        let n = data[tap.indices[k]]?;
        let n = normalize3(n)?;
        acc[0] += wt * n[0];
        acc[1] += wt * n[1];
        acc[2] += wt * n[2];
    }
    normalize3(acc)
}

impl RefineFrame {
    fn validate(&self, depth_unit: DepthUnit, require_normal: bool) -> Result<usize, String> {
        let n = self.color.validate()?;
        if self.alpha.len() != n
            || self.depth.len() != n
            || self.object_ids.len() != n
            || self.confidence.len() != n
        {
            return Err("incomplete refine frame buffers".into());
        }
        if self
            .alpha
            .iter()
            .any(|a| a.is_some_and(|v| !unit_interval(v)))
        {
            return Err("alpha must be finite in [0, 1]".into());
        }
        if self.confidence.iter().any(|&c| !unit_interval(c)) {
            return Err("confidence must be finite in [0, 1]".into());
        }
        match depth_unit {
            DepthUnit::CalibratedMetricM => {
                if self
                    .depth
                    .iter()
                    .any(|d| d.is_some_and(|v| !v.is_finite() || v <= 0.0))
                {
                    return Err("calibrated metric depth must be finite and > 0".into());
                }
            }
            DepthUnit::RelativeUnitless => {
                if self.depth.iter().any(|d| d.is_some_and(|v| !v.is_finite())) {
                    return Err("relative depth must be finite".into());
                }
            }
        }
        match (&self.normal, require_normal) {
            (Some(norms), _) => {
                if norms.len() != n {
                    return Err("normal buffer length mismatch".into());
                }
                if norms.iter().any(|x| x.is_some() && !normal_valid(*x)) {
                    return Err("normal must be finite and non-degenerate".into());
                }
            }
            (None, true) => return Err("missing normal buffer".into()),
            (None, false) => {}
        }
        if let Some(prot) = &self.protection {
            if prot.len() != n {
                return Err("protection buffer length mismatch".into());
            }
            for cell in prot {
                if !unit_interval(cell.confidence) {
                    return Err("protection confidence must be finite in [0, 1]".into());
                }
                if cell.kind == ProtectionKind::ProtectedOpaque && cell.region_id == 0 {
                    return Err("protected_opaque requires non-zero region_id".into());
                }
            }
        }
        Ok(n)
    }

    fn base_valid(&self, i: usize) -> bool {
        self.color.valid[i] && self.object_ids[i].is_some_and(|id| id > 0)
    }
}

fn validate_params(p: &RefineParams) -> Result<(), String> {
    if !p.fb_consistency_px.is_finite()
        || p.fb_consistency_px < 0.0
        || !p.photometric_sigma.is_finite()
        || p.photometric_sigma <= 0.0
        || !p.depth_tolerance.is_finite()
        || p.depth_tolerance < 0.0
        || !unit_interval(p.temporal_alpha_weight)
        || !unit_interval(p.temporal_depth_weight)
        || !unit_interval(p.temporal_normal_weight)
        || !p.edge_gradient_threshold.is_finite()
        || p.edge_gradient_threshold < 0.0
        || !unit_interval(p.protected_max_update)
        || !unit_interval(p.scene_cut_threshold)
    {
        return Err("invalid temporal refine parameters".into());
    }
    Ok(())
}

fn alpha_edge_mask(window: Window, alpha: &[Option<f64>], threshold: f64) -> Vec<bool> {
    let w = (window[2] - window[0]) as usize;
    let h = (window[3] - window[1]) as usize;
    let mut mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let Some(c) = alpha[i] else {
                continue;
            };
            let gx = if x + 1 < w {
                alpha[i + 1].map(|v| (v - c).abs()).unwrap_or(0.0)
            } else if x > 0 {
                alpha[i - 1].map(|v| (c - v).abs()).unwrap_or(0.0)
            } else {
                0.0
            };
            let gy = if y + 1 < h {
                alpha[i + w].map(|v| (v - c).abs()).unwrap_or(0.0)
            } else if y > 0 {
                alpha[i - w].map(|v| (c - v).abs()).unwrap_or(0.0)
            } else {
                0.0
            };
            mask[i] = (gx * gx + gy * gy).sqrt() >= threshold;
        }
    }
    mask
}

/// Motion-compensated temporal refinement for alpha, depth and normal fields.
/// Reuses `#46` structured frame metadata and visibility conventions while
/// keeping model inference and frame transport outside this kernel.
pub fn refine(r: RefineRequest) -> Result<RefineReport, String> {
    let has_normals = r.previous.normal.is_some() || r.current.normal.is_some();
    if has_normals && r.normal_convention.as_deref().is_none_or(|s| !id(s)) {
        return Err("normal_convention required when normal buffers are supplied".into());
    }
    let n = r.current.validate(r.depth_unit, has_normals)?;
    r.previous.validate(r.depth_unit, has_normals)?;
    validate_params(&r.params)?;
    let a = &r.previous.color;
    let b = &r.current.color;
    let mut meta = a.metadata.clone();
    meta.time_s = b.metadata.time_s;
    if r.schema_version != 1
        || !id(&r.revision)
        || r.previous.revision != r.revision
        || r.current.revision != r.revision
        || a.frame_id == b.frame_id
        || b.metadata.time_s <= a.metadata.time_s
        || meta != b.metadata
        || a.channels.keys().ne(b.channels.keys())
        || r.motion.convention != "current_to_previous_xy_down"
        || r.motion.current_to_previous.len() != n
        || r.motion.visibility.len() != n
        || r.motion
            .previous_to_current
            .as_ref()
            .is_some_and(|v| v.len() != n)
    {
        return Err("incompatible temporal refine frames, time, revision or motion field".into());
    }
    let tile = r.tile.unwrap_or(meta.data_window);
    let (tw, th) = dimensions(tile)?;
    if !contains(meta.data_window, tile) {
        return Err("tile outside current data window".into());
    }
    let tile_len = tw * th;
    let full_edges = alpha_edge_mask(
        meta.data_window,
        &r.current.alpha,
        r.params.edge_gradient_threshold,
    );

    let mut status = Vec::with_capacity(tile_len);
    let mut temporal_confidence = Vec::with_capacity(tile_len);
    let mut edge_mask = Vec::with_capacity(tile_len);
    let mut taps: Vec<Option<BilinearTap>> = Vec::with_capacity(tile_len);
    let mut full_indices: Vec<usize> = Vec::with_capacity(tile_len);

    let mut valid_current = 0usize;
    let mut cut_votes = 0usize;

    for y in tile[1]..tile[3] {
        for x in tile[0]..tile[2] {
            let i = pixel(meta.data_window, [x, y]).expect("validated subwindow");
            full_indices.push(i);
            edge_mask.push(full_edges[i]);

            if r.params.reset {
                status.push(RefineStatus::Reset);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            }
            if !r.current.base_valid(i) {
                status.push(RefineStatus::Invalid);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            }
            valid_current += 1;
            let Some([dx, dy]) = r.motion.current_to_previous[i] else {
                status.push(RefineStatus::Unknown);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            };
            if !dx.is_finite() || !dy.is_finite() {
                status.push(RefineStatus::Invalid);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            }
            let sx = x as f64 + dx;
            let sy = y as f64 + dy;
            let Some(tap) = bilinear_tap(meta.data_window, sx, sy) else {
                cut_votes += 1;
                status.push(RefineStatus::OutOfBounds);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            };
            match r.motion.visibility[i] {
                Visibility::Unknown => {
                    status.push(RefineStatus::Unknown);
                    temporal_confidence.push(0.0);
                    taps.push(None);
                    continue;
                }
                Visibility::Occluded => {
                    cut_votes += 1;
                    status.push(RefineStatus::Disoccluded);
                    temporal_confidence.push(0.0);
                    taps.push(None);
                    continue;
                }
                Visibility::Visible => {}
            }
            let cur_obj = r.current.object_ids[i];
            let mut prev_ok = true;
            let mut same_obj = true;
            for k in 0..4 {
                if tap.weights[k] <= 0.0 {
                    continue;
                }
                let j = tap.indices[k];
                if !r.previous.base_valid(j) {
                    prev_ok = false;
                    break;
                }
                if r.previous.object_ids[j] != cur_obj {
                    same_obj = false;
                }
            }
            if !prev_ok {
                status.push(RefineStatus::Invalid);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            }
            if !same_obj {
                cut_votes += 1;
                status.push(RefineStatus::Disoccluded);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            }
            if let Some(rev) = &r.motion.previous_to_current {
                let Some([bdx, bdy]) = sample_vec2_opt(&tap, rev) else {
                    cut_votes += 1;
                    status.push(RefineStatus::FbRejected);
                    temporal_confidence.push(0.0);
                    taps.push(None);
                    continue;
                };
                let fb_err = ((dx + bdx) * (dx + bdx) + (dy + bdy) * (dy + bdy)).sqrt();
                if !fb_err.is_finite() || fb_err > r.params.fb_consistency_px {
                    cut_votes += 1;
                    status.push(RefineStatus::FbRejected);
                    temporal_confidence.push(0.0);
                    taps.push(None);
                    continue;
                }
            }
            let Some(prev_conf) = sample_f64(&tap, &r.previous.confidence) else {
                status.push(RefineStatus::Invalid);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            };
            let mut color_err_sum = 0.0;
            let mut ch_count = 0usize;
            let mut color_ok = true;
            for (name, cur_ch) in &b.channels {
                let prev_ch = &a.channels[name];
                let Some(pv) = sample_f64(&tap, prev_ch) else {
                    color_ok = false;
                    break;
                };
                color_err_sum += (cur_ch[i] - pv).abs();
                ch_count += 1;
            }
            if !color_ok || ch_count == 0 {
                status.push(RefineStatus::Invalid);
                temporal_confidence.push(0.0);
                taps.push(None);
                continue;
            }
            let mean_color_err = color_err_sum / ch_count as f64;
            let c_photo = (-mean_color_err / r.params.photometric_sigma).exp();
            let w_conf = (r.current.confidence[i] * prev_conf * c_photo).clamp(0.0, 1.0);
            status.push(RefineStatus::Matched);
            temporal_confidence.push(w_conf);
            taps.push(Some(tap));
        }
    }

    let auto_cut = !r.params.reset
        && valid_current > 0
        && (cut_votes as f64 / valid_current as f64) > r.params.scene_cut_threshold;
    let reset_triggered = r.params.reset || auto_cut;
    let reset_reason = if r.params.reset {
        Some("explicit_reset".to_string())
    } else if auto_cut {
        Some("scene_cut_threshold".to_string())
    } else {
        None
    };

    if auto_cut {
        for k in 0..tile_len {
            status[k] = RefineStatus::Reset;
            temporal_confidence[k] = 0.0;
            taps[k] = None;
        }
    }

    // Robust median scale/shift alignment for relative depth only.
    let depth_alignment = if !reset_triggered
        && r.depth_unit == DepthUnit::RelativeUnitless
        && r.params.align_relative_depth
    {
        let mut prev_ds = Vec::new();
        let mut cur_ds = Vec::new();
        for k in 0..tile_len {
            if status[k] != RefineStatus::Matched {
                continue;
            }
            let i = full_indices[k];
            let (Some(cd), Some(tap)) = (r.current.depth[i], taps[k].as_ref()) else {
                continue;
            };
            if let Some(pd) = sample_f64_opt(tap, &r.previous.depth) {
                prev_ds.push(pd);
                cur_ds.push(cd);
            }
        }
        if prev_ds.len() >= 2 {
            let mut p_copy = prev_ds.clone();
            let mut c_copy = cur_ds.clone();
            let med_p = median(&mut p_copy);
            let med_c = median(&mut c_copy);
            let mut mad_p_buf: Vec<f64> = prev_ds.iter().map(|v| (v - med_p).abs()).collect();
            let mut mad_c_buf: Vec<f64> = cur_ds.iter().map(|v| (v - med_c).abs()).collect();
            let mad_p = median(&mut mad_p_buf);
            let mad_c = median(&mut mad_c_buf);
            let scale = if mad_p > 1e-12 && mad_c > 1e-12 {
                mad_c / mad_p
            } else {
                1.0
            };
            let shift = med_c - scale * med_p;
            let before: Vec<f64> = prev_ds
                .iter()
                .zip(&cur_ds)
                .map(|(p, c)| (c - p).abs())
                .collect();
            let after: Vec<f64> = prev_ds
                .iter()
                .zip(&cur_ds)
                .map(|(p, c)| (c - (scale * p + shift)).abs())
                .collect();
            Some(DepthAlignment {
                scale,
                shift,
                support_count: prev_ds.len(),
                residual_mae_before: mean_opt(&before).unwrap_or(0.0),
                residual_mae_after: mean_opt(&after).unwrap_or(0.0),
            })
        } else {
            None
        }
    } else {
        None
    };

    let (d_scale, d_shift) = depth_alignment
        .as_ref()
        .map_or((1.0, 0.0), |al| (al.scale, al.shift));

    let mut out_alpha = Vec::with_capacity(tile_len);
    let mut out_depth = Vec::with_capacity(tile_len);
    let mut out_normal = has_normals.then(|| Vec::with_capacity(tile_len));

    let mut raw_alpha_errs = Vec::new();
    let mut ref_alpha_errs = Vec::new();
    let mut raw_alpha_edge_errs = Vec::new();
    let mut ref_alpha_edge_errs = Vec::new();
    let mut raw_depth_errs = Vec::new();
    let mut ref_depth_errs = Vec::new();
    let mut raw_norm_errs = Vec::new();
    let mut ref_norm_errs = Vec::new();
    let mut depth_rejected_count = 0usize;
    let mut protected_summary = std::collections::BTreeMap::<u32, RegionSummary>::new();

    for k in 0..tile_len {
        let i = full_indices[k];
        let matched = status[k] == RefineStatus::Matched;
        let w_conf = temporal_confidence[k];
        let cur_prot = r.current.protection.as_ref().map(|v| &v[i]);
        let cur_a = r.current.alpha[i];
        let cur_d = r.current.depth[i];
        let cur_n = r
            .current
            .normal
            .as_ref()
            .and_then(|v| v[i])
            .and_then(normalize3);

        let (prev_a, prev_d, prev_n, prev_prot_opaque) = if matched {
            let tap = taps[k].as_ref().expect("matched pixel has tap");
            let pa = sample_f64_opt(tap, &r.previous.alpha);
            let pd = sample_f64_opt(tap, &r.previous.depth).map(|v| d_scale * v + d_shift);
            let pn = r
                .previous
                .normal
                .as_ref()
                .and_then(|v| sample_normal_opt(tap, v));
            let p_opaque = r.previous.protection.as_ref().is_some_and(|prot| {
                tap.indices.iter().zip(tap.weights).all(|(&j, wt)| {
                    wt <= 0.0
                        || (prot[j].kind == ProtectionKind::ProtectedOpaque
                            && cur_prot.is_some_and(|cp| prot[j].region_id == cp.region_id))
                })
            });
            (pa, pd, pn, p_opaque)
        } else {
            (None, None, None, false)
        };

        // Alpha refinement with explicit protection-region geometry constraints.
        let refined_a = if let Some(cp) = cur_prot {
            match cp.kind {
                ProtectionKind::ProtectedOpaque => {
                    let entry = protected_summary.entry(cp.region_id).or_default();
                    entry.total_pixels += 1;
                    match (cur_a, prev_a) {
                        (Some(ca), Some(pa)) if matched && (prev_prot_opaque || pa >= 0.9) => {
                            let target_opaque = pa.max(0.95);
                            if ca < pa - r.params.protected_max_update && pa >= 0.85 {
                                // Abrupt dropout inside protected opaque region: recover.
                                entry.recovered_dropout_pixels += 1;
                                Some(target_opaque.min(1.0))
                            } else {
                                // Bounded update where current evidence agrees.
                                let delta = (ca - pa).clamp(
                                    -r.params.protected_max_update,
                                    r.params.protected_max_update,
                                );
                                if delta.abs() <= 1e-12 {
                                    entry.preserved_pixels += 1;
                                } else {
                                    entry.updated_pixels += 1;
                                }
                                Some((pa + delta).clamp(0.0, 1.0))
                            }
                        }
                        _ => {
                            entry.preserved_pixels += 1;
                            cur_a
                        }
                    }
                }
                ProtectionKind::TrueHole => {
                    if cp.region_id > 0 {
                        protected_summary
                            .entry(cp.region_id)
                            .or_default()
                            .true_hole_pixels += 1;
                    }
                    // Keep true holes free to change; never fill from previous frame.
                    cur_a
                }
                ProtectionKind::UncertainEdge => match (cur_a, prev_a) {
                    (Some(ca), Some(pa)) if matched && w_conf >= 0.5 => {
                        let w = (r.params.temporal_alpha_weight * w_conf * 0.5).clamp(0.0, 1.0);
                        Some(((1.0 - w) * ca + w * pa).clamp(0.0, 1.0))
                    }
                    _ => cur_a,
                },
                ProtectionKind::Unprotected => match (cur_a, prev_a) {
                    (Some(ca), Some(pa)) if matched => {
                        let w = (r.params.temporal_alpha_weight * w_conf).clamp(0.0, 1.0);
                        Some(((1.0 - w) * ca + w * pa).clamp(0.0, 1.0))
                    }
                    _ => cur_a,
                },
            }
        } else {
            match (cur_a, prev_a) {
                (Some(ca), Some(pa)) if matched => {
                    let w = (r.params.temporal_alpha_weight * w_conf).clamp(0.0, 1.0);
                    Some(((1.0 - w) * ca + w * pa).clamp(0.0, 1.0))
                }
                _ => cur_a,
            }
        };

        // Depth refinement (only blend when aligned residual within tolerance).
        let refined_d = match (cur_d, prev_d) {
            (Some(cd), Some(pd)) if matched => {
                if (cd - pd).abs() <= r.params.depth_tolerance {
                    let w = (r.params.temporal_depth_weight * w_conf).clamp(0.0, 1.0);
                    Some((1.0 - w) * cd + w * pd)
                } else {
                    depth_rejected_count += 1;
                    Some(cd)
                }
            }
            _ => cur_d,
        };

        // Normal refinement (only blend front-facing agreeing normals).
        let refined_n = match (cur_n, prev_n) {
            (Some(cn), Some(pn)) if matched && dot3(cn, pn) > 0.0 => {
                let w = (r.params.temporal_normal_weight * w_conf).clamp(0.0, 1.0);
                normalize3([
                    (1.0 - w) * cn[0] + w * pn[0],
                    (1.0 - w) * cn[1] + w * pn[1],
                    (1.0 - w) * cn[2] + w * pn[2],
                ])
                .or(Some(cn))
            }
            _ => cur_n,
        };

        if matched {
            if let (Some(ca), Some(pa), Some(ra)) = (cur_a, prev_a, refined_a) {
                let e_raw = (ca - pa).abs();
                let e_ref = (ra - pa).abs();
                raw_alpha_errs.push(e_raw);
                ref_alpha_errs.push(e_ref);
                if edge_mask[k] {
                    raw_alpha_edge_errs.push(e_raw);
                    ref_alpha_edge_errs.push(e_ref);
                }
            }
            if let (Some(cd), Some(pd), Some(rd)) = (cur_d, prev_d, refined_d) {
                raw_depth_errs.push((cd - pd).abs());
                ref_depth_errs.push((rd - pd).abs());
            }
            if let (Some(cn), Some(pn), Some(rn)) = (cur_n, prev_n, refined_n) {
                raw_norm_errs.push(dot3(cn, pn).clamp(-1.0, 1.0).acos());
                ref_norm_errs.push(dot3(rn, pn).clamp(-1.0, 1.0).acos());
            }
        }

        out_alpha.push(refined_a);
        out_depth.push(refined_d);
        if let Some(norms) = out_normal.as_mut() {
            norms.push(refined_n);
        }
    }

    let count = |s: RefineStatus| status.iter().filter(|&&v| v == s).count();
    Ok(RefineReport {
        schema_version: 1,
        revision: r.revision,
        previous_id: a.frame_id.clone(),
        current_id: b.frame_id.clone(),
        previous_s: a.metadata.time_s,
        current_s: b.metadata.time_s,
        camera_id: meta.camera_id,
        projection: meta.projection,
        convention: r.motion.convention,
        depth_unit: r.depth_unit,
        normal_convention: r.normal_convention,
        tile,
        reset_triggered,
        reset_reason,
        matched: count(RefineStatus::Matched),
        disoccluded: count(RefineStatus::Disoccluded),
        fb_rejected: count(RefineStatus::FbRejected),
        unknown: count(RefineStatus::Unknown),
        invalid: count(RefineStatus::Invalid),
        out_of_bounds: count(RefineStatus::OutOfBounds),
        reset_count: count(RefineStatus::Reset),
        status,
        temporal_confidence,
        edge_mask,
        alpha: out_alpha,
        depth: out_depth,
        normal: out_normal,
        depth_alignment,
        diagnostics: RefineDiagnostics {
            raw_alpha_warp_mae: mean_opt(&raw_alpha_errs),
            refined_alpha_warp_mae: mean_opt(&ref_alpha_errs),
            raw_depth_warp_mae: mean_opt(&raw_depth_errs),
            refined_depth_warp_mae: mean_opt(&ref_depth_errs),
            raw_normal_angle_mae_rad: mean_opt(&raw_norm_errs),
            refined_normal_angle_mae_rad: mean_opt(&ref_norm_errs),
            edge_alpha_warp_mae_raw: mean_opt(&raw_alpha_edge_errs),
            edge_alpha_warp_mae_refined: mean_opt(&ref_alpha_edge_errs),
            matched_support_count: raw_alpha_errs.len(),
            edge_support_count: raw_alpha_edge_errs.len(),
            depth_rejected_count,
            protected_summary,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        serde_json::from_str(include_str!("../../../examples/render/reproject.json")).unwrap()
    }
    #[test]
    fn full_frame_omits_the_tile_but_an_explicit_window_round_trips() {
        let mut q = fixture();
        q.tile = None;
        let full = serde_json::to_value(&q).unwrap();
        assert!(full.get("tile").is_none());
        let mut decoded: Request = serde_json::from_value(full).unwrap();
        assert!(decoded.tile.is_none());
        let window = [-1, 11, 2, 12];
        decoded.tile = Some(window);
        let tile = serde_json::to_value(decoded).unwrap();
        assert_eq!(tile["tile"], serde_json::json!(window));
        let decoded: Request = serde_json::from_value(tile).unwrap();
        assert_eq!(decoded.tile, Some(window));
    }

    #[test]
    fn translating_foreground_and_brightness() {
        let mut q = fixture();
        let report = reproject(q.clone()).unwrap();
        assert_eq!(
            (
                report.matched,
                report.disoccluded,
                report.residual.changed_pixels
            ),
            (15, 1, 0)
        );
        assert_eq!(report.status[4], Status::Disoccluded);
        assert_eq!(report.residual.max_abs[4], None);
        q.current.color.channels.get_mut("Y").unwrap()[5] += 1.;
        q.current.color.channels.get_mut("Y").unwrap()[4] += 200.;
        let report = reproject(q).unwrap();
        assert_eq!(report.residual.changed_pixels, 1);
        assert_eq!(
            report.residual.channels["Y"].as_ref().unwrap().mae,
            1. / 15.
        );
    }
    #[test]
    fn exact_2d_masks_and_nonzero_origin_tile() {
        let mut q = fixture();
        let w = [-2, 10, 2, 14];
        for l in [&mut q.previous, &mut q.current] {
            l.color.metadata.data_window = w;
            l.color.metadata.display_window = w;
            l.object_ids.fill(Some(1));
            l.depth_m.fill(Some(10.));
            l.color.channels.get_mut("Y").unwrap().fill(2.);
        }
        // Camera shift by one column. Only valid comparisons can contribute.
        for (i, m) in q.mapping.iter_mut().enumerate() {
            m.previous_xy = [(i % 4) as i32 - 3, 10 + (i / 4) as i32];
            m.expected_previous_depth_m = Some(10.);
        }
        q.current.depth_m[1] = None;
        q.previous.object_ids[1] = None;
        q.mapping[3].visibility = Visibility::Occluded;
        q.mapping[6].visibility = Visibility::Unknown;
        q.mapping[7].expected_previous_depth_m = Some(5.);
        q.previous.depth_m[8] = Some(-1.);
        q.current.object_ids[11] = Some(0);
        let a = reproject(q.clone()).unwrap();
        use Status::*;
        assert_eq!(
            a.status,
            [
                OutOfBounds,
                Invalid,
                Invalid,
                Disoccluded,
                OutOfBounds,
                Matched,
                Unknown,
                Disoccluded,
                OutOfBounds,
                Invalid,
                Matched,
                Invalid,
                OutOfBounds,
                Matched,
                Matched,
                Matched
            ]
        );
        q.tile = Some([-1, 11, 2, 12]);
        let b = reproject(q).unwrap();
        assert_eq!(b.status, a.status[5..8]);
        assert_eq!(b.residual.max_abs, a.residual.max_abs[5..8]);
    }
    #[test]
    fn refuses_incompatible_calibration_time_and_visibility() {
        for k in 0..7 {
            let mut q = fixture();
            match k {
                0 => q.current.color.metadata.time_s = -1.,
                1 => q.current.color.metadata.time_s = q.previous.color.metadata.time_s,
                2 => q.previous.revision = "stale".into(),
                3 => q.current.color.metadata.camera_id = "other".into(),
                4 => q.convention = "forward".into(),
                5 => {
                    q.mapping.pop();
                }
                _ => q.current.color.frame_id = q.previous.color.frame_id.clone(),
            }
            assert!(reproject(q).is_err())
        }
        let mut v = serde_json::to_value(fixture()).unwrap();
        v["mapping"][0]
            .as_object_mut()
            .unwrap()
            .remove("visibility");
        assert!(serde_json::from_value::<Request>(v).is_err())
    }

    fn refine_fixture() -> RefineRequest {
        serde_json::from_str(include_str!(
            "../../../examples/render/refine-temporal.json"
        ))
        .unwrap()
    }

    #[test]
    fn refine_fixture_recovers_protected_dropout_and_reduces_residuals() {
        let q = refine_fixture();
        let report = refine(q).unwrap();
        assert!(!report.reset_triggered);
        assert_eq!(report.depth_unit, DepthUnit::CalibratedMetricM);
        assert!(report.depth_alignment.is_none());
        // Pixel 3 is a protected_opaque dropout (0.1 vs aligned previous 1.0).
        let a3 = report.alpha[3].unwrap();
        assert!(a3 >= 0.95, "expected protected dropout recovery, got {a3}");
        let reg = &report.diagnostics.protected_summary[&42];
        assert_eq!(reg.total_pixels, 2);
        assert_eq!(reg.recovered_dropout_pixels, 1);
        // Overall refined warp MAE must improve over raw.
        let raw = report.diagnostics.raw_alpha_warp_mae.unwrap();
        let refined = report.diagnostics.refined_alpha_warp_mae.unwrap();
        assert!(refined < raw, "expected {refined} < {raw}");
        // Outside ROI pixel 0 remains exact.
        assert_eq!(report.alpha[0], Some(0.0));
        // Object boundary pixel 2 is disoccluded and not blended.
        assert_eq!(report.status[2], RefineStatus::Disoccluded);
        assert_eq!(report.alpha[2], Some(0.35));
    }

    #[test]
    fn refine_subpixel_translation_and_edge_preservation() {
        let mut q = refine_fixture();
        let w = [0, 0, 8, 1];
        for f in [&mut q.previous, &mut q.current] {
            f.color.metadata.data_window = w;
            f.color.metadata.display_window = w;
            f.object_ids.fill(Some(2));
            f.depth.fill(Some(5.0));
            f.color.channels.get_mut("Y").unwrap().fill(0.5);
            f.confidence.fill(1.0);
            f.protection = None;
            f.normal = None;
        }
        q.normal_convention = None;
        q.previous.alpha = vec![
            Some(0.0),
            Some(0.0),
            Some(0.2),
            Some(0.8),
            Some(1.0),
            Some(0.8),
            Some(0.2),
            Some(0.0),
        ];
        // True half-pixel shift + small flicker noise on current alpha.
        q.current.alpha = vec![
            Some(0.0),
            Some(0.05),
            Some(0.15),
            Some(0.55),
            Some(0.85),
            Some(0.85),
            Some(0.55),
            Some(0.1),
        ];
        q.motion.current_to_previous = vec![Some([-0.5, 0.0]); 8];
        q.motion.current_to_previous[0] = Some([0.0, 0.0]);
        q.motion.previous_to_current = None;
        q.motion.visibility.fill(Visibility::Visible);
        let report = refine(q).unwrap();
        assert!(report.matched >= 7);
        assert!(
            report.diagnostics.refined_alpha_warp_mae.unwrap()
                < report.diagnostics.raw_alpha_warp_mae.unwrap()
        );
        assert!(
            report.diagnostics.edge_support_count > 0,
            "expected detected edge pixels"
        );
        assert!(
            report.diagnostics.edge_alpha_warp_mae_refined.unwrap()
                < report.diagnostics.edge_alpha_warp_mae_raw.unwrap()
        );
    }

    #[test]
    fn refine_fb_consistency_and_occlusion_never_blend() {
        let mut q = refine_fixture();
        // Make pixel 4 fail FB consistency and pixel 5 occluded.
        q.motion.previous_to_current.as_mut().unwrap()[3] = Some([3.0, 0.0]);
        q.motion.visibility[5] = Visibility::Occluded;
        let report = refine(q.clone()).unwrap();
        assert_eq!(report.status[4], RefineStatus::FbRejected);
        assert_eq!(report.alpha[4], q.current.alpha[4]);
        assert_eq!(report.depth[4], q.current.depth[4]);
        assert_eq!(report.status[5], RefineStatus::Disoccluded);
        assert_eq!(report.alpha[5], q.current.alpha[5]);
        assert_eq!(report.depth[5], q.current.depth[5]);
    }

    #[test]
    fn refine_relative_depth_alignment_vs_calibrated_metric() {
        let mut q = refine_fixture();
        q.depth_unit = DepthUnit::RelativeUnitless;
        q.params.align_relative_depth = true;
        q.params.depth_tolerance = 0.25;
        q.params.temporal_depth_weight = 0.5;
        // Apply known scale=2.0, shift=1.0 drift to current relative depth.
        for (idx, d) in q.previous.depth.iter().enumerate() {
            q.current.depth[idx] = d.map(|v| 2.0 * v + 1.0);
        }
        // Align matched coordinates so depth pairs correspond cleanly.
        q.motion.current_to_previous = vec![Some([0.0, 0.0]); 8];
        q.motion.previous_to_current = Some(vec![Some([0.0, 0.0]); 8]);
        for f in [&mut q.previous, &mut q.current] {
            f.object_ids.fill(Some(1));
            f.color.channels.get_mut("Y").unwrap().fill(0.5);
            f.protection = None;
        }
        q.previous.depth = vec![
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(4.0),
            Some(5.0),
            Some(6.0),
            Some(7.0),
            Some(8.0),
        ];
        q.current.depth = q
            .previous
            .depth
            .iter()
            .map(|d| d.map(|v| 2.0 * v + 1.0))
            .collect();
        let rel = refine(q.clone()).unwrap();
        let al = rel.depth_alignment.expect("expected relative alignment");
        assert!((al.scale - 2.0).abs() < 1e-9, "scale={}", al.scale);
        assert!((al.shift - 1.0).abs() < 1e-9, "shift={}", al.shift);
        assert!(al.residual_mae_after < 1e-9);
        assert!(al.residual_mae_before > 1.0);

        // Calibrated metric depth must never be rescaled or shifted.
        q.depth_unit = DepthUnit::CalibratedMetricM;
        let metric = refine(q).unwrap();
        assert!(metric.depth_alignment.is_none());
    }

    #[test]
    fn refine_explicit_and_automatic_scene_cut_reset() {
        let mut q = refine_fixture();
        q.params.reset = true;
        let explicit = refine(q.clone()).unwrap();
        assert!(explicit.reset_triggered);
        assert_eq!(explicit.reset_reason.as_deref(), Some("explicit_reset"));
        assert_eq!(explicit.reset_count, 8);
        assert_eq!(explicit.alpha, q.current.alpha);
        assert_eq!(explicit.depth, q.current.depth);

        q.params.reset = false;
        q.params.scene_cut_threshold = 0.2;
        q.motion.visibility.fill(Visibility::Occluded);
        let auto = refine(q.clone()).unwrap();
        assert!(auto.reset_triggered);
        assert_eq!(auto.reset_reason.as_deref(), Some("scene_cut_threshold"));
        assert_eq!(auto.alpha, q.current.alpha);
    }

    #[test]
    fn refine_true_hole_stays_free_while_protected_region_tracks() {
        let mut q = refine_fixture();
        q.current.protection.as_mut().unwrap()[4] = ProtectionCell {
            region_id: 42,
            kind: ProtectionKind::TrueHole,
            confidence: 0.99,
        };
        q.current.alpha[4] = Some(0.0);
        let report = refine(q).unwrap();
        // True hole must not be filled from previous frame.
        assert_eq!(report.alpha[4], Some(0.0));
        // Protected opaque dropout at pixel 3 must still recover.
        assert!(report.alpha[3].unwrap() >= 0.95);
        assert_eq!(
            report.diagnostics.protected_summary[&42].true_hole_pixels,
            1
        );
    }

    #[test]
    fn refine_tile_matches_full_frame_slice_with_nonzero_origin() {
        let mut q = refine_fixture();
        let w = [-4, 10, 4, 11];
        for f in [&mut q.previous, &mut q.current] {
            f.color.metadata.display_window = w;
            f.color.metadata.data_window = w;
        }
        q.params.align_relative_depth = false;
        let full = refine(q.clone()).unwrap();
        q.tile = Some([-1, 10, 2, 11]);
        let tiled = refine(q).unwrap();
        assert_eq!(tiled.status, full.status[3..6]);
        assert_eq!(tiled.alpha, full.alpha[3..6]);
        assert_eq!(tiled.depth, full.depth[3..6]);
    }

    #[test]
    fn refine_rejects_invalid_inputs() {
        for case in 0..8 {
            let mut q = refine_fixture();
            match case {
                0 => q.schema_version = 99,
                1 => q.current.color.metadata.time_s = q.previous.color.metadata.time_s,
                2 => q.previous.revision = "stale".into(),
                3 => q.motion.convention = "backward".into(),
                4 => q.current.alpha[0] = Some(1.5),
                5 => q.current.confidence[0] = -0.1,
                6 => q.params.photometric_sigma = 0.0,
                _ => {
                    q.current.protection.as_mut().unwrap()[3] = ProtectionCell {
                        region_id: 0,
                        kind: ProtectionKind::ProtectedOpaque,
                        confidence: 0.9,
                    };
                }
            }
            assert!(refine(q).is_err(), "expected error for case {case}");
        }
    }
}
