//! Pure-CPU editable procedural curve sweep kernel with rotation-minimizing frames (RMF).
//!
//! Implements Wang et al. (2008) double-reflection RMF (rotation-minimizing / parallel-transport
//! framing) alongside a Frenet-Serret baseline comparison on the same open centerline.
//! Host-neutral and deterministic in `f64`. No DCC host, solver, scene writer, or GLB export.
//!
//! Scope notes:
//! - Open curves only; closed-loop curve frame closure is explicitly rejected as unsupported.
//! - Local adjacent-ring collapse/fold detection checks longitudinal forward progression of each
//!   profile vertex along the centerline tangent. Nonadjacent/global self-intersection QA is
//!   kept separate (`global_self_intersection_checked = false`).
//! - Never silently shrinks an authored section radius on local collapse or fold.

use crate::{add, cross, dot, finite, len, mul, sub, Unit, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::time::Instant;

pub const SWEEP_SCHEMA_VERSION: u32 = 1;
const MIN_TANGENT_LEN_FACTOR: f64 = 1e-12;
const REVERSAL_DOT_THRESHOLD: f64 = -1.0 + 1e-6;
const REFLECTION_EPS: f64 = 1e-24;
const DEFAULT_LOCAL_COLLAPSE_TOL: f64 = 1e-6;
const DEFAULT_SCOPE: &str = "pure-CPU open-curve RMF sweep kernel with local adjacent-ring collapse/fold diagnostics; no closed-loop frame closure, global nonadjacent self-intersection proof, or host/GLB export";

/// Framing method requested for the sweep.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameMethod {
    /// Double-reflection rotation-minimizing frame (Wang et al. 2008).
    #[default]
    RotationMinimizing,
}

/// Ordered centerline control sample with stable caller-supplied ID and explicit radius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveSection {
    /// Stable parameter identifier preserved across edits.
    pub section_id: String,
    /// Centerline position in caller `unit`.
    pub position: V,
    /// Positive cross-section radius scale in caller `unit` (or multiplier for custom profiles).
    pub radius: f64,
    /// Optional explicit unit tangent override. When omitted, estimated from adjacent sections.
    #[serde(default)]
    pub tangent: Option<V>,
}

/// Cross-section profile specification (closed 2D loop in the local `(normal, binormal)` plane).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProfileSpec {
    /// Regular unit circle with `samples` vertices starting at `+normal` (angle 0).
    Circle { samples: usize },
    /// Caller-supplied closed 2D loop in `(normal, binormal)` coordinates, scaled by section radius.
    Polygon { points: Vec<[f64; 2]> },
}

/// Input request for an editable open-curve procedural sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepRequest {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    /// Must be `false` in slice 1; closed-loop frame closure is explicitly rejected.
    #[serde(default)]
    pub is_closed_curve: bool,
    /// Optional initial normal hint at section 0 (projected perpendicular to initial tangent).
    #[serde(default)]
    pub initial_normal: Option<V>,
    #[serde(default)]
    pub frame_method: FrameMethod,
    #[serde(default)]
    pub cap_start: bool,
    #[serde(default)]
    pub cap_end: bool,
    /// Optional threshold on normalized longitudinal forward rate `dot(dP, T_seg) / ds`.
    /// Defaults to `1e-6`.
    #[serde(default)]
    pub local_collapse_tolerance: Option<f64>,
    pub profile: ProfileSpec,
    pub sections: Vec<CurveSection>,
}

/// Explicit machine-readable refusal categories.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepErrorCode {
    UnsupportedSchemaVersion,
    InvalidInput,
    NonFiniteValue,
    ClosedLoopUnsupported,
    NearZeroTangent,
    TangentReversal,
    CollapsedProfile,
    InvalidInitialNormal,
}

/// Hard input refusal returned when a sweep cannot be validly constructed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SweepError {
    pub code: SweepErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_id: Option<String>,
}

impl SweepError {
    fn new(code: SweepErrorCode, message: impl Into<String>, section_id: Option<String>) -> Self {
        Self {
            code,
            message: message.into(),
            section_id,
        }
    }
}

impl std::fmt::Display for SweepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.section_id {
            Some(id) => write!(f, "{:?} (section '{}'): {}", self.code, id, self.message),
            None => write!(f, "{:?}: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for SweepError {}

/// Overall surface-progression status of the generated sweep.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SweepQualityStatus {
    /// All adjacent-ring longitudinal forward rates are strictly positive above tolerance.
    Clean,
    /// At least one profile vertex collapsed (`|forward_rate| <= tol`) without reversal.
    LocalCollapseDetected,
    /// At least one profile vertex reversed/folded (`forward_rate < -tol`).
    LocalFoldDetected,
}

/// Local adjacent-ring collapse or fold finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalFoldFinding {
    pub kind: String,
    pub section_id_a: String,
    pub section_id_b: String,
    pub profile_index: usize,
    pub profile_angle_deg: f64,
    pub forward_rate: f64,
}

/// Orthonormal right-handed frame at a single centerline section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SectionFrame {
    pub section_id: String,
    pub arc_length: f64,
    pub tangent: V,
    pub normal: V,
    pub binormal: V,
    pub radius: f64,
    pub orthogonality_residual: f64,
    pub handedness: f64,
}

/// Provenance mapping a mesh vertex back to its parametric section and profile sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexProvenance {
    pub section_id: String,
    pub profile_index: usize,
    pub is_cap_center: bool,
}

/// Provenance mapping a mesh triangle back to the parametric section interval and profile segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaceProvenance {
    pub section_id_a: String,
    pub section_id_b: String,
    pub profile_segment_index: Option<usize>,
    pub is_cap: bool,
}

/// Host-neutral editable indexed geometry produced by the sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweptMesh {
    pub unit: Unit,
    pub vertices: Vec<V>,
    pub normals: Vec<V>,
    pub uvs: Vec<[f64; 2]>,
    pub triangles: Vec<[usize; 3]>,
    pub vertex_provenance: Vec<VertexProvenance>,
    pub face_provenance: Vec<FaceProvenance>,
}

/// Recorded parametric source enabling round-trip editing without losing section IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParametricSourceRecord {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub is_closed_curve: bool,
    pub frame_method: FrameMethod,
    pub cap_start: bool,
    pub cap_end: bool,
    pub profile: ProfileSpec,
    pub section_count: usize,
    pub profile_sample_count: usize,
    pub section_ids: Vec<String>,
    pub sections: Vec<CurveSection>,
    pub recipe_digest: String,
}

/// Comparison metrics between the RMF sweep and a Frenet-Serret baseline on the same curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineComparison {
    pub baseline_method: String,
    pub frenet_flip_count: usize,
    pub frenet_straight_fallback_count: usize,
    pub rmf_max_frame_step_deg: f64,
    pub frenet_max_frame_step_deg: f64,
    pub rmf_total_twist_deg: f64,
    pub frenet_total_twist_deg: f64,
    pub p95_vertex_distance: f64,
    pub max_vertex_distance: f64,
    pub rmf_elapsed_ms: f64,
    pub frenet_elapsed_ms: f64,
    pub peak_rss_bytes: Option<u64>,
}

/// Aggregate geometric diagnostics for the sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepMetrics {
    pub total_arc_length: f64,
    pub max_orthogonality_residual: f64,
    pub max_handedness_error: f64,
    pub max_ring_radius_residual: f64,
    pub min_forward_rate: f64,
    pub local_collapse_count: usize,
    pub local_fold_count: usize,
    pub global_self_intersection_checked: bool,
}

/// Full result returned by `sweep_curve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepReport {
    pub schema_version: u32,
    pub scope: String,
    pub quality_status: SweepQualityStatus,
    pub is_clean: bool,
    pub geometry_digest: String,
    pub source_record: ParametricSourceRecord,
    pub frames: Vec<SectionFrame>,
    pub mesh: SweptMesh,
    pub metrics: SweepMetrics,
    pub local_fold_findings: Vec<LocalFoldFinding>,
    pub baseline_comparison: BaselineComparison,
}

/// Compute a deterministic host-neutral open-curve sweep with RMF framing,
/// smooth outward surface normals, Frenet baseline comparison, and local collapse/fold diagnostics.
pub fn sweep_curve(req: &SweepRequest) -> Result<SweepReport, SweepError> {
    if req.schema_version != SWEEP_SCHEMA_VERSION {
        return Err(SweepError::new(
            SweepErrorCode::UnsupportedSchemaVersion,
            format!(
                "unsupported schema_version {}; expected {}",
                req.schema_version, SWEEP_SCHEMA_VERSION
            ),
            None,
        ));
    }
    if req.is_closed_curve {
        return Err(SweepError::new(
            SweepErrorCode::ClosedLoopUnsupported,
            "closed-loop curve frame closure is not supported in this slice",
            None,
        ));
    }
    if req.revision.trim().is_empty() {
        return Err(SweepError::new(
            SweepErrorCode::InvalidInput,
            "revision must be non-empty",
            None,
        ));
    }
    if req.sections.len() < 2 {
        return Err(SweepError::new(
            SweepErrorCode::InvalidInput,
            "at least 2 centerline sections are required",
            None,
        ));
    }

    let collapse_tol = req
        .local_collapse_tolerance
        .unwrap_or(DEFAULT_LOCAL_COLLAPSE_TOL);
    if !collapse_tol.is_finite() || collapse_tol < 0.0 {
        return Err(SweepError::new(
            SweepErrorCode::NonFiniteValue,
            "local_collapse_tolerance must be finite and non-negative",
            None,
        ));
    }

    // Validate sections and IDs.
    let mut seen_ids = BTreeSet::new();
    for s in &req.sections {
        if s.section_id.trim().is_empty() {
            return Err(SweepError::new(
                SweepErrorCode::InvalidInput,
                "section_id must be non-empty",
                None,
            ));
        }
        if !seen_ids.insert(s.section_id.as_str()) {
            return Err(SweepError::new(
                SweepErrorCode::InvalidInput,
                format!("duplicate section_id '{}'", s.section_id),
                Some(s.section_id.clone()),
            ));
        }
        if !finite(s.position) || !s.radius.is_finite() {
            return Err(SweepError::new(
                SweepErrorCode::NonFiniteValue,
                "section position and radius must be finite",
                Some(s.section_id.clone()),
            ));
        }
        if s.radius <= 0.0 {
            return Err(SweepError::new(
                SweepErrorCode::CollapsedProfile,
                format!("section radius must be > 0, got {}", s.radius),
                Some(s.section_id.clone()),
            ));
        }
        if let Some(t) = s.tangent {
            if !finite(t) {
                return Err(SweepError::new(
                    SweepErrorCode::NonFiniteValue,
                    "section tangent override must be finite",
                    Some(s.section_id.clone()),
                ));
            }
        }
    }

    // Build and validate profile loop.
    let (profile_pts, profile_angles_deg) = build_profile(&req.profile)?;
    let n_sec = req.sections.len();
    let n_prof = profile_pts.len();

    // Compute segment vectors, arc lengths, and tangents.
    let mut seg_lengths = Vec::with_capacity(n_sec - 1);
    let mut seg_tangents = Vec::with_capacity(n_sec - 1);
    let mut arc_lengths = Vec::with_capacity(n_sec);
    arc_lengths.push(0.0);
    let mut total_len = 0.0;

    for i in 0..(n_sec - 1) {
        let d = sub(req.sections[i + 1].position, req.sections[i].position);
        let l = len(d);
        let scale = 1.0_f64
            .max(len(req.sections[i].position))
            .max(len(req.sections[i + 1].position));
        if !l.is_finite() || l <= MIN_TANGENT_LEN_FACTOR * scale {
            return Err(SweepError::new(
                SweepErrorCode::NearZeroTangent,
                format!(
                    "near-zero centerline segment between '{}' and '{}'",
                    req.sections[i].section_id,
                    req.sections[i + 1].section_id
                ),
                Some(req.sections[i].section_id.clone()),
            ));
        }
        seg_lengths.push(l);
        seg_tangents.push(mul(d, 1.0 / l));
        total_len += l;
        arc_lengths.push(total_len);
    }

    // Reject tangent reversals on consecutive segments.
    for i in 0..(seg_tangents.len().saturating_sub(1)) {
        if dot(seg_tangents[i], seg_tangents[i + 1]) <= REVERSAL_DOT_THRESHOLD {
            return Err(SweepError::new(
                SweepErrorCode::TangentReversal,
                format!(
                    "centerline reverses direction at section '{}'",
                    req.sections[i + 1].section_id
                ),
                Some(req.sections[i + 1].section_id.clone()),
            ));
        }
    }

    // Compute per-section unit tangents (using caller override when provided).
    let mut tangents = Vec::with_capacity(n_sec);
    for (i, sec) in req.sections.iter().enumerate() {
        let raw_t = if let Some(t) = sec.tangent {
            t
        } else if i == 0 {
            seg_tangents[0]
        } else if i == n_sec - 1 {
            seg_tangents[n_sec - 2]
        } else {
            add(seg_tangents[i - 1], seg_tangents[i])
        };
        let tl = len(raw_t);
        if !tl.is_finite() || tl <= MIN_TANGENT_LEN_FACTOR {
            return Err(SweepError::new(
                SweepErrorCode::NearZeroTangent,
                format!("near-zero tangent at section '{}'", sec.section_id),
                Some(sec.section_id.clone()),
            ));
        }
        let t_unit = mul(raw_t, 1.0 / tl);
        if i > 0 && dot(tangents[i - 1], t_unit) <= REVERSAL_DOT_THRESHOLD {
            return Err(SweepError::new(
                SweepErrorCode::TangentReversal,
                format!("tangent reverses direction at section '{}'", sec.section_id),
                Some(sec.section_id.clone()),
            ));
        }
        tangents.push(t_unit);
    }

    // Initialize starting normal perpendicular to tangents[0].
    let n0 = initial_normal(tangents[0], req.initial_normal)?;

    // Build RMF frames (Wang et al. 2008 double reflection).
    let rmf_start = Instant::now();
    let rmf_frames = build_rmf_frames(&req.sections, &tangents, &arc_lengths, n0);
    let rmf_elapsed_ms = rmf_start.elapsed().as_secs_f64() * 1000.0;

    // Build Frenet-Serret baseline frames on the same curve.
    let frenet_start = Instant::now();
    let (frenet_ns, frenet_bs, frenet_flip_count, frenet_straight_fallback_count) =
        build_frenet_frames(&tangents, n0);
    let frenet_elapsed_ms = frenet_start.elapsed().as_secs_f64() * 1000.0;

    // Compare RMF vs Frenet frame twist and vertex distances.
    let baseline_comparison = compare_frames(
        &req.sections,
        &profile_pts,
        &rmf_frames,
        &tangents,
        &frenet_ns,
        &frenet_bs,
        frenet_flip_count,
        frenet_straight_fallback_count,
        rmf_elapsed_ms,
        frenet_elapsed_ms,
    );

    // Build swept ring positions and UVs.
    let ring_vertex_count = n_sec * n_prof;
    let mut vertices = Vec::with_capacity(ring_vertex_count + 2);
    let mut uvs = Vec::with_capacity(ring_vertex_count + 2);
    let mut vertex_provenance = Vec::with_capacity(ring_vertex_count + 2);

    let mut max_ortho_res = 0.0_f64;
    let mut max_hand_err = 0.0_f64;
    let mut max_radius_res = 0.0_f64;

    for (i, frame) in rmf_frames.iter().enumerate() {
        max_ortho_res = max_ortho_res.max(frame.orthogonality_residual);
        max_hand_err = max_hand_err.max((frame.handedness - 1.0).abs());
        let sec = &req.sections[i];
        let v_coord = if total_len > 0.0 {
            frame.arc_length / total_len
        } else {
            0.0
        };
        for (k, pt) in profile_pts.iter().enumerate() {
            let offset = add(
                mul(frame.normal, pt[0] * sec.radius),
                mul(frame.binormal, pt[1] * sec.radius),
            );
            let p = add(sec.position, offset);
            vertices.push(p);
            uvs.push([k as f64 / n_prof as f64, v_coord]);
            vertex_provenance.push(VertexProvenance {
                section_id: sec.section_id.clone(),
                profile_index: k,
                is_cap_center: false,
            });
            let expected_r = (pt[0] * pt[0] + pt[1] * pt[1]).sqrt() * sec.radius;
            let actual_r = len(sub(p, sec.position));
            max_radius_res = max_radius_res.max((actual_r - expected_r).abs());
        }
    }

    // Compute smooth outward side normals from the swept surface derivatives (excluding caps).
    let mut normals = Vec::with_capacity(ring_vertex_count + 2);
    for i in 0..n_sec {
        let i_prev = i.saturating_sub(1);
        let i_next = (i + 1).min(n_sec - 1);
        for k in 0..n_prof {
            let k_prev = (k + n_prof - 1) % n_prof;
            let k_next = (k + 1) % n_prof;
            let dp_dprof = sub(vertices[i * n_prof + k_next], vertices[i * n_prof + k_prev]);
            let dp_ds = sub(vertices[i_next * n_prof + k], vertices[i_prev * n_prof + k]);
            let raw_n = cross(dp_dprof, dp_ds);
            let nl = len(raw_n);
            let n = if nl.is_finite() && nl > 1e-18 {
                mul(raw_n, 1.0 / nl)
            } else {
                // Fallback to radial direction in frame plane when surface derivative degenerates.
                let pt = profile_pts[k];
                let r_vec = add(
                    mul(rmf_frames[i].normal, pt[0]),
                    mul(rmf_frames[i].binormal, pt[1]),
                );
                let rl = len(r_vec);
                if rl > 0.0 {
                    mul(r_vec, 1.0 / rl)
                } else {
                    rmf_frames[i].normal
                }
            };
            normals.push(n);
        }
    }

    // Assemble outward CCW triangles for side rings.
    let mut triangles = Vec::with_capacity((n_sec - 1) * n_prof * 2 + 2 * n_prof);
    let mut face_provenance = Vec::with_capacity((n_sec - 1) * n_prof * 2 + 2 * n_prof);
    for i in 0..(n_sec - 1) {
        let sid_a = &req.sections[i].section_id;
        let sid_b = &req.sections[i + 1].section_id;
        for k in 0..n_prof {
            let k_next = (k + 1) % n_prof;
            let v00 = i * n_prof + k;
            let v01 = i * n_prof + k_next;
            let v10 = (i + 1) * n_prof + k;
            let v11 = (i + 1) * n_prof + k_next;
            triangles.push([v00, v01, v11]);
            face_provenance.push(FaceProvenance {
                section_id_a: sid_a.clone(),
                section_id_b: sid_b.clone(),
                profile_segment_index: Some(k),
                is_cap: false,
            });
            triangles.push([v00, v11, v10]);
            face_provenance.push(FaceProvenance {
                section_id_a: sid_a.clone(),
                section_id_b: sid_b.clone(),
                profile_segment_index: Some(k),
                is_cap: false,
            });
        }
    }

    // Optional start/end caps (kept strictly separate from side smooth normals).
    if req.cap_start {
        let center_idx = vertices.len();
        vertices.push(req.sections[0].position);
        normals.push(mul(tangents[0], -1.0));
        uvs.push([0.5, 0.5]);
        vertex_provenance.push(VertexProvenance {
            section_id: req.sections[0].section_id.clone(),
            profile_index: 0,
            is_cap_center: true,
        });
        for k in 0..n_prof {
            let k_next = (k + 1) % n_prof;
            triangles.push([center_idx, k_next, k]);
            face_provenance.push(FaceProvenance {
                section_id_a: req.sections[0].section_id.clone(),
                section_id_b: req.sections[0].section_id.clone(),
                profile_segment_index: Some(k),
                is_cap: true,
            });
        }
    }
    if req.cap_end {
        let last = n_sec - 1;
        let base = last * n_prof;
        let center_idx = vertices.len();
        vertices.push(req.sections[last].position);
        normals.push(tangents[last]);
        uvs.push([0.5, 0.5]);
        vertex_provenance.push(VertexProvenance {
            section_id: req.sections[last].section_id.clone(),
            profile_index: 0,
            is_cap_center: true,
        });
        for k in 0..n_prof {
            let k_next = (k + 1) % n_prof;
            triangles.push([center_idx, base + k, base + k_next]);
            face_provenance.push(FaceProvenance {
                section_id_a: req.sections[last].section_id.clone(),
                section_id_b: req.sections[last].section_id.clone(),
                profile_segment_index: Some(k),
                is_cap: true,
            });
        }
    }

    // Local adjacent-ring collapse / fold diagnostics.
    // Never silently shrink the authored radius; report explicitly.
    let mut local_fold_findings = Vec::new();
    let mut min_forward_rate = f64::INFINITY;
    let mut local_collapse_count = 0usize;
    let mut local_fold_count = 0usize;

    for i in 0..(n_sec - 1) {
        let t_seg = seg_tangents[i];
        let ds = seg_lengths[i];
        let sid_a = &req.sections[i].section_id;
        let sid_b = &req.sections[i + 1].section_id;
        for (k, &angle_deg) in profile_angles_deg.iter().enumerate() {
            let p_a = vertices[i * n_prof + k];
            let p_b = vertices[(i + 1) * n_prof + k];
            let rate = dot(sub(p_b, p_a), t_seg) / ds;
            min_forward_rate = min_forward_rate.min(rate);
            if rate < -collapse_tol {
                local_fold_count += 1;
                local_fold_findings.push(LocalFoldFinding {
                    kind: "local_fold".to_string(),
                    section_id_a: sid_a.clone(),
                    section_id_b: sid_b.clone(),
                    profile_index: k,
                    profile_angle_deg: angle_deg,
                    forward_rate: rate,
                });
            } else if rate <= collapse_tol {
                local_collapse_count += 1;
                local_fold_findings.push(LocalFoldFinding {
                    kind: "local_collapse".to_string(),
                    section_id_a: sid_a.clone(),
                    section_id_b: sid_b.clone(),
                    profile_index: k,
                    profile_angle_deg: angle_deg,
                    forward_rate: rate,
                });
            }
        }
    }

    let quality_status = if local_fold_count > 0 {
        SweepQualityStatus::LocalFoldDetected
    } else if local_collapse_count > 0 {
        SweepQualityStatus::LocalCollapseDetected
    } else {
        SweepQualityStatus::Clean
    };

    let mesh = SweptMesh {
        unit: req.unit,
        vertices,
        normals,
        uvs,
        triangles,
        vertex_provenance,
        face_provenance,
    };

    let recipe_digest = compute_recipe_digest(req);
    let geometry_digest = compute_geometry_digest(&mesh);

    let source_record = ParametricSourceRecord {
        schema_version: req.schema_version,
        revision: req.revision.clone(),
        unit: req.unit,
        is_closed_curve: req.is_closed_curve,
        frame_method: req.frame_method,
        cap_start: req.cap_start,
        cap_end: req.cap_end,
        profile: req.profile.clone(),
        section_count: n_sec,
        profile_sample_count: n_prof,
        section_ids: req.sections.iter().map(|s| s.section_id.clone()).collect(),
        sections: req.sections.clone(),
        recipe_digest,
    };

    let metrics = SweepMetrics {
        total_arc_length: total_len,
        max_orthogonality_residual: max_ortho_res,
        max_handedness_error: max_hand_err,
        max_ring_radius_residual: max_radius_res,
        min_forward_rate,
        local_collapse_count,
        local_fold_count,
        global_self_intersection_checked: false,
    };

    Ok(SweepReport {
        schema_version: SWEEP_SCHEMA_VERSION,
        scope: DEFAULT_SCOPE.to_string(),
        quality_status,
        is_clean: quality_status == SweepQualityStatus::Clean,
        geometry_digest,
        source_record,
        frames: rmf_frames,
        mesh,
        metrics,
        local_fold_findings,
        baseline_comparison,
    })
}

fn build_profile(spec: &ProfileSpec) -> Result<(Vec<[f64; 2]>, Vec<f64>), SweepError> {
    match spec {
        ProfileSpec::Circle { samples } => {
            if *samples < 3 {
                return Err(SweepError::new(
                    SweepErrorCode::CollapsedProfile,
                    format!(
                        "circle profile requires at least 3 samples, got {}",
                        samples
                    ),
                    None,
                ));
            }
            let mut pts = Vec::with_capacity(*samples);
            let mut angles = Vec::with_capacity(*samples);
            for k in 0..*samples {
                let theta = std::f64::consts::TAU * (k as f64) / (*samples as f64);
                pts.push([theta.cos(), theta.sin()]);
                angles.push(theta.to_degrees());
            }
            Ok((pts, angles))
        }
        ProfileSpec::Polygon { points } => {
            if points.len() < 3 {
                return Err(SweepError::new(
                    SweepErrorCode::CollapsedProfile,
                    format!(
                        "polygon profile requires at least 3 points, got {}",
                        points.len()
                    ),
                    None,
                ));
            }
            let mut signed_area = 0.0;
            let mut angles = Vec::with_capacity(points.len());
            for i in 0..points.len() {
                let a = points[i];
                if !a[0].is_finite() || !a[1].is_finite() {
                    return Err(SweepError::new(
                        SweepErrorCode::NonFiniteValue,
                        "polygon profile coordinates must be finite",
                        None,
                    ));
                }
                let b = points[(i + 1) % points.len()];
                signed_area += a[0] * b[1] - b[0] * a[1];
                let mut deg = a[1].atan2(a[0]).to_degrees();
                if deg < 0.0 {
                    deg += 360.0;
                }
                angles.push(deg);
            }
            if (signed_area * 0.5).abs() <= 1e-12 {
                return Err(SweepError::new(
                    SweepErrorCode::CollapsedProfile,
                    "polygon profile has near-zero enclosed area",
                    None,
                ));
            }
            Ok((points.clone(), angles))
        }
    }
}

fn initial_normal(t0: V, hint: Option<V>) -> Result<V, SweepError> {
    if let Some(h) = hint {
        if !finite(h) {
            return Err(SweepError::new(
                SweepErrorCode::NonFiniteValue,
                "initial_normal must be finite",
                None,
            ));
        }
        let proj = sub(h, mul(t0, dot(h, t0)));
        let l = len(proj);
        if !l.is_finite() || l <= 1e-12 {
            return Err(SweepError::new(
                SweepErrorCode::InvalidInitialNormal,
                "initial_normal is parallel to or degenerate with initial tangent",
                None,
            ));
        }
        return Ok(mul(proj, 1.0 / l));
    }
    // Pick the coordinate axis least aligned with t0 for maximum numerical conditioning.
    let ref_axis = if t0[0].abs() <= t0[1].abs() && t0[0].abs() <= t0[2].abs() {
        [1.0, 0.0, 0.0]
    } else if t0[1].abs() <= t0[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let proj = sub(ref_axis, mul(t0, dot(ref_axis, t0)));
    Ok(mul(proj, 1.0 / len(proj)))
}

fn build_rmf_frames(
    sections: &[CurveSection],
    tangents: &[V],
    arc_lengths: &[f64],
    n0: V,
) -> Vec<SectionFrame> {
    let n = sections.len();
    let mut frames = Vec::with_capacity(n);

    let mut r = n0;
    let mut t = tangents[0];
    let mut s = normalize(cross(t, r));
    frames.push(make_frame(&sections[0], arc_lengths[0], t, r, s));

    for i in 0..(n - 1) {
        let v1 = sub(sections[i + 1].position, sections[i].position);
        let c1 = dot(v1, v1);
        let (r_l, t_l) = if c1 > REFLECTION_EPS {
            (
                sub(r, mul(v1, 2.0 / c1 * dot(v1, r))),
                sub(t, mul(v1, 2.0 / c1 * dot(v1, t))),
            )
        } else {
            (r, t)
        };
        let t_next = tangents[i + 1];
        let v2 = sub(t_next, t_l);
        let c2 = dot(v2, v2);
        let mut r_next = if c2 > REFLECTION_EPS {
            sub(r_l, mul(v2, 2.0 / c2 * dot(v2, r_l)))
        } else {
            r_l
        };
        // Re-orthonormalize defensively to keep residual near machine epsilon.
        r_next = normalize(sub(r_next, mul(t_next, dot(r_next, t_next))));
        let s_next = normalize(cross(t_next, r_next));

        t = t_next;
        r = r_next;
        s = s_next;
        frames.push(make_frame(&sections[i + 1], arc_lengths[i + 1], t, r, s));
    }

    frames
}

fn make_frame(sec: &CurveSection, arc_length: f64, t: V, r: V, s: V) -> SectionFrame {
    let ortho_res = dot(t, r)
        .abs()
        .max(dot(t, s).abs())
        .max(dot(r, s).abs())
        .max((len(t) - 1.0).abs())
        .max((len(r) - 1.0).abs())
        .max((len(s) - 1.0).abs());
    let handedness = dot(cross(t, r), s);
    SectionFrame {
        section_id: sec.section_id.clone(),
        arc_length,
        tangent: t,
        normal: r,
        binormal: s,
        radius: sec.radius,
        orthogonality_residual: ortho_res,
        handedness,
    }
}

fn build_frenet_frames(tangents: &[V], n0: V) -> (Vec<V>, Vec<V>, usize, usize) {
    let n = tangents.len();
    let mut normals = Vec::with_capacity(n);
    let mut binormals = Vec::with_capacity(n);
    let mut flips = 0usize;
    let mut fallbacks = 0usize;
    let mut prev_n = n0;

    for i in 0..n {
        let t = tangents[i];
        let dt = if i == 0 {
            sub(tangents[1], tangents[0])
        } else if i == n - 1 {
            sub(tangents[n - 1], tangents[n - 2])
        } else {
            sub(tangents[i + 1], tangents[i - 1])
        };
        let dt_perp = sub(dt, mul(t, dot(dt, t)));
        let l = len(dt_perp);
        let cur_n = if l > 1e-9 {
            let cand = mul(dt_perp, 1.0 / l);
            if i > 0 && dot(prev_n, cand) < -0.5 {
                flips += 1;
            }
            cand
        } else {
            // Zero curvature (straight segment or inflection): carry previous frame normal.
            fallbacks += 1;
            let p = sub(prev_n, mul(t, dot(prev_n, t)));
            let pl = len(p);
            if pl > 1e-12 {
                mul(p, 1.0 / pl)
            } else {
                prev_n
            }
        };
        let cur_b = normalize(cross(t, cur_n));
        normals.push(cur_n);
        binormals.push(cur_b);
        prev_n = cur_n;
    }

    (normals, binormals, flips, fallbacks)
}

#[allow(clippy::too_many_arguments)]
fn compare_frames(
    sections: &[CurveSection],
    profile_pts: &[[f64; 2]],
    rmf: &[SectionFrame],
    tangents: &[V],
    frenet_ns: &[V],
    frenet_bs: &[V],
    frenet_flip_count: usize,
    frenet_straight_fallback_count: usize,
    rmf_elapsed_ms: f64,
    frenet_elapsed_ms: f64,
) -> BaselineComparison {
    let mut rmf_max_step = 0.0_f64;
    let mut frenet_max_step = 0.0_f64;
    let mut rmf_twist = 0.0_f64;
    let mut frenet_twist = 0.0_f64;

    for i in 0..(sections.len() - 1) {
        let rmf_step = angle_between(rmf[i].normal, rmf[i + 1].normal).to_degrees();
        let frenet_step = angle_between(frenet_ns[i], frenet_ns[i + 1]).to_degrees();
        rmf_max_step = rmf_max_step.max(rmf_step);
        frenet_max_step = frenet_max_step.max(frenet_step);
        let t_step = angle_between(tangents[i], tangents[i + 1]).to_degrees();
        rmf_twist += (rmf_step - t_step).abs();
        frenet_twist += (frenet_step - t_step).abs();
    }

    let mut distances = Vec::with_capacity(sections.len() * profile_pts.len());
    for (i, sec) in sections.iter().enumerate() {
        for pt in profile_pts {
            let p_rmf = add(
                sec.position,
                add(
                    mul(rmf[i].normal, pt[0] * sec.radius),
                    mul(rmf[i].binormal, pt[1] * sec.radius),
                ),
            );
            let p_frenet = add(
                sec.position,
                add(
                    mul(frenet_ns[i], pt[0] * sec.radius),
                    mul(frenet_bs[i], pt[1] * sec.radius),
                ),
            );
            distances.push(len(sub(p_rmf, p_frenet)));
        }
    }
    distances.sort_by(|a, b| a.total_cmp(b));
    let max_dist = distances.last().copied().unwrap_or(0.0);
    let p95_dist = if distances.is_empty() {
        0.0
    } else {
        let idx = ((distances.len() as f64) * 0.95).ceil() as usize;
        distances[idx.saturating_sub(1).min(distances.len() - 1)]
    };

    BaselineComparison {
        baseline_method: "frenet_serret_with_straight_fallback".to_string(),
        frenet_flip_count,
        frenet_straight_fallback_count,
        rmf_max_frame_step_deg: rmf_max_step,
        frenet_max_frame_step_deg: frenet_max_step,
        rmf_total_twist_deg: rmf_twist,
        frenet_total_twist_deg: frenet_twist,
        p95_vertex_distance: p95_dist,
        max_vertex_distance: max_dist,
        rmf_elapsed_ms,
        frenet_elapsed_ms,
        peak_rss_bytes: None,
    }
}

fn normalize(v: V) -> V {
    let l = len(v);
    if l > 0.0 {
        mul(v, 1.0 / l)
    } else {
        v
    }
}

fn angle_between(a: V, b: V) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos()
}

/// Deterministic FNV-1a 64-bit hex digest over canonical bytes.
fn fnv1a_64_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn hash_f64(buf: &mut Vec<u8>, v: f64) {
    let canonical = if v == 0.0 { 0.0_f64 } else { v };
    buf.extend_from_slice(&canonical.to_le_bytes());
}

fn hash_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn compute_recipe_digest(req: &SweepRequest) -> String {
    let mut buf = Vec::new();
    buf.extend_from_slice(&req.schema_version.to_le_bytes());
    hash_str(&mut buf, &req.revision);
    buf.push(match req.unit {
        Unit::Meters => 0,
        Unit::Centimeters => 1,
        Unit::Millimeters => 2,
    });
    buf.push(u8::from(req.is_closed_curve));
    buf.push(u8::from(req.cap_start));
    buf.push(u8::from(req.cap_end));
    if let Some(n) = req.initial_normal {
        buf.push(1);
        for c in n {
            hash_f64(&mut buf, c);
        }
    } else {
        buf.push(0);
    }
    match &req.profile {
        ProfileSpec::Circle { samples } => {
            buf.push(0);
            buf.extend_from_slice(&(*samples as u64).to_le_bytes());
        }
        ProfileSpec::Polygon { points } => {
            buf.push(1);
            buf.extend_from_slice(&(points.len() as u64).to_le_bytes());
            for p in points {
                hash_f64(&mut buf, p[0]);
                hash_f64(&mut buf, p[1]);
            }
        }
    }
    buf.extend_from_slice(&(req.sections.len() as u64).to_le_bytes());
    for s in &req.sections {
        hash_str(&mut buf, &s.section_id);
        for c in s.position {
            hash_f64(&mut buf, c);
        }
        hash_f64(&mut buf, s.radius);
        if let Some(t) = s.tangent {
            buf.push(1);
            for c in t {
                hash_f64(&mut buf, c);
            }
        } else {
            buf.push(0);
        }
    }
    fnv1a_64_hex(&buf)
}

fn compute_geometry_digest(mesh: &SweptMesh) -> String {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(mesh.vertices.len() as u64).to_le_bytes());
    for v in &mesh.vertices {
        for c in v {
            hash_f64(&mut buf, *c);
        }
    }
    buf.extend_from_slice(&(mesh.normals.len() as u64).to_le_bytes());
    for n in &mesh.normals {
        for c in n {
            hash_f64(&mut buf, *c);
        }
    }
    buf.extend_from_slice(&(mesh.uvs.len() as u64).to_le_bytes());
    for uv in &mesh.uvs {
        hash_f64(&mut buf, uv[0]);
        hash_f64(&mut buf, uv[1]);
    }
    buf.extend_from_slice(&(mesh.triangles.len() as u64).to_le_bytes());
    for tri in &mesh.triangles {
        for idx in tri {
            buf.extend_from_slice(&(*idx as u64).to_le_bytes());
        }
    }
    fnv1a_64_hex(&buf)
}
