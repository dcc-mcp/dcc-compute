//! Read-only conservative static and swept vertex-face (VF) and edge-edge (EE) contact queries.
//!
//! Reuses host-neutral `Snapshot`, `Unit`, `revision`, stable IDs, and `spatial::sweep_pairs`.
//! Detection is strictly read-only and separate from any collision response or solver step.
//! Unsupported or degenerate cases return explicit errors rather than claiming zero contact.

use crate::spatial::{sweep_pairs, Aabb};
use crate::{add, cross, dot, edge_distance, finite, len, mul, point_tri, sub, Snapshot, Tri, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Configuration for conservative swept contact queries over normalized time `t in [0, 1]`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweptConfig {
    /// Positive contact thickness / tolerance in meters.
    pub tolerance_m: f64,
    /// Minimum time interval width for conservative branch-and-bound refinement.
    pub time_resolution: f64,
    /// Maximum subdivision evaluations per primitive pair before returning an explicit error.
    pub max_evals: usize,
    /// Optional cap on total detailed findings returned in `ContactReport`.
    pub max_findings: usize,
}

impl Default for SweptConfig {
    fn default() -> Self {
        Self {
            tolerance_m: 1e-4,
            time_resolution: 1e-4,
            max_evals: 4096,
            max_findings: 200,
        }
    }
}

impl SweptConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.tolerance_m.is_finite() || self.tolerance_m <= 0.0 {
            return Err("tolerance_m must be finite and positive".into());
        }
        if !self.time_resolution.is_finite()
            || self.time_resolution <= 0.0
            || self.time_resolution > 1.0
        {
            return Err("time_resolution must be finite and in (0, 1]".into());
        }
        if self.max_evals == 0 {
            return Err("max_evals must be > 0".into());
        }
        Ok(())
    }
}

/// Disjoint classification for a static or swept contact query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactKind {
    /// Strictly separated beyond `tolerance_m` for the entire query.
    Separated,
    /// Already overlapping or within contact tolerance at `t = 0`.
    InitialOverlap,
    /// Clean crossing during `(0, 1]` from separated endpoints.
    Crossing,
    /// Grazing or touching within `tolerance_m` without strict crossing proof.
    Touching,
    /// Coplanar (VF) or collinear (EE) overlap.
    CoplanarOverlap,
    /// Expected topological adjacency on shared vertices/edges within the same object.
    ExpectedAdjacency,
    /// Ambiguous within numerical/tolerance uncertainty; not certified clean.
    Uncertain,
}

/// Conservative contact time interval in normalized time `t in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactInterval {
    pub t_enter: f64,
    pub t_exit: f64,
}

/// Detailed result of a single VF or EE contact query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactResult {
    pub kind: ContactKind,
    /// Conservative contact intervals in `[0, 1]` (empty for `Separated`).
    pub intervals: Vec<ContactInterval>,
    /// True when the pair separates and re-enters contact (multiple disjoint intervals).
    pub separation_reentry: bool,
    /// Minimum observed distance in meters.
    pub min_distance_m: f64,
    /// Conservative uncertainty bound in meters associated with `min_distance_m` / intervals.
    pub uncertainty_m: f64,
    /// Number of distance/bound evaluations performed.
    pub eval_count: usize,
}

/// Stable identifier record for a primitive-pair finding in a mesh snapshot query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContactFinding {
    /// `"vertex_face"` or `"edge_edge"`.
    pub primitive: String,
    pub kind: ContactKind,
    pub object_a: String,
    pub ids_a: Vec<String>,
    pub object_b: String,
    pub ids_b: Vec<String>,
    pub intervals: Vec<ContactInterval>,
    pub separation_reentry: bool,
    pub min_distance_m: f64,
    pub uncertainty_m: f64,
}

/// Read-only report produced by `query_mesh_contacts`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContactReport {
    pub revision: String,
    pub unit: crate::Unit,
    pub tolerance_m: f64,
    pub pairs_checked: usize,
    pub expected_adjacency_count: usize,
    pub total_findings: usize,
    pub truncated: bool,
    pub findings: Vec<ContactFinding>,
}

fn lerp_v(a: V, b: V, t: f64) -> V {
    add(a, mul(sub(b, a), t))
}

fn lerp_tri(a: Tri, b: Tri, t: f64) -> Tri {
    [
        lerp_v(a[0], b[0], t),
        lerp_v(a[1], b[1], t),
        lerp_v(a[2], b[2], t),
    ]
}

fn validate_tri(t: Tri, eps: f64) -> Result<(), String> {
    if t.iter().any(|&p| !finite(p)) {
        return Err("non-finite vertex coordinate in triangle".into());
    }
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let min_area = (eps * eps).min(1e-12);
    if len(n) <= min_area {
        return Err("degenerate zero-area triangle is unsupported".into());
    }
    Ok(())
}

fn validate_edge(e: [V; 2], eps: f64) -> Result<(), String> {
    if e.iter().any(|&p| !finite(p)) {
        return Err("non-finite vertex coordinate in edge".into());
    }
    let min_len = eps.min(1e-6) * 1e-6;
    if len(sub(e[1], e[0])) <= min_len {
        return Err("degenerate zero-length edge is unsupported".into());
    }
    Ok(())
}

fn validate_snapshot(s: &Snapshot) -> Result<(), String> {
    if s.schema_version != 1 {
        return Err("unsupported snapshot schema_version (expected 1)".into());
    }
    if s.revision.trim().is_empty() {
        return Err("snapshot revision must be non-empty".into());
    }
    let mut obj_ids = BTreeSet::new();
    for o in &s.objects {
        if o.id.trim().is_empty() || !obj_ids.insert(o.id.as_str()) {
            return Err("snapshot object id must be non-empty and unique".into());
        }
        if !o.transform_determinant.is_finite() || o.transform_determinant == 0.0 {
            return Err("snapshot object transform_determinant must be finite and non-zero".into());
        }
        let mut vert_ids = BTreeSet::new();
        for v in &o.vertices {
            if v.id.trim().is_empty() || !vert_ids.insert(v.id.as_str()) {
                return Err("snapshot vertex id must be non-empty and unique".into());
            }
            if !finite(v.position) {
                return Err("non-finite vertex coordinate in snapshot".into());
            }
        }
        let mut face_ids = BTreeSet::new();
        for f in &o.faces {
            if f.id.trim().is_empty() || !face_ids.insert(f.id.as_str()) {
                return Err("snapshot face id must be non-empty and unique".into());
            }
            if f.vertices.iter().any(|&vi| vi >= o.vertices.len()) {
                return Err("invalid face vertex index in snapshot".into());
            }
            if f.vertices[0] == f.vertices[1]
                || f.vertices[1] == f.vertices[2]
                || f.vertices[0] == f.vertices[2]
            {
                return Err("degenerate face with repeated vertex index in snapshot".into());
            }
        }
    }
    Ok(())
}

fn signed_plane_distance(p: V, tri: Tri) -> f64 {
    let n = cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]));
    let l = len(n);
    if l == 0.0 {
        0.0
    } else {
        dot(sub(p, tri[0]), n) / l
    }
}

/// Static read-only vertex-face contact query.
pub fn query_static_vf(vertex: V, face: Tri, tolerance_m: f64) -> Result<ContactResult, String> {
    if !tolerance_m.is_finite() || tolerance_m <= 0.0 {
        return Err("tolerance_m must be finite and positive".into());
    }
    if !finite(vertex) {
        return Err("non-finite vertex coordinate".into());
    }
    validate_tri(face, tolerance_m)?;

    let d = point_tri(vertex, face);
    let uncertainty = tolerance_m * 1e-3;
    let plane_d = signed_plane_distance(vertex, face).abs();

    let kind = if d > tolerance_m {
        ContactKind::Separated
    } else if plane_d <= uncertainty && d <= uncertainty {
        ContactKind::CoplanarOverlap
    } else if d <= tolerance_m {
        ContactKind::Touching
    } else {
        ContactKind::Uncertain
    };

    let intervals = if kind == ContactKind::Separated {
        vec![]
    } else {
        vec![ContactInterval {
            t_enter: 0.0,
            t_exit: 0.0,
        }]
    };

    Ok(ContactResult {
        kind,
        intervals,
        separation_reentry: false,
        min_distance_m: d,
        uncertainty_m: uncertainty,
        eval_count: 1,
    })
}

/// Static read-only edge-edge contact query.
pub fn query_static_ee(a: [V; 2], b: [V; 2], tolerance_m: f64) -> Result<ContactResult, String> {
    if !tolerance_m.is_finite() || tolerance_m <= 0.0 {
        return Err("tolerance_m must be finite and positive".into());
    }
    validate_edge(a, tolerance_m)?;
    validate_edge(b, tolerance_m)?;

    let d = edge_distance(a, b);
    let uncertainty = tolerance_m * 1e-3;

    let ua = sub(a[1], a[0]);
    let ub = sub(b[1], b[0]);
    let parallel = len(cross(ua, ub)) <= (len(ua) * len(ub)) * 1e-8;

    let kind = if d > tolerance_m {
        ContactKind::Separated
    } else if parallel && d <= uncertainty {
        ContactKind::CoplanarOverlap
    } else if d <= tolerance_m {
        ContactKind::Touching
    } else {
        ContactKind::Uncertain
    };

    let intervals = if kind == ContactKind::Separated {
        vec![]
    } else {
        vec![ContactInterval {
            t_enter: 0.0,
            t_exit: 0.0,
        }]
    };

    Ok(ContactResult {
        kind,
        intervals,
        separation_reentry: false,
        min_distance_m: d,
        uncertainty_m: uncertainty,
        eval_count: 1,
    })
}

fn collect_conservative_intervals<F>(
    lipschitz: f64,
    config: &SweptConfig,
    dist_fn: F,
) -> Result<(Vec<ContactInterval>, f64, usize), String>
where
    F: Fn(f64) -> f64,
{
    let eps = config.tolerance_m;
    let res = config.time_resolution;
    let mut stack = vec![(0.0_f64, 1.0_f64)];
    let mut raw = Vec::new();
    let mut min_d = f64::INFINITY;
    let mut evals = 0usize;

    while let Some((t0, t1)) = stack.pop() {
        evals += 1;
        if evals > config.max_evals {
            return Err("swept contact query exceeded max_evals work limit".into());
        }
        let tm = 0.5 * (t0 + t1);
        let dm = dist_fn(tm);
        if dm < min_d {
            min_d = dm;
        }
        let half_dt = 0.5 * (t1 - t0);
        let lower_bound = dm - lipschitz * half_dt;
        let fp_margin = eps * 1e-12;
        if lower_bound > eps + fp_margin {
            // Guaranteed strictly separated on the entire [t0, t1] interval.
            continue;
        }
        if t1 - t0 <= res {
            // Leaf interval: conservatively include if endpoints or midpoint could be within eps.
            let d0 = dist_fn(t0);
            let d1 = dist_fn(t1);
            min_d = min_d.min(d0).min(d1);
            if d0 <= eps || dm <= eps || d1 <= eps || lower_bound <= eps {
                raw.push(ContactInterval {
                    t_enter: t0,
                    t_exit: t1,
                });
            }
        } else {
            // Push right then left so left intervals are explored first.
            stack.push((tm, t1));
            stack.push((t0, tm));
        }
    }

    raw.sort_by(|a, b| a.t_enter.total_cmp(&b.t_enter));
    let mut merged: Vec<ContactInterval> = Vec::new();
    for iv in raw {
        if let Some(last) = merged.last_mut() {
            if iv.t_enter <= last.t_exit + res * 0.5 {
                last.t_exit = last.t_exit.max(iv.t_exit);
                continue;
            }
        }
        merged.push(iv);
    }

    Ok((merged, min_d, evals))
}

#[allow(clippy::too_many_arguments)]
fn classify_swept(
    intervals: Vec<ContactInterval>,
    d0: f64,
    d1: f64,
    min_d: f64,
    eps: f64,
    crossed_plane: bool,
    coplanar: bool,
    eval_count: usize,
) -> ContactResult {
    let uncertainty = eps * 1e-3;
    let separation_reentry = intervals.len() > 1;

    let kind = if intervals.is_empty() {
        ContactKind::Separated
    } else if d0 <= eps {
        ContactKind::InitialOverlap
    } else if coplanar && min_d <= uncertainty {
        ContactKind::CoplanarOverlap
    } else if crossed_plane && d0 > eps && d1 > eps {
        ContactKind::Crossing
    } else if min_d <= eps {
        ContactKind::Touching
    } else {
        ContactKind::Uncertain
    };

    ContactResult {
        kind,
        intervals,
        separation_reentry,
        min_distance_m: min_d,
        uncertainty_m: uncertainty,
        eval_count,
    }
}

fn point_in_tri_barycentric(p: V, [a, b, c]: Tri, tol: f64) -> bool {
    let u = sub(b, a);
    let v = sub(c, a);
    let n = cross(u, v);
    let n2 = dot(n, n);
    if n2 == 0.0 {
        return false;
    }
    let q = sub(sub(p, a), mul(n, dot(sub(p, a), n) / n2));
    let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
    let den = uu * vv - uv * uv;
    if den <= 0.0 {
        return false;
    }
    let s = (dot(q, u) * vv - dot(q, v) * uv) / den;
    let t = (dot(q, v) * uu - dot(q, u) * uv) / den;
    s >= -tol && t >= -tol && s + t <= 1.0 + tol
}

fn verify_vf_interval_crossing(
    v0: V,
    v1: V,
    f0: Tri,
    f1: Tri,
    intervals: &[ContactInterval],
    uncertainty: f64,
) -> bool {
    for iv in intervals {
        let fe = lerp_tri(f0, f1, iv.t_enter);
        let fx = lerp_tri(f0, f1, iv.t_exit);
        let ne = cross(sub(fe[1], fe[0]), sub(fe[2], fe[0]));
        let nx = cross(sub(fx[1], fx[0]), sub(fx[2], fx[0]));
        // Require consistent face normal orientation across the interval.
        if dot(ne, nx) <= 0.0 {
            continue;
        }
        let s_enter = signed_plane_distance(lerp_v(v0, v1, iv.t_enter), fe);
        let s_exit = signed_plane_distance(lerp_v(v0, v1, iv.t_exit), fx);
        if (s_enter > 0.0 && s_exit < 0.0) || (s_enter < 0.0 && s_exit > 0.0) {
            // Bisect inside the contact interval to verify the crossing lies on the finite triangle.
            let mut lo = iv.t_enter;
            let mut hi = iv.t_exit;
            let mut s_lo = s_enter;
            for _ in 0..32 {
                let mid = 0.5 * (lo + hi);
                let s_mid = signed_plane_distance(lerp_v(v0, v1, mid), lerp_tri(f0, f1, mid));
                if (s_lo > 0.0 && s_mid > 0.0) || (s_lo < 0.0 && s_mid < 0.0) {
                    lo = mid;
                    s_lo = s_mid;
                } else {
                    hi = mid;
                }
            }
            let tm = 0.5 * (lo + hi);
            let pm = lerp_v(v0, v1, tm);
            let fm = lerp_tri(f0, f1, tm);
            if point_in_tri_barycentric(pm, fm, 1e-6) && point_tri(pm, fm) <= uncertainty.max(1e-6)
            {
                return true;
            }
        }
    }
    false
}

/// Conservative swept vertex-face contact query for linear motion over `t in [0, 1]`.
pub fn query_swept_vf(
    v0: V,
    v1: V,
    f0: Tri,
    f1: Tri,
    config: &SweptConfig,
) -> Result<ContactResult, String> {
    config.validate()?;
    if !finite(v0) || !finite(v1) {
        return Err("non-finite vertex coordinate".into());
    }
    validate_tri(f0, config.tolerance_m)?;
    validate_tri(f1, config.tolerance_m)?;

    let dv = len(sub(v1, v0));
    let df = (0..3)
        .map(|i| len(sub(f1[i], f0[i])))
        .fold(0.0_f64, f64::max);
    let lipschitz = dv + df;

    let dist_fn = |t: f64| point_tri(lerp_v(v0, v1, t), lerp_tri(f0, f1, t));
    let (intervals, mut min_d, evals) = collect_conservative_intervals(lipschitz, config, dist_fn)?;

    let d0 = dist_fn(0.0);
    let d1 = dist_fn(1.0);
    min_d = min_d.min(d0).min(d1);

    let uncertainty = config.tolerance_m * 1e-3;
    let s0 = signed_plane_distance(v0, f0);
    let sm = signed_plane_distance(lerp_v(v0, v1, 0.5), lerp_tri(f0, f1, 0.5));
    let s1 = signed_plane_distance(v1, f1);
    let coplanar = s0.abs() <= uncertainty
        && sm.abs() <= uncertainty
        && s1.abs() <= uncertainty
        && min_d <= config.tolerance_m;
    let crossed_plane = verify_vf_interval_crossing(v0, v1, f0, f1, &intervals, uncertainty);

    Ok(classify_swept(
        intervals,
        d0,
        d1,
        min_d,
        config.tolerance_m,
        crossed_plane,
        coplanar,
        evals + 2,
    ))
}

fn ee_triple_product(a: [V; 2], b: [V; 2]) -> (f64, V) {
    let n = cross(sub(a[1], a[0]), sub(b[1], b[0]));
    (dot(sub(b[0], a[0]), n), n)
}

fn verify_ee_interval_crossing(
    a0: [V; 2],
    a1: [V; 2],
    b0: [V; 2],
    b1: [V; 2],
    intervals: &[ContactInterval],
    uncertainty: f64,
) -> bool {
    for iv in intervals {
        let ae = [
            lerp_v(a0[0], a1[0], iv.t_enter),
            lerp_v(a0[1], a1[1], iv.t_enter),
        ];
        let be = [
            lerp_v(b0[0], b1[0], iv.t_enter),
            lerp_v(b0[1], b1[1], iv.t_enter),
        ];
        let ax = [
            lerp_v(a0[0], a1[0], iv.t_exit),
            lerp_v(a0[1], a1[1], iv.t_exit),
        ];
        let bx = [
            lerp_v(b0[0], b1[0], iv.t_exit),
            lerp_v(b0[1], b1[1], iv.t_exit),
        ];
        let (ve, ne) = ee_triple_product(ae, be);
        let (vx, nx) = ee_triple_product(ax, bx);
        // Require consistent orientation so rotating skew segments do not trigger false crossings.
        if dot(ne, nx) <= 0.0 {
            continue;
        }
        if (ve > 0.0 && vx < 0.0) || (ve < 0.0 && vx > 0.0) {
            let mut lo = iv.t_enter;
            let mut hi = iv.t_exit;
            let mut v_lo = ve;
            for _ in 0..32 {
                let mid = 0.5 * (lo + hi);
                let am = [lerp_v(a0[0], a1[0], mid), lerp_v(a0[1], a1[1], mid)];
                let bm = [lerp_v(b0[0], b1[0], mid), lerp_v(b0[1], b1[1], mid)];
                let (vm, _) = ee_triple_product(am, bm);
                if (v_lo > 0.0 && vm > 0.0) || (v_lo < 0.0 && vm < 0.0) {
                    lo = mid;
                    v_lo = vm;
                } else {
                    hi = mid;
                }
            }
            let tm = 0.5 * (lo + hi);
            let am = [lerp_v(a0[0], a1[0], tm), lerp_v(a0[1], a1[1], tm)];
            let bm = [lerp_v(b0[0], b1[0], tm), lerp_v(b0[1], b1[1], tm)];
            if edge_distance(am, bm) <= uncertainty.max(1e-6) {
                return true;
            }
        }
    }
    false
}

/// Conservative swept edge-edge contact query for linear motion over `t in [0, 1]`.
pub fn query_swept_ee(
    a0: [V; 2],
    a1: [V; 2],
    b0: [V; 2],
    b1: [V; 2],
    config: &SweptConfig,
) -> Result<ContactResult, String> {
    config.validate()?;
    validate_edge(a0, config.tolerance_m)?;
    validate_edge(a1, config.tolerance_m)?;
    validate_edge(b0, config.tolerance_m)?;
    validate_edge(b1, config.tolerance_m)?;

    let da = len(sub(a1[0], a0[0])).max(len(sub(a1[1], a0[1])));
    let db = len(sub(b1[0], b0[0])).max(len(sub(b1[1], b0[1])));
    let lipschitz = da + db;

    let dist_fn = |t: f64| {
        let a = [lerp_v(a0[0], a1[0], t), lerp_v(a0[1], a1[1], t)];
        let b = [lerp_v(b0[0], b1[0], t), lerp_v(b0[1], b1[1], t)];
        edge_distance(a, b)
    };
    let (intervals, mut min_d, evals) = collect_conservative_intervals(lipschitz, config, dist_fn)?;

    let d0 = dist_fn(0.0);
    let d1 = dist_fn(1.0);
    min_d = min_d.min(d0).min(d1);

    let uncertainty = config.tolerance_m * 1e-3;
    let is_parallel = |a: [V; 2], b: [V; 2]| {
        let ua = sub(a[1], a[0]);
        let ub = sub(b[1], b[0]);
        len(cross(ua, ub)) <= (len(ua) * len(ub)) * 1e-8
    };
    let am = [lerp_v(a0[0], a1[0], 0.5), lerp_v(a0[1], a1[1], 0.5)];
    let bm = [lerp_v(b0[0], b1[0], 0.5), lerp_v(b0[1], b1[1], 0.5)];
    let parallel = is_parallel(a0, b0) && is_parallel(am, bm) && is_parallel(a1, b1);
    let crossed = verify_ee_interval_crossing(a0, a1, b0, b1, &intervals, uncertainty);

    Ok(classify_swept(
        intervals,
        d0,
        d1,
        min_d,
        config.tolerance_m,
        crossed,
        parallel && min_d <= config.tolerance_m,
        evals + 2,
    ))
}

fn swept_tri_aabb(t0: Tri, t1: Tri) -> Aabb {
    let mut lo = t0[0];
    let mut hi = t0[0];
    for p in t0.into_iter().chain(t1) {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Aabb { min: lo, max: hi }
}

/// Host-neutral swept contact query across two `Snapshot`s sharing the same topology revision and unit.
pub fn query_mesh_contacts(
    start: &Snapshot,
    end: &Snapshot,
    config: &SweptConfig,
) -> Result<ContactReport, String> {
    config.validate()?;
    validate_snapshot(start)?;
    validate_snapshot(end)?;
    if start.revision != end.revision {
        return Err("start and end snapshots must share the same topology revision".into());
    }
    if start.unit.scale() != end.unit.scale() {
        return Err("start and end snapshots must share the same unit".into());
    }
    if start.objects.len() != end.objects.len() {
        return Err("start and end snapshots must have the same object count".into());
    }

    let scale = start.unit.scale();
    struct FaceEntry {
        obj_idx: usize,
        obj_id: String,
        face_id: String,
        v_ids: [String; 3],
        v_indices: [usize; 3],
        t0: Tri,
        t1: Tri,
    }

    let mut faces = Vec::new();
    for (oi, (oa, ob)) in start.objects.iter().zip(&end.objects).enumerate() {
        if oa.id != ob.id
            || oa.vertices.len() != ob.vertices.len()
            || oa.faces.len() != ob.faces.len()
        {
            return Err("snapshot object topology mismatch between start and end".into());
        }
        for (va, vb) in oa.vertices.iter().zip(&ob.vertices) {
            if va.id != vb.id {
                return Err("snapshot vertex id mismatch between start and end".into());
            }
        }
        for (fa, fb) in oa.faces.iter().zip(&ob.faces) {
            if fa.id != fb.id || fa.vertices != fb.vertices {
                return Err("snapshot face topology mismatch between start and end".into());
            }
            let t0 = fa.vertices.map(|v| mul(oa.vertices[v].position, scale));
            let t1 = fb.vertices.map(|v| mul(ob.vertices[v].position, scale));
            validate_tri(t0, config.tolerance_m)?;
            validate_tri(t1, config.tolerance_m)?;
            let v_ids = fa.vertices.map(|v| oa.vertices[v].id.clone());
            faces.push(FaceEntry {
                obj_idx: oi,
                obj_id: oa.id.clone(),
                face_id: fa.id.clone(),
                v_ids,
                v_indices: fa.vertices,
                t0,
                t1,
            });
        }
    }

    let boxes: Vec<Aabb> = faces.iter().map(|f| swept_tri_aabb(f.t0, f.t1)).collect();
    let candidates = sweep_pairs(&boxes, config.tolerance_m)?;

    let mut findings = Vec::new();
    let mut total_findings = 0usize;
    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut expected_adjacency_count = 0usize;

    for (i, j) in candidates.pairs {
        let fa = &faces[i];
        let fb = &faces[j];
        let same_obj = fa.obj_idx == fb.obj_idx;

        let shared_verts: BTreeSet<usize> = if same_obj {
            fa.v_indices
                .iter()
                .copied()
                .filter(|v| fb.v_indices.contains(v))
                .collect()
        } else {
            BTreeSet::new()
        };

        // Vertex-face checks: vertices of fa against fb
        for k in 0..3 {
            if shared_verts.contains(&fa.v_indices[k]) {
                expected_adjacency_count += 1;
                continue;
            }
            pairs_checked += 1;
            let res = query_swept_vf(fa.t0[k], fa.t1[k], fb.t0, fb.t1, config)?;
            if res.kind != ContactKind::Separated {
                total_findings += 1;
                if findings.len() < config.max_findings {
                    findings.push(ContactFinding {
                        primitive: "vertex_face".into(),
                        kind: res.kind,
                        object_a: fa.obj_id.clone(),
                        ids_a: vec![fa.v_ids[k].clone()],
                        object_b: fb.obj_id.clone(),
                        ids_b: vec![fb.face_id.clone()],
                        intervals: res.intervals,
                        separation_reentry: res.separation_reentry,
                        min_distance_m: res.min_distance_m,
                        uncertainty_m: res.uncertainty_m,
                    });
                } else {
                    truncated = true;
                }
            }
        }

        // Vertex-face checks: vertices of fb against fa
        for k in 0..3 {
            if shared_verts.contains(&fb.v_indices[k]) {
                expected_adjacency_count += 1;
                continue;
            }
            pairs_checked += 1;
            let res = query_swept_vf(fb.t0[k], fb.t1[k], fa.t0, fa.t1, config)?;
            if res.kind != ContactKind::Separated {
                total_findings += 1;
                if findings.len() < config.max_findings {
                    findings.push(ContactFinding {
                        primitive: "vertex_face".into(),
                        kind: res.kind,
                        object_a: fb.obj_id.clone(),
                        ids_a: vec![fb.v_ids[k].clone()],
                        object_b: fa.obj_id.clone(),
                        ids_b: vec![fa.face_id.clone()],
                        intervals: res.intervals,
                        separation_reentry: res.separation_reentry,
                        min_distance_m: res.min_distance_m,
                        uncertainty_m: res.uncertainty_m,
                    });
                } else {
                    truncated = true;
                }
            }
        }

        // Edge-edge checks between fa and fb
        for ea in 0..3 {
            let ea_next = (ea + 1) % 3;
            let a_i0 = fa.v_indices[ea];
            let a_i1 = fa.v_indices[ea_next];
            for eb in 0..3 {
                let eb_next = (eb + 1) % 3;
                let b_i0 = fb.v_indices[eb];
                let b_i1 = fb.v_indices[eb_next];
                if same_obj && (a_i0 == b_i0 || a_i0 == b_i1 || a_i1 == b_i0 || a_i1 == b_i1) {
                    expected_adjacency_count += 1;
                    continue;
                }
                pairs_checked += 1;
                let res = query_swept_ee(
                    [fa.t0[ea], fa.t0[ea_next]],
                    [fa.t1[ea], fa.t1[ea_next]],
                    [fb.t0[eb], fb.t0[eb_next]],
                    [fb.t1[eb], fb.t1[eb_next]],
                    config,
                )?;
                if res.kind != ContactKind::Separated {
                    total_findings += 1;
                    if findings.len() < config.max_findings {
                        findings.push(ContactFinding {
                            primitive: "edge_edge".into(),
                            kind: res.kind,
                            object_a: fa.obj_id.clone(),
                            ids_a: vec![fa.v_ids[ea].clone(), fa.v_ids[ea_next].clone()],
                            object_b: fb.obj_id.clone(),
                            ids_b: vec![fb.v_ids[eb].clone(), fb.v_ids[eb_next].clone()],
                            intervals: res.intervals,
                            separation_reentry: res.separation_reentry,
                            min_distance_m: res.min_distance_m,
                            uncertainty_m: res.uncertainty_m,
                        });
                    } else {
                        truncated = true;
                    }
                }
            }
        }
    }

    Ok(ContactReport {
        revision: start.revision.clone(),
        unit: start.unit,
        tolerance_m: config.tolerance_m,
        pairs_checked,
        expected_adjacency_count,
        total_findings,
        truncated,
        findings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CoordinateSpace, Face, Object, Unit, Vertex};

    fn make_cfg() -> SweptConfig {
        SweptConfig {
            tolerance_m: 1e-3,
            time_resolution: 1e-3,
            max_evals: 8192,
            max_findings: 100,
        }
    }

    fn unit_tri_z0() -> Tri {
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
    }

    #[test]
    fn swept_vf_clean_crossing_matches_analytic() {
        let cfg = make_cfg();
        let tri = unit_tri_z0();
        let res = query_swept_vf([0.5, 0.5, 1.0], [0.5, 0.5, -1.0], tri, tri, &cfg).unwrap();
        assert_eq!(res.kind, ContactKind::Crossing);
        assert!(!res.intervals.is_empty());
        let iv = res.intervals[0];
        // Analytic crossing time is t = 0.5
        assert!(iv.t_enter <= 0.5 && iv.t_exit >= 0.5, "got {:?}", iv);
        assert!(res.min_distance_m <= cfg.tolerance_m);
    }

    #[test]
    fn swept_vf_near_miss_is_separated() {
        let cfg = make_cfg();
        let tri = unit_tri_z0();
        let res = query_swept_vf([0.5, 0.5, 0.01], [0.5, 0.5, 0.02], tri, tri, &cfg).unwrap();
        assert_eq!(res.kind, ContactKind::Separated);
        assert!(res.intervals.is_empty());
        assert!((res.min_distance_m - 0.01).abs() < 1e-6);
    }

    #[test]
    fn swept_vf_grazing_detected() {
        let cfg = make_cfg();
        // Face starts at z=0.005, vertex starts separated at z=0.01 and moves laterally to z=-0.01?
        // To test true grazing (Touching, not InitialOverlap or Crossing), move the vertex from
        // z=0.01 to z=0.0005 (ends inside tolerance, never crosses plane).
        let tri = unit_tri_z0();
        let res = query_swept_vf([0.5, 0.5, 0.01], [0.5, 0.5, 0.0005], tri, tri, &cfg).unwrap();
        assert_eq!(res.kind, ContactKind::Touching);
        assert!(!res.intervals.is_empty());
    }

    #[test]
    fn swept_vf_outside_edge_not_crossing() {
        let cfg = make_cfg();
        let tri = unit_tri_z0();
        // Passes from z=+1 to z=-1 just outside the x=0 edge (distance 0.0005 <= tolerance_m).
        let res =
            query_swept_vf([-0.0005, 0.5, 1.0], [-0.0005, 0.5, -1.0], tri, tri, &cfg).unwrap();
        assert_ne!(res.kind, ContactKind::Crossing);
        assert_eq!(res.kind, ContactKind::Touching);
    }

    #[test]
    fn swept_ee_parallel_to_crossing_not_coplanar() {
        let cfg = make_cfg();
        // Edge A starts parallel to edge B at z=0 and rotates to cross it.
        let a0 = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let a1 = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let b = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let res = query_swept_ee(a0, a1, b, b, &cfg).unwrap();
        assert_ne!(res.kind, ContactKind::CoplanarOverlap);
    }

    #[test]
    fn swept_ee_skew_near_miss_not_crossing() {
        let cfg = make_cfg();
        let a0 = [[-1.0, 0.0, 0.05], [1.0, 0.0, 0.05]];
        let a1 = [[-1.0, 0.0, 0.05], [1.0, 0.0, 0.05]];
        let b = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let res = query_swept_ee(a0, a1, b, b, &cfg).unwrap();
        assert_eq!(res.kind, ContactKind::Separated);
    }

    #[test]
    fn static_ee_classifications() {
        let a = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let b_collinear = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let b_touch = [[0.0, -1.0, 0.0005], [0.0, 1.0, 0.0005]];
        let b_sep = [[0.0, -1.0, 0.1], [0.0, 1.0, 0.1]];

        assert_eq!(
            query_static_ee(a, b_collinear, 1e-3).unwrap().kind,
            ContactKind::CoplanarOverlap
        );
        assert_eq!(
            query_static_ee(a, b_touch, 1e-3).unwrap().kind,
            ContactKind::Touching
        );
        assert_eq!(
            query_static_ee(a, b_sep, 1e-3).unwrap().kind,
            ContactKind::Separated
        );
    }

    #[test]
    fn validate_edge_large_tolerance_accepts_unit_edge() {
        let cfg = SweptConfig {
            tolerance_m: 2.0,
            time_resolution: 1e-2,
            max_evals: 2048,
            max_findings: 10,
        };
        let a = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let b = [[0.0, 10.0, 0.0], [1.0, 10.0, 0.0]];
        let res = query_swept_ee(a, a, b, b, &cfg).unwrap();
        assert_eq!(res.kind, ContactKind::Separated);
    }

    #[test]
    fn swept_max_evals_errors_explicitly() {
        let cfg = SweptConfig {
            tolerance_m: 1e-3,
            time_resolution: 1e-6,
            max_evals: 4,
            max_findings: 10,
        };
        let tri = unit_tri_z0();
        let err = query_swept_vf([0.5, 0.5, 1.0], [0.5, 0.5, -1.0], tri, tri, &cfg).unwrap_err();
        assert!(err.contains("max_evals"));
    }

    #[test]
    fn static_vf_coplanar_overlap_and_near_miss() {
        let tri = unit_tri_z0();
        let coplanar = query_static_vf([0.5, 0.5, 0.0], tri, 1e-3).unwrap();
        assert_eq!(coplanar.kind, ContactKind::CoplanarOverlap);

        let near = query_static_vf([0.5, 0.5, 0.05], tri, 1e-3).unwrap();
        assert_eq!(near.kind, ContactKind::Separated);
    }

    #[test]
    fn swept_ee_crossing_and_near_miss() {
        let cfg = make_cfg();
        let a0 = [[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]];
        let a1 = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0]];
        let b = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];

        let cross = query_swept_ee(a0, a1, b, b, &cfg).unwrap();
        assert_eq!(cross.kind, ContactKind::Crossing);
        let iv = cross.intervals[0];
        assert!(iv.t_enter <= 0.5 && iv.t_exit >= 0.5, "got {:?}", iv);

        let miss = query_swept_ee(
            [[-1.0, 0.0, 0.1], [1.0, 0.0, 0.1]],
            [[-1.0, 0.0, 0.2], [1.0, 0.0, 0.2]],
            b,
            b,
            &cfg,
        )
        .unwrap();
        assert_eq!(miss.kind, ContactKind::Separated);
    }

    #[test]
    fn swept_vf_degenerate_errors_explicitly() {
        let cfg = make_cfg();
        let degen = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(query_swept_vf([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], degen, degen, &cfg).is_err());
        assert!(query_swept_ee(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &cfg
        )
        .is_err());
    }

    #[test]
    fn mesh_contacts_self_contact_and_unit_scaling() {
        let make_snap = |z_top: f64, unit: Unit, scale_pos: f64| Snapshot {
            schema_version: 1,
            coordinate_space: CoordinateSpace::World,
            checks: vec![crate::Check::StaticContact],
            revision: "rev-1".into(),
            unit,
            tolerance_m: 1e-3,
            objects: vec![Object {
                id: "cloth".into(),
                transform_determinant: 1.0,
                vertices: vec![
                    Vertex {
                        id: "v0".into(),
                        position: [0.0, 0.0, 0.0],
                    },
                    Vertex {
                        id: "v1".into(),
                        position: [2.0 * scale_pos, 0.0, 0.0],
                    },
                    Vertex {
                        id: "v2".into(),
                        position: [0.0, 2.0 * scale_pos, 0.0],
                    },
                    Vertex {
                        id: "v3".into(),
                        position: [0.2 * scale_pos, 0.2 * scale_pos, z_top * scale_pos],
                    },
                    Vertex {
                        id: "v4".into(),
                        position: [0.8 * scale_pos, 0.2 * scale_pos, z_top * scale_pos],
                    },
                    Vertex {
                        id: "v5".into(),
                        position: [0.2 * scale_pos, 0.8 * scale_pos, z_top * scale_pos],
                    },
                ],
                faces: vec![
                    Face {
                        id: "f0".into(),
                        component_id: Some("sheet".into()),
                        vertices: [0, 1, 2],
                        corner_normals: None,
                    },
                    Face {
                        id: "f1".into(),
                        component_id: Some("sheet".into()),
                        vertices: [3, 4, 5],
                        corner_normals: None,
                    },
                ],
            }],
        };

        let start = make_snap(0.5, Unit::Meters, 1.0);
        let end = make_snap(-0.5, Unit::Meters, 1.0);
        let cfg = make_cfg();
        let report_m = query_mesh_contacts(&start, &end, &cfg).unwrap();
        assert_eq!(report_m.revision, "rev-1");
        assert!(report_m.total_findings > 0);
        assert!(report_m
            .findings
            .iter()
            .any(|f| f.kind == ContactKind::Crossing));

        let start_cm = make_snap(0.5, Unit::Centimeters, 100.0);
        let end_cm = make_snap(-0.5, Unit::Centimeters, 100.0);
        let report_cm = query_mesh_contacts(&start_cm, &end_cm, &cfg).unwrap();
        assert_eq!(report_cm.unit.scale(), Unit::Centimeters.scale());
        assert_eq!(report_cm.total_findings, report_m.total_findings);

        // Truncation check
        let mut trunc_cfg = cfg;
        trunc_cfg.max_findings = 1;
        let report_trunc = query_mesh_contacts(&start, &end, &trunc_cfg).unwrap();
        assert!(report_trunc.truncated);
        assert_eq!(report_trunc.findings.len(), 1);
    }

    #[test]
    fn mesh_contacts_validates_contract_and_vertex_ids() {
        let base_obj = |v0_id: &str, v1_id: &str, det: f64| Object {
            id: "o0".into(),
            transform_determinant: det,
            vertices: vec![
                Vertex {
                    id: v0_id.into(),
                    position: [0.0, 0.0, 0.0],
                },
                Vertex {
                    id: v1_id.into(),
                    position: [1.0, 0.0, 0.0],
                },
                Vertex {
                    id: "v2".into(),
                    position: [0.0, 1.0, 0.0],
                },
            ],
            faces: vec![Face {
                id: "f0".into(),
                component_id: None,
                vertices: [0, 1, 2],
                corner_normals: None,
            }],
        };
        let make_snap = |ver: u32, rev: &str, unit: Unit, obj: Object| Snapshot {
            schema_version: ver,
            coordinate_space: CoordinateSpace::World,
            checks: vec![crate::Check::StaticContact],
            revision: rev.into(),
            unit,
            tolerance_m: 1e-3,
            objects: vec![obj],
        };
        let cfg = make_cfg();
        let ok = make_snap(1, "r1", Unit::Meters, base_obj("v0", "v1", 1.0));

        assert!(query_mesh_contacts(
            &make_snap(2, "r1", Unit::Meters, base_obj("v0", "v1", 1.0)),
            &ok,
            &cfg
        )
        .is_err());
        assert!(query_mesh_contacts(
            &make_snap(1, "", Unit::Meters, base_obj("v0", "v1", 1.0)),
            &make_snap(1, "", Unit::Meters, base_obj("v0", "v1", 1.0)),
            &cfg
        )
        .is_err());
        assert!(query_mesh_contacts(
            &ok,
            &make_snap(1, "r2", Unit::Meters, base_obj("v0", "v1", 1.0)),
            &cfg
        )
        .is_err());
        assert!(query_mesh_contacts(
            &ok,
            &make_snap(1, "r1", Unit::Centimeters, base_obj("v0", "v1", 1.0)),
            &cfg
        )
        .is_err());
        assert!(query_mesh_contacts(
            &ok,
            &make_snap(1, "r1", Unit::Meters, base_obj("v0", "v1", 0.0)),
            &cfg
        )
        .is_err());
        assert!(query_mesh_contacts(
            &ok,
            &make_snap(1, "r1", Unit::Meters, base_obj("v1", "v0", 1.0)),
            &cfg
        )
        .is_err());
    }
}
