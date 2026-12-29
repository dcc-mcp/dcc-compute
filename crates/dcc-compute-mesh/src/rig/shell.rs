//! Conservative skeleton checks on a bounded, closed, genus-zero shell.
use super::{prepare, Joint, Prepared, Request, Row};
use crate::{
    contact,
    contact::{query_swept_vf, ContactInterval, ContactKind, SweptConfig},
    cross, dot, len, mul, near, point_tri, sub, Contact, Tri, Unit, V,
};
use serde::Serialize;
use std::f64::consts::PI;

const PARAMETER_RESOLUTION: f64 = 1. / 65536.;
const MAX_CANDIDATES: usize = 150_000;
const MAX_SWEEP_EVALS: usize = 2_000_000;
const WINDING_EPS: f64 = 1e-7;

#[derive(Debug, Serialize)]
pub struct Endpoint {
    pub joint_id: String,
    pub clearance_m: f64,
    pub winding: Option<f64>,
    pub status: &'static str,
}

#[derive(Debug, Serialize)]
pub struct Bone {
    pub parent_id: String,
    pub joint_id: String,
    pub status: &'static str,
    pub blocking_face_id: Option<String>,
    pub contact: Option<ContactKind>,
    pub interval: Option<ContactInterval>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub tolerance_m: f64,
    pub iterations: usize,
    pub joints: Vec<Joint>,
    pub status: &'static str,
    pub blocking_faces: Option<[String; 2]>,
    pub candidate_pairs: usize,
    pub sweep_evaluations: usize,
    pub parameter_resolution: f64,
    pub endpoints: Vec<Endpoint>,
    pub bones: Vec<Bone>,
    pub weights: Vec<Row>,
    pub max_last_delta: Option<f64>,
}

struct Patch<'a> {
    id: &'a str,
    indices: [usize; 3],
    triangle: Tri,
}

fn validate_shell(patches: &[Patch<'_>], setup: &Prepared, r: &mut Report) -> bool {
    for (i, left) in patches.iter().enumerate() {
        for right in &patches[i + 1..] {
            if !near(left.triangle, right.triangle, r.tolerance_m) {
                continue;
            }
            r.candidate_pairs += 1;
            if r.candidate_pairs > MAX_CANDIDATES {
                r.status = "unsupported_pair_budget";
                return false;
            }
            let shared: Vec<_> = left
                .indices
                .iter()
                .filter(|v| right.indices.contains(v))
                .map(|&v| setup.mesh.points[v])
                .collect();
            let kind = contact(left.triangle, right.triangle, &shared, r.tolerance_m);
            if !matches!(kind, Contact::Separated | Contact::ExpectedAdjacency) {
                r.blocking_faces = Some([left.id.into(), right.id.into()]);
                r.status = "unsupported_self_contact_or_uncertainty";
                return false;
            }
        }
    }
    true
}

// Sum the oriented solid angles with compensation. Either consistent global
// winding is accepted. An ill-conditioned angular evaluation stays unresolved.
fn winding(p: V, patches: &[Patch<'_>]) -> Option<f64> {
    let (mut sum, mut correction) = (0., 0.);
    for patch in patches {
        let [a, b, c] = patch.triangle.map(|v| {
            let u = sub(v, p);
            mul(u, 1. / len(u))
        });
        let numerator = dot(a, cross(b, c));
        let denominator = 1. + dot(a, b) + dot(b, c) + dot(c, a);
        if numerator.hypot(denominator) <= 1e-14 {
            return None;
        }
        let term = 2. * numerator.atan2(denominator) - correction;
        let next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    let number = sum / (4. * PI);
    number.is_finite().then_some(number)
}

fn endpoint(joint_id: &str, p: V, patches: &[Patch<'_>], tolerance: f64) -> Endpoint {
    let clearance_m = patches
        .iter()
        .map(|f| point_tri(p, f.triangle))
        .fold(f64::INFINITY, f64::min);
    let winding = if clearance_m > tolerance {
        winding(p, patches)
    } else {
        None
    };
    let status = match winding {
        _ if clearance_m <= tolerance => "boundary",
        Some(w) if (w.abs() - 1.).abs() <= WINDING_EPS => "inside",
        Some(w) if w.abs() <= WINDING_EPS => "outside",
        _ => "uncertain",
    };
    Endpoint {
        joint_id: joint_id.into(),
        clearance_m,
        winding,
        status,
    }
}

fn segment(
    i: usize,
    j: usize,
    points: &[V],
    patches: &[Patch<'_>],
    r: &mut Report,
) -> Result<Bone, String> {
    let (a, b) = (points[j], points[i]);
    if len(sub(a, b)) <= r.tolerance_m {
        return Err("collapsed bone".into());
    }
    let mut bone = Bone {
        joint_id: r.joints[i].id.clone(),
        parent_id: r.joints[j].id.clone(),
        status: "endpoint_not_inside",
        blocking_face_id: None,
        contact: None,
        interval: None,
    };
    if r.endpoints[i].status != "inside" || r.endpoints[j].status != "inside" {
        return Ok(bone);
    }
    let options = SweptConfig {
        tolerance_m: r.tolerance_m,
        time_resolution: PARAMETER_RESOLUTION,
        max_evals: 4096,
        ..SweptConfig::default()
    };
    for patch in patches {
        let f = patch.triangle;
        if !near([a, b, b], f, r.tolerance_m) {
            continue;
        }
        if r.sweep_evaluations + options.max_evals + 2 > MAX_SWEEP_EVALS {
            bone.status = "sweep_budget";
            return Ok(bone);
        }
        let hit = query_swept_vf(a, b, f, f, &options)?;
        r.sweep_evaluations += hit.eval_count;
        if hit.kind != ContactKind::Separated || !hit.intervals.is_empty() {
            bone.blocking_face_id = Some(patch.id.into());
            bone.contact = Some(hit.kind);
            bone.interval = hit.intervals.first().copied();
            bone.status = "surface_contact_or_uncertainty";
            return Ok(bone);
        }
    }
    bone.status = "inside";
    Ok(bone)
}

/// A candidate segment is accepted only if both ends are inside and the
/// shared conservative swept query excludes the entire shell along the path.
pub fn bind_shell(input: Request) -> Result<Report, String> {
    let setup = prepare(&input)?;
    let mut r = Report {
        schema_version: 1,
        revision: input.revision.clone(),
        object_id: input.object.id.clone(),
        unit: input.unit,
        tolerance_m: input.tolerance_m,
        iterations: input.iterations,
        joints: input.joints.clone(),
        status: "uncertified",
        blocking_faces: None,
        candidate_pairs: 0,
        sweep_evaluations: 0,
        parameter_resolution: PARAMETER_RESOLUTION,
        endpoints: vec![],
        bones: vec![],
        weights: vec![],
        max_last_delta: None,
    };
    if let Some(status) = setup.unsupported(input.object.faces.len()) {
        r.status = status;
        return Ok(r);
    }
    let magnitude = setup
        .mesh
        .points
        .iter()
        .chain(&setup.joints)
        .flatten()
        .map(|v| v.abs())
        .fold(0., f64::max);
    if r.tolerance_m < 128. * f64::EPSILON * magnitude {
        r.status = "unsupported_precision";
        return Ok(r);
    }
    let mut patches: Vec<_> = input
        .object
        .faces
        .iter()
        .map(|face| Patch {
            id: &face.id,
            indices: face.vertices,
            triangle: face.vertices.map(|v| setup.mesh.points[v]),
        })
        .collect();
    patches.sort_unstable_by_key(|p| p.id);
    if !validate_shell(&patches, &setup, &mut r) {
        return Ok(r);
    }
    r.endpoints = setup
        .joints
        .iter()
        .zip(&r.joints)
        .map(|(&p, j)| endpoint(&j.id, p, &patches, r.tolerance_m))
        .collect();
    for (i, parent) in setup.parents.iter().enumerate() {
        if let Some(j) = *parent {
            let bone = segment(i, j, &setup.joints, &patches, &mut r)?;
            r.bones.push(bone);
        }
    }
    if r.bones.iter().any(|b| b.status != "inside") {
        r.status = "outside_contact_or_uncertain";
        return Ok(r);
    }
    let (rows, delta) = setup.weights(&input)?;
    r.status = "inside_closed_shell";
    r.weights = rows;
    r.max_last_delta = Some(delta);
    Ok(r)
}
