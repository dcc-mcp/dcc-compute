//! Validate one observed pose of an existing ordered linear blend skin.
//! No topology assumption and no mutation of an authored weight row.
use crate::{
    len,
    skinning::{blend, weights, Joint},
    sub,
    topology::id,
    Unit, Vertex, V,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::snapshot::{point_m, skeleton};
pub use super::snapshot::{JointPose, WeightedPoint};
pub use crate::skinning::Influence;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub pose_id: String,
    pub time_s: f64,
    pub tolerance_m: f64,
    pub joints: Vec<Joint>,
    pub posed_joints: Vec<JointPose>,
    pub vertices: Vec<WeightedPoint>,
    pub observed: Vec<Vertex>,
}

#[derive(Debug, Serialize)]
pub struct Residual {
    pub vertex_id: String,
    pub predicted_m: V,
    pub rest_error_m: f64,
    pub error_m: f64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub pose_id: String,
    pub time_s: f64,
    pub tolerance_m: f64,
    pub joint_ids: Vec<String>,
    pub max_weight_sum_error: f64,
    pub max_inverse_error_m: f64,
    pub max_rest_error_m: f64,
    pub rms_m: f64,
    pub p95_m: f64,
    pub max_m: f64,
    pub worst_vertex_id: String,
    pub outside_tolerance: usize,
    pub within_tolerance: bool,
    pub residuals: Vec<Residual>,
}

/// Audit the supplied IDs at one time in one shared world frame.
/// Malformed inputs are refused. A valid mismatch is a measured result.
pub fn verify_skin(mut r: Request) -> Result<Report, String> {
    let n = r.vertices.len();
    if r.schema_version != 1
        || ![&r.revision, &r.object_id, &r.pose_id]
            .into_iter()
            .all(|s| id(s))
        || !r.time_s.is_finite()
        || r.time_s < 0.
        || !(0.0..=1e6).contains(&r.tolerance_m)
        || !(1..=256).contains(&r.joints.len())
        || r.posed_joints.len() != r.joints.len()
        || !(1..=16_384).contains(&n)
        || r.observed.len() != n
    {
        return Err("invalid pose metadata, budget or readback count".into());
    }
    let scale = r.unit.scale();
    let sk = skeleton(&mut r.joints, r.posed_joints, scale)?;
    let mut observed = BTreeMap::new();
    for v in r.observed {
        if !id(&v.id) || observed.insert(v.id, point_m(v.position, scale)?).is_some() {
            return Err("invalid or duplicate readback vertex ID".into());
        }
    }
    r.vertices.sort_unstable_by(|a, b| a.id.cmp(&b.id));
    let mut max_weight_sum_error = 0.;
    let mut residuals = Vec::with_capacity(n);
    for v in r.vertices {
        let measured = observed
            .remove(&v.id)
            .ok_or("missing or repeated vertex ID")?;
        let row = weights(&v.influences, &sk.indices, &mut max_weight_sum_error)?;
        let p = point_m(v.position, scale)?;
        let rest = blend(&r.joints, &sk.bind, p, row.iter().copied());
        let predicted_m = blend(&r.joints, &sk.world, p, row);
        residuals.push(Residual {
            vertex_id: v.id,
            predicted_m,
            rest_error_m: len(sub(rest, p)),
            error_m: len(sub(predicted_m, measured)),
        });
    }
    let mut errors: Vec<_> = residuals.iter().map(|v| v.error_m).collect();
    let rms_m = (errors.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    errors.sort_unstable_by(f64::total_cmp);
    let max_m = errors[n - 1];
    let p95_m = errors[(n * 95).div_ceil(100) - 1];
    let worst = residuals
        .iter()
        .find(|v| v.error_m == max_m)
        .expect("nonempty finite errors");
    let max_rest_error_m = residuals.iter().map(|v| v.rest_error_m).fold(0., f64::max);
    let outside_tolerance = residuals
        .iter()
        .filter(|v| v.error_m.max(v.rest_error_m) > r.tolerance_m)
        .count();
    Ok(Report {
        schema_version: r.schema_version,
        revision: r.revision,
        unit: r.unit,
        object_id: r.object_id,
        pose_id: r.pose_id,
        time_s: r.time_s,
        tolerance_m: r.tolerance_m,
        joint_ids: r.joints.into_iter().map(|j| j.id).collect(),
        max_weight_sum_error,
        max_inverse_error_m: sk.inverse_error,
        max_rest_error_m,
        rms_m,
        p95_m,
        max_m,
        worst_vertex_id: worst.vertex_id.clone(),
        outside_tolerance,
        within_tolerance: outside_tolerance == 0,
        residuals,
    })
}
