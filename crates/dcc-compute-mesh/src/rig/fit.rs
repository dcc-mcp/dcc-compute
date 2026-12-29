//! Pose-assisted weight proposals for an explicit, fixed joint palette.
mod simplex;
use self::simplex::{Problem, Sample};
use super::snapshot::{point_m, skeleton};
pub use super::snapshot::{JointPose, WeightedPoint};
use crate::{
    skinning::{posed_point, weights, Influence, Joint, Transform},
    topology::id,
    Unit, Vertex, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub pose_id: String,
    pub time_s: f64,
    pub posed_joints: Vec<JointPose>,
    pub observed: Vec<Vertex>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub joints: Vec<Joint>,
    pub vertices: Vec<WeightedPoint>,
    pub training: Vec<Frame>,
    pub locked_vertex_ids: Vec<String>,
    pub regularization_m: f64,
    pub gap_tolerance_m2: f64,
}

#[derive(Debug, Serialize)]
pub struct Errors {
    pub rms_m: f64,
    pub max_m: f64,
    pub p95_m: f64,
}

#[derive(Debug, Serialize)]
pub struct Fit {
    pub vertex_id: String,
    pub status: &'static str,
    pub proposal: Option<Vec<Influence>>,
    pub gap_m2: Option<f64>,
    pub original: Errors,
    pub fitted: Errors,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub training: Vec<(String, f64)>,
    pub joint_ids: Vec<String>,
    pub regularization_m: f64,
    pub gap_tolerance_m2: f64,
    pub max_weight_sum_error: f64,
    pub locked: usize,
    pub unresolved: usize,
    pub original: Errors,
    pub fitted: Errors,
    pub rows: Vec<Fit>,
}

struct Pose {
    world: Vec<Transform>,
    targets: Vec<V>,
}

struct Setup {
    joints: Vec<Joint>,
    indices: BTreeMap<String, usize>,
    poses: Vec<Pose>,
    samples: Vec<(String, f64)>,
}

fn validate(r: &Request) -> Result<(), String> {
    let n = r.vertices.len();
    if r.schema_version != 1
        || !id(&r.revision)
        || !id(&r.object_id)
        || !(1..=256).contains(&r.joints.len())
        || !(1..=8192).contains(&n)
        || !(1..=64).contains(&r.training.len())
        || n * r.training.len() > 65536
        || r.locked_vertex_ids.len() > n
        || !(1e-6..=1e3).contains(&r.regularization_m)
        || !(1e-20..=1e3).contains(&r.gap_tolerance_m2)
    {
        return Err("invalid fit metadata, tolerances or sample budget".into());
    }
    let mut total = 0;
    for v in &r.vertices {
        let k = v.influences.len();
        if !(1..=8).contains(&k) || !id(&v.id) {
            return Err("invalid influence count or vertex ID".into());
        }
        total += ((1 << k) - 1) * k * k * r.training.len();
        if total > 8_000_000 {
            return Err("skin fit work budget exceeded".into());
        }
    }
    Ok(())
}

fn setup(
    frames: Vec<Frame>,
    joints: &[Joint],
    vertices: &[WeightedPoint],
    scale: f64,
) -> Result<Setup, String> {
    let mut result = Setup {
        joints: Vec::new(),
        indices: BTreeMap::new(),
        poses: Vec::new(),
        samples: Vec::new(),
    };
    let mut seen = BTreeSet::new();
    for mut frame in frames {
        if !id(&frame.pose_id)
            || !seen.insert(frame.pose_id.clone())
            || !frame.time_s.is_finite()
            || frame.time_s < 0.
            || frame.posed_joints.len() != joints.len()
            || frame.observed.len() != vertices.len()
        {
            return Err("invalid frame time, duplicate pose or incomplete observations".into());
        }
        let mut scaled = joints.to_vec();
        let sk = skeleton(&mut scaled, frame.posed_joints, scale)?;
        if result.joints.is_empty() {
            result.joints = scaled;
            result.indices = sk.indices;
        }
        frame.observed.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        let mut targets = Vec::with_capacity(vertices.len());
        for (measurement, v) in frame.observed.into_iter().zip(vertices) {
            if measurement.id != v.id {
                return Err("missing or repeated target vertex".into());
            }
            targets.push(point_m(measurement.position, scale)?);
        }
        result.samples.push((frame.pose_id, frame.time_s));
        result.poses.push(Pose {
            world: sk.world,
            targets,
        });
    }
    Ok(result)
}

fn stats(mut errors: Vec<f64>) -> Errors {
    let n = errors.len();
    let rms_m = (errors.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    errors.sort_unstable_by(f64::total_cmp);
    Errors {
        rms_m,
        max_m: errors[n - 1],
        p95_m: errors[(n * 95).div_ceil(100) - 1],
    }
}

fn samples(setup: &Setup, row: &[(usize, f64)], point: V, index: usize) -> Vec<Sample> {
    setup
        .poses
        .iter()
        .map(|p| {
            let positions = row
                .iter()
                .map(|&(j, _)| posed_point(&setup.joints[j], &p.world[j], point))
                .collect();
            Sample {
                positions,
                target: p.targets[index],
            }
        })
        .collect()
}

/// Minimize squared training distance plus squared displacement from the
/// normalized input weights. Holdout observations belong in verify_skin.
pub fn fit_skin(mut r: Request) -> Result<Report, String> {
    validate(&r)?;
    let locked: BTreeSet<_> = r.locked_vertex_ids.iter().map(String::as_str).collect();
    let ids: BTreeSet<_> = r.vertices.iter().map(|v| v.id.as_str()).collect();
    if ids.len() != r.vertices.len()
        || locked.len() != r.locked_vertex_ids.len()
        || !locked.is_subset(&ids)
    {
        return Err("expected unique vertices and known distinct locks".into());
    }
    r.vertices.sort_unstable_by(|a, b| a.id.cmp(&b.id));
    r.training
        .sort_unstable_by(|a, b| a.pose_id.cmp(&b.pose_id));
    let scale = r.unit.scale();
    let setup = setup(r.training, &r.joints, &r.vertices, scale)?;
    let mut max_weight_sum_error = 0.;
    let mut original = Vec::new();
    let mut fitted = Vec::new();
    let mut rows = Vec::with_capacity(r.vertices.len());
    let mut unresolved = 0;
    for (index, v) in r.vertices.into_iter().enumerate() {
        let point = point_m(v.position, scale)?;
        let support = weights(&v.influences, &setup.indices, &mut max_weight_sum_error)?;
        let prior: Vec<_> = support.iter().map(|v| v.1).collect();
        let points = samples(&setup, &support, point, index);
        let task = Problem {
            samples: &points,
            prior: &prior,
            regularization_sq: r.regularization_m.powi(2),
        };
        let mut status = "locked";
        let mut proposal = None;
        let mut gap_m2 = None;
        let before = task.errors(&prior);
        let mut after = before.clone();
        if !locked.contains(v.id.as_str()) {
            let candidate = task.solve()?;
            let gap = task.gap(&candidate);
            gap_m2 = Some(gap);
            if gap <= r.gap_tolerance_m2 {
                status = "proposed";
                proposal = Some(
                    support
                        .iter()
                        .zip(&candidate)
                        .map(|(&(j, _), &weight)| Influence {
                            joint_id: r.joints[j].id.clone(),
                            weight,
                        })
                        .collect(),
                );
                after = task.errors(&candidate);
            } else {
                status = "unresolved";
                unresolved += 1;
            }
        }
        original.extend_from_slice(&before);
        fitted.extend_from_slice(&after);
        rows.push(Fit {
            vertex_id: v.id,
            status,
            proposal,
            gap_m2,
            original: stats(before),
            fitted: stats(after),
        });
    }
    Ok(Report {
        schema_version: r.schema_version,
        revision: r.revision,
        unit: r.unit,
        object_id: r.object_id,
        training: setup.samples,
        joint_ids: r.joints.into_iter().map(|j| j.id).collect(),
        regularization_m: r.regularization_m,
        gap_tolerance_m2: r.gap_tolerance_m2,
        max_weight_sum_error,
        locked: locked.len(),
        unresolved,
        original: stats(original),
        fitted: stats(fitted),
        rows,
    })
}
