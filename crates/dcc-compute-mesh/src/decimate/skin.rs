//! A bounded set of authored rigid joint transforms for linear blend skinning.
use super::attributes::{digest, Step};
use crate::{
    add, cross, dot, edit, len, mul, sub,
    topology::{id, Topology},
    Object, Tri, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Row-major affine transform. Translation is in metres.
pub type Transform = [[f64; 4]; 3];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub id: String,
    pub parent: Option<String>,
    pub bind: Transform,
    pub inverse_bind: Transform,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub id: String,
    pub time_s: f64,
    pub clip: String,
    pub objective: bool,
    pub joint_world: Vec<Transform>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skin {
    pub joints: Vec<Joint>,
    pub clips: BTreeMap<String, String>,
    pub poses: Vec<Pose>,
    pub weights: BTreeMap<String, Vec<f64>>,
    pub locked_vertices: Vec<String>,
    pub max_influences: usize,
    pub max_deviation_m: f64,
    pub pose_weight: f64,
}

#[derive(Debug, Serialize)]
pub struct PoseError {
    pub id: String,
    pub objective: bool,
    pub deviation: edit::SampleStats,
}

struct Posed {
    triangles: Vec<Tri>,
    normals: BTreeMap<String, V>,
}

pub(super) struct Reference(Vec<Posed>);

fn transform(m: &Transform, p: V) -> V {
    m.map(|[x, y, z, w]| dot([x, y, z], p) + w)
}

fn rigid(m: &Transform) -> bool {
    let [x, y, z] = m.map(|[a, b, c, _]| [a, b, c]);
    m.iter().flatten().all(|v| v.is_finite() && v.abs() <= 1e6)
        && [x, y, z].iter().all(|&a| (len(a) - 1.).abs() <= 1e-8)
        && dot(x, y).abs() <= 1e-8
        && len(sub(cross(x, y), z)) <= 1e-8
}

fn inverse(j: &Joint) -> bool {
    rigid(&j.bind)
        && rigid(&j.inverse_bind)
        && [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            .iter()
            .all(|&p| len(sub(transform(&j.inverse_bind, transform(&j.bind, p)), p)) <= 1e-8)
}

impl Skin {
    fn deform(&self, pose: &Pose, vertex: &str, point: V) -> V {
        let mut result = [0.; 3];
        for (i, &weight) in self.weights[vertex].iter().enumerate() {
            if weight > 0. {
                let local = transform(&self.joints[i].inverse_bind, point);
                result = add(result, mul(transform(&pose.joint_world[i], local), weight));
            }
        }
        result
    }

    fn triangles(&self, pose: &Pose, object: &Object, topology: &Topology) -> Vec<Tri> {
        let points: Vec<_> = object
            .vertices
            .iter()
            .zip(&topology.points)
            .map(|(v, &p)| self.deform(pose, &v.id, p))
            .collect();
        object
            .faces
            .iter()
            .map(|f| f.vertices.map(|i| points[i]))
            .collect()
    }

    fn valid_row(&self, row: &[f64]) -> bool {
        row.len() == self.joints.len()
            && row.iter().all(|v| (0.0..=1.).contains(v))
            && row.iter().filter(|&&x| x > 0.).count() <= self.max_influences
            && (row.iter().sum::<f64>() - 1.).abs() <= 1e-9
    }

    pub(super) fn prepare(
        &self,
        object: &Object,
        mesh: &Topology,
        locked: &mut BTreeSet<String>,
    ) -> Result<Reference, String> {
        if !(1..=64).contains(&self.joints.len())
            || !(1..=8).contains(&self.max_influences)
            || !(1..=4).contains(&self.poses.len())
            || !(1..=16).contains(&self.clips.len())
            || self.clips.iter().any(|(k, v)| !id(k) || !digest(v))
            || self.weights.len() != object.vertices.len()
            || self.locked_vertices.len() > self.weights.len()
            || !(0.0..=1e6).contains(&self.max_deviation_m)
            || !(0.0..=1e6).contains(&self.pose_weight)
            || (self.pose_weight > 0. && !self.poses.iter().any(|p| p.objective))
        {
            return Err("invalid skin, pose or influence budget".into());
        }
        let mut joints = BTreeSet::new();
        for (index, j) in self.joints.iter().enumerate() {
            if !id(&j.id)
                || (index == 0) != j.parent.is_none()
                || j.parent.as_ref().is_some_and(|p| !joints.contains(p))
                || !joints.insert(j.id.clone())
                || !inverse(j)
            {
                return Err("expected ordered rigid hierarchy with matching inverse binds".into());
            }
        }
        for v in &object.vertices {
            if self
                .weights
                .get(&v.id)
                .is_none_or(|row| !self.valid_row(row))
            {
                return Err("invalid influence count, normalization or missing weights".into());
            }
        }
        let mut locks = BTreeSet::new();
        for v in &self.locked_vertices {
            if !locks.insert(v) || !self.weights.contains_key(v) {
                return Err("unknown or duplicate weight lock".into());
            }
            locked.insert(v.clone());
        }
        let mut poses = BTreeSet::new();
        let mut result = vec![];
        for pose in &self.poses {
            if !id(&pose.id)
                || !poses.insert(&pose.id)
                || !self.clips.contains_key(&pose.clip)
                || !pose.time_s.is_finite()
                || pose.time_s < 0.
                || pose.joint_world.len() != self.joints.len()
                || !pose.joint_world.iter().all(rigid)
            {
                return Err("invalid source pose or clip reference".into());
            }
            let triangles = self.triangles(pose, object, mesh);
            let mut normals = BTreeMap::new();
            for (face, &tri) in object.faces.iter().zip(&triangles) {
                let n = edit::normal(tri);
                if !valid_triangle(tri, n) {
                    return Err("degenerate skinned source triangle".into());
                }
                normals.insert(face.id.clone(), n);
            }
            result.push(Posed { triangles, normals })
        }
        Ok(Reference(result))
    }

    pub(super) fn edge_penalty(&self, a: &str, b: &str, p: V, t: f64) -> f64 {
        // Compare both endpoint weight vectors at the proposed rest point.
        // Objective poses influence ranking. Every pose must pass the gate.
        let mut sum = 0.;
        for pose in self.poses.iter().filter(|p| p.objective) {
            let d = sub(self.deform(pose, a, p), self.deform(pose, b, p));
            sum += dot(d, d)
        }
        self.pose_weight * (t * t + (1. - t).powi(2)) * sum
    }

    pub(super) fn transfer(&mut self, step: &Step) -> Result<(), &'static str> {
        let a = &self.weights[step.keep];
        let b = &self.weights[step.remove];
        let row: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(a, b)| (1. - step.t) * a + step.t * b)
            .collect();
        if !self.valid_row(&row) {
            return Err("influence_limit");
        }
        self.weights.remove(step.remove);
        self.weights.insert(step.keep.to_string(), row);
        Ok(())
    }
}

fn valid_triangle([a, b, c]: Tri, normal: V) -> bool {
    let max = len(sub(a, b)).max(len(sub(a, c))).max(len(sub(b, c)));
    max >= 1e-15 && len(normal) > 1e-12 * max * max
}

impl Reference {
    pub(super) fn check(
        &self,
        skin: &Skin,
        object: &Object,
        mesh: &Topology,
        work: &mut usize,
    ) -> Result<Vec<PoseError>, &'static str> {
        let mut errors = vec![];
        for (pose, old) in skin.poses.iter().zip(&self.0) {
            let triangles = skin.triangles(pose, object, mesh);
            for (f, &tri) in object.faces.iter().zip(&triangles) {
                let n = edit::normal(tri);
                if !valid_triangle(tri, n) || dot(old.normals[&f.id], n) <= 0. {
                    return Err("pose_orientation_limit");
                }
            }
            let deviation = edit::sample_stats(&old.triangles, &triangles, work)?;
            if deviation.max_m > skin.max_deviation_m {
                return Err("pose_error_limit");
            }
            errors.push(PoseError {
                id: pose.id.clone(),
                objective: pose.objective,
                deviation,
            })
        }
        Ok(errors)
    }

    pub(super) fn initial(&self, skin: &Skin) -> Vec<PoseError> {
        self.0
            .iter()
            .zip(&skin.poses)
            .map(|(old, p)| PoseError {
                id: p.id.clone(),
                objective: p.objective,
                deviation: edit::SampleStats::unchanged(old.triangles.len()),
            })
            .collect()
    }
}
