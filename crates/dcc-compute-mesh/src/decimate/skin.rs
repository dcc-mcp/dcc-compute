//! A bounded set of authored rigid joint transforms for linear blend skinning.
use super::attributes::{digest, Step};
use crate::{
    dot, edit, len,
    skinning::{blend, rigid, round_trip},
    sub,
    topology::{id, Topology},
    Object, Tri, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub use crate::skinning::{Joint, Transform};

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
    /// Optional adapter-declared precision. Applied only to newly mixed rows.
    #[serde(default)]
    pub export_weight_floor: f64,
}

#[derive(Debug, Serialize)]
pub struct PoseError {
    pub id: String,
    pub objective: bool,
    pub deviation: edit::SampleStats,
}

struct Posed {
    guard: super::guard::Guard,
    normals: Vec<V>,
    points: Vec<V>,
    quadrics: Option<Vec<super::Quadric>>,
}

pub(super) struct Reference {
    frames: Vec<Posed>,
    pub(super) guards: Vec<super::adaptive::Orientation>,
    active: Vec<Vec<(usize, f64)>>,
    character: bool,
}

fn influences(row: &[f64]) -> Vec<(usize, f64)> {
    row.iter()
        .copied()
        .enumerate()
        .filter(|&(_, w)| w > 0.)
        .collect()
}

fn inverse(j: &Joint) -> bool {
    rigid(&j.bind, 1e-8)
        && rigid(&j.inverse_bind, 1e-8)
        && round_trip(&j.bind, &j.inverse_bind) <= 1e-8
}

impl Skin {
    fn deform(&self, pose: &Pose, vertex: &str, point: V) -> V {
        blend(
            &self.joints,
            &pose.joint_world,
            point,
            self.weights[vertex].iter().copied().enumerate(),
        )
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

    pub(super) fn valid_row(&self, row: &[f64]) -> bool {
        row.len() == self.joints.len()
            && row
                .iter()
                .all(|v| (0.0..=1.).contains(v) && (*v == 0. || *v >= self.export_weight_floor))
            && row.iter().filter(|&&x| x > 0.).count() <= self.max_influences
            && (row.iter().sum::<f64>() - 1.).abs() <= 1e-9
    }

    pub(super) fn prepare(
        &self,
        object: &Object,
        mesh: &Topology,
        locked: &mut BTreeSet<String>,
        request: &super::Request,
    ) -> Result<Reference, String> {
        let dense = request.silhouette_weight > 0.;
        let character = request.character.is_some();
        if !(1..=512).contains(&self.joints.len())
            || !(1..=8).contains(&self.max_influences)
            || !(0.0..=0.1).contains(&self.export_weight_floor)
            || !(1..=12).contains(&self.poses.len())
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
        for pose in &self.poses {
            if !id(&pose.id)
                || !poses.insert(&pose.id)
                || !self.clips.contains_key(&pose.clip)
                || !pose.time_s.is_finite()
                || pose.time_s < 0.
                || pose.joint_world.len() != self.joints.len()
                || !pose.joint_world.iter().all(|m| rigid(m, 1e-8))
            {
                return Err("invalid source pose or clip reference".into());
            }
        }
        let active: Vec<_> = object
            .vertices
            .iter()
            .map(|v| influences(&self.weights[&v.id]))
            .collect();
        let count = if object.faces.len() < 2048 {
            1
        } else {
            super::parallel::workers()
        };
        let result = super::parallel::ordered(&self.poses, count, |pose| {
            let points: Vec<_> = mesh
                .points
                .iter()
                .zip(&active)
                .map(|(&point, row)| {
                    blend(&self.joints, &pose.joint_world, point, row.iter().copied())
                })
                .collect();
            let triangles: Vec<_> = object
                .faces
                .iter()
                .map(|f| f.vertices.map(|i| points[i]))
                .collect();
            let mut normals = Vec::new();
            for &tri in &triangles {
                let n = edit::normal(tri);
                if !valid_triangle(tri, n) {
                    return Err("degenerate skinned source triangle".into());
                }
                normals.push(n);
            }
            let quadrics = if character && pose.objective {
                let mut q = super::quadrics(object, &points);
                if dense && self.pose_weight > 0. {
                    let contour =
                        super::contour::planes(object, mesh, &points, request.silhouette_weight)?;
                    for (plane, rim) in q.iter_mut().zip(contour) {
                        plane.add(&rim);
                    }
                }
                Some(q)
            } else {
                None
            };
            Ok(Posed {
                guard: super::guard::Guard::new(triangles, self.max_deviation_m, dense)
                    .protect(object, request)?,
                normals,
                quadrics,
                points,
            })
        })?;
        Ok(Reference {
            frames: result,
            guards: Vec::new(),
            active,
            character,
        })
    }

    fn merged(&self, step: &Step) -> Result<Vec<f64>, &'static str> {
        let a = &self.weights[step.keep];
        let b = &self.weights[step.remove];
        let mut row: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(a, b)| (1. - step.t) * a + step.t * b)
            .collect();
        if self.export_weight_floor > 0.
            && row.iter().any(|&w| w > 0. && w < self.export_weight_floor)
        {
            for w in &mut row {
                if *w < self.export_weight_floor {
                    *w = 0.;
                }
            }
            let total = row.iter().sum::<f64>();
            if total <= 0. {
                return Err("influence_limit");
            }
            for w in &mut row {
                *w /= total;
            }
        }
        if !self.valid_row(&row) {
            return Err("influence_limit");
        }
        Ok(row)
    }
}

fn valid_triangle([a, b, c]: Tri, normal: V) -> bool {
    let max = len(sub(a, b)).max(len(sub(a, c))).max(len(sub(b, c)));
    max >= 1e-15 && len(normal) > 1e-12 * max * max
}

impl Reference {
    pub(super) fn objective_points(&self) -> impl Iterator<Item = &[V]> {
        self.frames
            .iter()
            .filter(|f| f.quadrics.is_some())
            .map(|f| f.points.as_slice())
    }
    pub(super) fn peak_strain(&self, t: &Topology, a: usize, b: usize) -> f64 {
        let rest = len(sub(t.points[a], t.points[b]));
        self.frames
            .iter()
            .filter(|f| f.quadrics.is_some())
            .map(|f| {
                (len(sub(f.points[a], f.points[b])) / rest - 1.)
                    .abs()
                    .min(1.)
            })
            .fold(0., f64::max)
    }

    pub(super) fn penalty(&self, skin: &Skin, [a, b]: [usize; 2], p: V, t: f64) -> f64 {
        if skin.pose_weight == 0. {
            return 0.;
        }
        // Total variation between sparse weight rows captures an influence
        // change even when two joints happen to coincide in a sampled frame.
        let variation = if self.character {
            self.active[a]
                .iter()
                .map(|&(i, x)| {
                    let y = self.active[b]
                        .iter()
                        .find(|(j, _)| i == *j)
                        .map_or(0., |x| x.1);
                    (x - y).max(0.)
                })
                .sum::<f64>()
        } else {
            0.
        };
        let mut peak = 0_f64;
        let mut sum = 0.;
        let mut count = 0;
        for (pose, frame) in skin
            .poses
            .iter()
            .zip(&self.frames)
            .filter(|(p, _)| p.objective)
        {
            let [x, y] = [a, b].map(|i| {
                blend(
                    &skin.joints,
                    &pose.joint_world,
                    p,
                    self.active[i].iter().copied(),
                )
            });
            let delta = sub(x, y);
            let mut cost = dot(delta, delta);
            if let Some(q) = &frame.quadrics {
                // LBS is linear in the weights at a fixed trial position.
                // Assess the merged point in each pose, including the cost
                // accumulated from previously removed incident planes.
                let [x, y, z] = crate::lerp(x, y, t);
                let h = [x, y, z, 1.];
                let span = sub(frame.points[a], frame.points[b]);
                cost = (cost + variation.powi(2) * dot(span, span)) * (t * t + (1. - t).powi(2))
                    + (q[a].evaluate(h, h) + q[b].evaluate(h, h)).max(0.);
            }
            peak = peak.max(cost);
            sum += cost;
            count += 1;
        }
        if self.character {
            skin.pose_weight * (0.75 * peak + 0.25 * sum / f64::from(count.max(1)))
        } else {
            skin.pose_weight * (t * t + (1. - t).powi(2)) * sum
        }
    }

    pub(super) fn apply(
        &mut self,
        skin: &mut Skin,
        step: &Step,
        work: &mut usize,
    ) -> Result<(), &'static str> {
        let row = skin.merged(step)?;
        let mut changes = Vec::new();
        let active = influences(&row);
        let mut checked = Vec::with_capacity(self.guards.len());
        for guard in &mut self.guards {
            *work = work
                .checked_sub(step.patch.next.len())
                .ok_or("work_budget")?;
            checked.push(guard.trial(skin, step, &active)?);
        }
        let [a, b] = step.ends;
        for (pose, old) in skin.poses.iter().zip(&self.frames) {
            let point = blend(
                &skin.joints,
                &pose.joint_world,
                step.point,
                active.iter().copied(),
            );
            let mut next = Vec::with_capacity(step.patch.next.len());
            for face in &step.patch.next {
                let tri = face.ids.map(|v| if v == a { point } else { old.points[v] });
                let n = edit::normal(tri);
                if !valid_triangle(tri, n) || dot(old.normals[face.index], n) <= 0. {
                    return Err("pose_orientation_limit");
                }
                next.push((face.index, tri));
            }
            changes.push((
                point,
                old.guard
                    .trial(&step.patch.old, &next, work, "pose_error_limit")?,
            ));
        }
        for (old, (point, change)) in self.frames.iter_mut().zip(changes) {
            old.guard.commit(&step.patch.old, change);
            old.points[a] = point;
            if let Some(q) = &mut old.quadrics {
                let removed = q[b];
                q[a].add(&removed);
            }
        }
        for (guard, p) in self.guards.iter_mut().zip(checked) {
            guard.commit(step, p);
        }
        self.active[a] = active;
        self.active[b].clear();
        skin.weights.remove(step.remove);
        skin.weights.insert(step.keep.into(), row);
        Ok(())
    }

    pub(super) fn finish(
        self,
        skin: &Skin,
        object: &Object,
        mesh: &Topology,
    ) -> Result<Vec<PoseError>, String> {
        self.frames
            .into_iter()
            .zip(&skin.poses)
            .map(|(old, pose)| {
                let triangles = skin.triangles(pose, object, mesh);
                Ok(PoseError {
                    id: pose.id.clone(),
                    objective: pose.objective,
                    deviation: old.guard.verify(&triangles)?,
                })
            })
            .collect()
    }
}
