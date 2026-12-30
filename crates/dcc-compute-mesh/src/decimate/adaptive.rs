//! Adaptive reduction of a caller-evaluated animation time lattice.
//! Use actual deformed vertices, so quiet joints cannot hide a moving tip.
use super::skin::{Pose, Skin};
use crate::{
    correspondence::DistanceIndex,
    edit, len, lerp, point_tri,
    skinning::{blend, rigid},
    sub,
    topology::id,
    Object, Tri, Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub max_poses: usize,
    pub tolerance_m: f64,
}

#[derive(Debug, Serialize)]
pub struct Frame {
    pub id: String,
    pub max_m: f64,
    pub orientation_ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers: Option<super::crossings::Comparison>,
}

pub(super) struct Sequence {
    pub residual: f64,
    pub poses: Vec<Pose>,
    source: Vec<Vec<V>>,
}

fn deform(o: &Object, unit: Unit, s: &Skin, poses: &[Pose]) -> Result<Vec<Vec<V>>, String> {
    let rows: Vec<_> = o
        .vertices
        .iter()
        .map(|v| {
            let row = s.weights.get(&v.id).ok_or("missing animation weights")?;
            if !s.valid_row(row) {
                return Err("invalid motion sample weights");
            }
            Ok(row
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, x)| *x > 0.)
                .collect::<Vec<_>>())
        })
        .collect::<Result<_, _>>()?;
    Ok(poses
        .iter()
        .map(|pose| {
            o.vertices
                .iter()
                .zip(&rows)
                .map(|(v, row)| {
                    blend(
                        &s.joints,
                        &pose.joint_world,
                        crate::mul(v.position, unit.scale()),
                        row.iter().copied(),
                    )
                })
                .collect()
        })
        .collect())
}

fn peak(
    frames: &[Vec<V>],
    poses: &[Pose],
    groups: &BTreeMap<String, Vec<usize>>,
    chosen: &BTreeSet<usize>,
) -> (f64, usize) {
    let mut best = (0., 0);
    for ids in groups.values() {
        let anchors: Vec<_> = ids
            .iter()
            .enumerate()
            .filter_map(|(j, i)| chosen.contains(i).then_some(j))
            .collect();
        for span in anchors.windows(2) {
            let (l, r) = (ids[span[0]], ids[span[1]]);
            for &i in &ids[span[0] + 1..span[1]] {
                let f = (poses[i].time_s - poses[l].time_s) / (poses[r].time_s - poses[l].time_s);
                for (v, &p) in frames[i].iter().enumerate() {
                    let e = len(sub(p, lerp(frames[l][v], frames[r][v], f)));
                    if e > best.0 {
                        best = (e, i);
                    }
                }
            }
        }
    }
    best
}

impl Sequence {
    pub fn select(
        o: &Object,
        unit: Unit,
        skin: &mut Skin,
        settings: &Sampling,
    ) -> Result<Self, String> {
        let n = skin.poses.len();
        if !(1..=256).contains(&n)
            || !(1..=12).contains(&settings.max_poses)
            || !(0.0..=1e6).contains(&settings.tolerance_m)
            || o.vertices.len().saturating_mul(n) > 4_000_000
            || o.faces.len().saturating_mul(n) > 6_000_000
            || !(1..=512).contains(&skin.joints.len())
        {
            return Err("invalid adaptive motion budget".into());
        }
        let poses = std::mem::take(&mut skin.poses);
        let mut seen = BTreeSet::new();
        let mut groups = BTreeMap::<String, Vec<usize>>::new();
        let mut selected = BTreeSet::new();
        for (i, p) in poses.iter().enumerate() {
            if !id(&p.id)
                || !seen.insert(&p.id)
                || !p.time_s.is_finite()
                || p.time_s < 0.
                || !skin.clips.contains_key(&p.clip)
                || p.joint_world.len() != skin.joints.len()
                || p.joint_world.iter().any(|m| !rigid(m, 1e-8))
            {
                return Err("invalid motion frame identity, transform or time".into());
            }
            if p.objective {
                groups.entry(p.clip.clone()).or_default().push(i);
            } else {
                selected.insert(i);
            }
        }
        for indices in groups.values_mut() {
            indices.sort_by(|&a, &b| poses[a].time_s.total_cmp(&poses[b].time_s));
            if indices
                .windows(2)
                .any(|w| poses[w[0]].time_s == poses[w[1]].time_s)
            {
                return Err("duplicate objective clip time".into());
            }
            selected.insert(indices[0]);
            selected.insert(*indices.last().unwrap());
        }
        if selected.len() > settings.max_poses {
            return Err("pose budget cannot retain clip endpoints and validation poses".into());
        }
        let source = deform(o, unit, skin, &poses)?;
        let residual = loop {
            let (value, index) = peak(&source, &poses, &groups, &selected);
            if value <= settings.tolerance_m || selected.len() == settings.max_poses {
                break value;
            }
            selected.insert(index);
        };
        let mut seen_transforms = BTreeSet::new();
        let selected: Vec<_> = selected
            .into_iter()
            .filter(|&i| {
                let p = &poses[i];
                !p.objective
                    || seen_transforms.insert(
                        p.joint_world
                            .iter()
                            .flatten()
                            .flatten()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                    )
            })
            .collect();
        skin.poses = selected.iter().map(|&i| poses[i].clone()).collect();
        Ok(Self {
            residual,
            poses,
            source,
        })
    }

    pub fn audit(
        &self,
        src: &Object,
        dst: &Object,
        unit: Unit,
        skin: &Skin,
        eps: Option<f64>,
    ) -> Result<Vec<Frame>, String> {
        let output = deform(dst, unit, skin, &self.poses)?;
        let mut ids = BTreeMap::new();
        for (i, f) in src.faces.iter().enumerate() {
            ids.insert(&f.id, i);
        }
        let forward: Vec<_> = dst.faces.iter().map(|f| Some(ids[&f.id])).collect();
        let mut reverse = vec![None; src.faces.len()];
        for (i, src) in forward.iter().enumerate() {
            reverse[src.unwrap()] = Some(i);
        }
        let slots: Vec<_> = forward.iter().flatten().copied().collect();
        let mut to_result = Direction::new(reverse);
        let mut to_source = Direction::new(forward.clone());
        let mut work = 4_000_000_000usize;
        let mut rows = Vec::with_capacity(self.poses.len());
        let mut cache = BTreeMap::new();
        for (i, points) in output.iter().enumerate() {
            let pose = &self.poses[i];
            let key: Vec<_> = pose
                .joint_world
                .iter()
                .flatten()
                .flatten()
                .map(|x| x.to_bits())
                .collect();
            let (max_m, orientation_ok, layers) = if let Some(&r) = cache.get(&key) {
                r
            } else {
                let a: Vec<_> = src
                    .faces
                    .iter()
                    .map(|f| f.vertices.map(|v| self.source[i][v]))
                    .collect();
                let b: Vec<_> = dst
                    .faces
                    .iter()
                    .map(|f| f.vertices.map(|v| points[v]))
                    .collect();
                let valid = |t: &Tri| !crate::topology::is_degenerate_triangle(t[0], t[1], t[2]);
                let orientation_ok = a.iter().all(valid)
                    && b.iter().all(valid)
                    && b.iter()
                        .zip(&forward)
                        .all(|(&f, s)| edit::preserves_orientation(a[s.unwrap()], f));
                let mut max = 0_f64;
                to_result.evaluate(&a, &b, &mut max, &mut work)?;
                to_source.evaluate(&b, &a, &mut max, &mut work)?;
                let layers = eps
                    .map(|e| super::crossings::compare(src, &a, &b, &slots, e))
                    .transpose()?;
                cache.insert(key, (max, orientation_ok, layers));
                (max, orientation_ok, layers)
            };
            rows.push(Frame {
                id: pose.id.clone(),
                max_m,
                orientation_ok,
                layers,
            });
        }
        Ok(rows)
    }
}
/// The expensive distance and projected plane tests run on selected frames.
/// Every other distinct input frame still gets a local triangle orientation
/// and optional layer check before commit. Repeated transforms share the same state.
pub(super) struct Orientation {
    pose: Pose,
    points: Vec<V>,
    normals: Vec<V>,
    layers: Option<super::crossings::Sheets>,
    patch: Vec<(usize, Tri)>,
    layer_work: usize,
}

impl Sequence {
    pub fn guards(
        &self,
        r: &super::Request,
        selected: &[Pose],
    ) -> Result<Vec<Orientation>, String> {
        let o = &r.object;
        let key = |p: &Pose| {
            p.joint_world
                .iter()
                .flatten()
                .flatten()
                .map(|f| f.to_bits())
                .collect::<Vec<_>>()
        };
        let mut seen: BTreeSet<_> = selected.iter().map(key).collect();
        let frames: Vec<_> = self
            .poses
            .iter()
            .zip(&self.source)
            .filter(|(p, _)| seen.insert(key(p)))
            .collect();
        let eps = r
            .layer_crossing_tolerance_m
            .filter(|_| r.layer_scope != super::crossings::Scope::Measure);
        let threads = if eps.is_some() {
            super::parallel::workers()
        } else {
            1
        };
        super::parallel::ordered(&frames, threads, |&(p, points)| {
            let layers = eps
                .map(|e| {
                    let tris: Vec<_> = o
                        .faces
                        .iter()
                        .map(|f| f.vertices.map(|i| points[i]))
                        .collect();
                    super::crossings::Sheets::new(o, &tris, e, r.layer_scope)
                })
                .transpose()?;
            Ok(Orientation {
                layers,
                patch: Vec::new(),
                layer_work: 300_000_000,
                pose: p.clone(),
                points: points.clone(),
                normals: o
                    .faces
                    .iter()
                    .map(|f| edit::normal(f.vertices.map(|v| points[v])))
                    .collect(),
            })
        })
    }
}
impl Orientation {
    pub fn trial(
        &mut self,
        skin: &Skin,
        step: &super::attributes::Step,
        active: &[(usize, f64)],
    ) -> Result<V, &'static str> {
        let point = blend(
            &skin.joints,
            &self.pose.joint_world,
            step.point,
            active.iter().copied(),
        );
        self.patch.clear();
        for face in &step.patch.next {
            let tri = face.ids.map(|i| {
                if i == step.ends[0] {
                    point
                } else {
                    self.points[i]
                }
            });
            let normal = edit::normal(tri);
            let before = self.normals[face.index];
            if crate::topology::is_degenerate_triangle(tri[0], tri[1], tri[2])
                || crate::dot(before, normal) <= 1e-8 * len(before) * len(normal)
            {
                return Err("pose_orientation_limit");
            }
            if self.layers.is_some() {
                self.patch.push((face.index, tri));
            }
        }
        if let Some(sheets) = &self.layers {
            sheets.check(&self.patch, &mut self.layer_work)?;
        }
        Ok(point)
    }
    pub fn commit(&mut self, step: &super::attributes::Step, p: V) {
        self.points[step.ends[0]] = p;
        if let Some(sheets) = &mut self.layers {
            sheets.commit(&step.patch.old, self.patch.drain(..));
        }
    }
}
/// A witness is useful only as an upper bound. Re-evaluate its distance
/// on the current frame before using it to skip a tree traversal.
struct Direction {
    tree: Option<DistanceIndex>,
    witnesses: Vec<[Option<usize>; 7]>,
    first: usize,
}
impl Direction {
    fn new(matches: Vec<Option<usize>>) -> Self {
        Self {
            tree: None,
            witnesses: matches.into_iter().map(|f| [f; 7]).collect(),
            first: 0,
        }
    }
    fn evaluate(
        &mut self,
        from: &[Tri],
        to: &[Tri],
        max: &mut f64,
        work: &mut usize,
    ) -> Result<(), String> {
        if let Some(tree) = &mut self.tree {
            tree.refit(to);
        } else {
            self.tree = Some(DistanceIndex::new(to));
        }
        let tree = self.tree.as_ref().unwrap();
        let start = self.first;
        for i in (start..from.len()).chain(0..start) {
            let slots = &mut self.witnesses[i];
            if slots[0].is_some_and(|j| to[j] == from[i]) {
                continue;
            }
            for (point, slot) in edit::samples(from[i]).into_iter().zip(slots) {
                if slot.is_some_and(|j| {
                    super::guard::near_corner(point, to[j], *max) || point_tri(point, to[j]) <= *max
                }) {
                    continue;
                }
                let (d, face) = tree.witness(to, point, *max, work)?;
                *slot = Some(face);
                if d > *max {
                    *max = d;
                    self.first = i;
                }
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refit_and_witness_reuse_agree_with_directed_brute_force() {
        let source: Vec<_> = (0..26)
            .map(|i| {
                let x = i as f64 * 0.1;
                [[x, 0., 0.], [x + 0.07, 0.1, 0.], [x + 0.12, 0., 0.]]
            })
            .collect();
        let mut direction = Direction::new(vec![None; source.len()]);
        for frame in [0., 0.05, 0.11, 0.035, -0.3] {
            let mut target = source.clone();
            for (i, f) in target.iter_mut().enumerate() {
                for p in f {
                    p[2] = frame * (i % 5) as f64 * 0.1;
                    p[0] += frame;
                }
            }
            target.reverse();
            let mut worst = 0.;
            direction
                .evaluate(&source, &target, &mut worst, &mut 1_000_000)
                .unwrap();
            assert!((worst - edit::deviation(&source, &target).forward_m).abs() < 1e-12);
        }
    }
}
