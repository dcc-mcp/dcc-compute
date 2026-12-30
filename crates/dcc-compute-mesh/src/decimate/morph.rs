//! Sparse component-local expression channels, sampled at full activation.
//! Position offsets use world metres. Authored normal deltas are transported
//! in their declared basis, without treating a delta as a unit normal.
use super::{
    attributes::Step,
    guard::{Assignment, Guard},
};
use crate::{
    add, dot, edit, finite, len, lerp, sub,
    topology::{id, is_degenerate_triangle, Topology},
    Object, Tri, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Morph {
    pub id: String,
    pub component_id: String,
    pub offsets_m: BTreeMap<String, V>,
    #[serde(default)]
    pub normal_deltas: BTreeMap<String, V>,
    pub max_deviation_m: f64,
    pub weight: f64,
}

#[derive(Debug, Serialize)]
pub struct Error {
    pub id: String,
    pub deviation: edit::SampleStats,
}

pub(super) struct Reference {
    index: BTreeMap<usize, usize>,
    guard: Guard,
    normals: Vec<V>,
}

pub(super) struct Trial {
    old: Vec<usize>,
    change: Assignment,
    offset: V,
    normal: V,
}

fn value(rows: &BTreeMap<String, V>, key: &str) -> V {
    rows.get(key).copied().unwrap_or([0.; 3])
}
fn transfer(rows: &mut BTreeMap<String, V>, step: &Step, v: V) {
    let removed = rows.remove(step.remove).is_some();
    if rows.contains_key(step.keep) || removed && step.t > 0. {
        rows.insert(step.keep.into(), v);
    }
}

impl Morph {
    fn triangle(&self, o: &Object, t: &Topology, f: &crate::Face) -> Tri {
        f.vertices
            .map(|v| add(t.points[v], value(&self.offsets_m, &o.vertices[v].id)))
    }
    pub(super) fn penalty(&self, a: &str, b: &str, t: f64) -> f64 {
        let d = sub(value(&self.offsets_m, a), value(&self.offsets_m, b));
        self.weight * dot(d, d) * (t * t + (1. - t).powi(2))
    }
    pub(super) fn commit(&mut self, step: &Step, r: &mut Reference, trial: Trial) {
        transfer(&mut self.offsets_m, step, trial.offset);
        transfer(&mut self.normal_deltas, step, trial.normal);
        r.guard.commit(&trial.old, trial.change);
    }
}

pub(super) fn prepare(
    shapes: &[Morph],
    o: &Object,
    t: &Topology,
    locked: &mut BTreeSet<String>,
    dense: bool,
) -> Result<Vec<Reference>, String> {
    if shapes.len() > 32 {
        return Err("too many morph channels".into());
    }
    let mut ids = BTreeSet::new();
    let mut budget = 400_000usize;
    let mut result = Vec::new();
    for shape in shapes {
        if !id(&shape.id)
            || !ids.insert(&shape.id)
            || !id(&shape.component_id)
            || shape.offsets_m.is_empty()
            || !(0.0..=1e6).contains(&shape.max_deviation_m)
            || !(0.0..=1e6).contains(&shape.weight)
        {
            return Err("invalid morph identity or limits".into());
        }
        let mut index = BTreeMap::new();
        let mut covered = BTreeSet::new();
        let mut source = vec![];
        let mut normals = vec![];
        for (i, f) in o.faces.iter().enumerate() {
            if f.component_id.as_ref().unwrap_or(&o.id) != &shape.component_id {
                continue;
            }
            budget = budget.checked_sub(1).ok_or("morph face budget exceeded")?;
            index.insert(i, source.len());
            covered.extend(f.vertices);
            let tri = shape.triangle(o, t, f);
            if is_degenerate_triangle(tri[0], tri[1], tri[2]) {
                return Err("degenerate morph source".into());
            }
            normals.push(edit::normal(tri));
            source.push(tri);
        }
        for (key, &v) in shape.offsets_m.iter().chain(&shape.normal_deltas) {
            if !covered.contains(&t.index(key)?) || !finite(v) || len(v) > 1e6 {
                return Err("invalid morph coverage or delta".into());
            }
        }
        if let Some((key, _)) = shape
            .offsets_m
            .iter()
            .filter(|(_, v)| len(**v) > 0.)
            .max_by(|a, b| len(*a.1).total_cmp(&len(*b.1)))
        {
            locked.insert(key.clone());
        }
        result.push(Reference {
            index,
            normals,
            guard: Guard::new(source, shape.max_deviation_m, dense),
        });
    }
    Ok(result)
}

impl Reference {
    pub(super) fn trial(
        &self,
        s: &Morph,
        step: &Step,
        work: &mut usize,
    ) -> Result<Option<Trial>, &'static str> {
        if !self.index.contains_key(&step.patch.old[0]) {
            return Ok(None);
        }
        let mut old = Vec::with_capacity(step.patch.old.len());
        for i in &step.patch.old {
            old.push(*self.index.get(i).ok_or("morph_partition_limit")?);
        }
        let interpolate = |rows: &BTreeMap<String, V>| {
            lerp(value(rows, step.keep), value(rows, step.remove), step.t)
        };
        let offset = interpolate(&s.offsets_m);
        let normal = interpolate(&s.normal_deltas);
        let mut next = Vec::new();
        for face in &step.patch.next {
            let i = self.index[&face.index];
            let tri = std::array::from_fn(|j| {
                let v = face.ids[j];
                let d = if v == step.ends[0] {
                    offset
                } else {
                    value(&s.offsets_m, &step.object.vertices[v].id)
                };
                add(face.points[j], d)
            });
            if is_degenerate_triangle(tri[0], tri[1], tri[2])
                || dot(edit::normal(tri), self.normals[i]) <= 0.
            {
                return Err("morph_orientation_limit");
            }
            next.push((i, tri));
        }
        let change = self.guard.trial(&old, &next, work, "morph_error_limit")?;
        Ok(Some(Trial {
            old,
            change,
            offset,
            normal,
        }))
    }
    pub(super) fn finish(self, s: &Morph, o: &Object, t: &Topology) -> Result<Error, String> {
        let faces: Vec<_> = o
            .faces
            .iter()
            .filter(|f| f.component_id.as_ref().unwrap_or(&o.id) == &s.component_id)
            .map(|f| s.triangle(o, t, f))
            .collect();
        if faces.is_empty() {
            return Err("empty morph output".into());
        }
        Ok(Error {
            id: s.id.clone(),
            deviation: self.guard.verify(&faces)?,
        })
    }
}
