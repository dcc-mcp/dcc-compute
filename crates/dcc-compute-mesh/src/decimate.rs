//! Deterministic bounded edge-restricted quadric simplification.
pub mod attributes;
pub mod skin;
pub mod surface;

use crate::{
    add, dot,
    edit::{self, Materials},
    len, mul, sub,
    topology::{edge, id, Topology},
    Object, Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object: Object,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_faces: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_ratio: Option<f64>,
    pub max_collapses: usize,
    pub max_deviation_m: Option<f64>,
    pub feature_angle_deg: f64,
    #[serde(default)]
    pub protected_edges: Vec<[String; 2]>,
    #[serde(default)]
    pub face_materials: Materials,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attributes: Option<attributes::Attributes>,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub target_faces: usize,
    pub stop_reason: &'static str,
    pub before: edit::Quality,
    pub after: edit::Quality,
    pub sampled_deviation: edit::Deviation,
    pub locked_vertices: BTreeSet<String>,
    pub vertex_map: BTreeMap<String, String>,
    pub face_map: BTreeMap<String, Option<String>>,
    pub face_materials: Materials,
    pub collapses: Vec<Collapse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<attributes::AttributeReport>,
    pub object: Object,
}
#[derive(Debug, Serialize)]
pub struct Collapse {
    pub kept: String,
    pub removed: String,
    pub segment_parameter: f64,
    pub quadric_cost_m2: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attribute_cost_m2: Option<f64>,
}
#[derive(Clone, Copy, Default)]
struct Quadric([[f64; 4]; 4]);
impl Quadric {
    fn add(&mut self, b: &Self) {
        for (a, b) in self.0.iter_mut().zip(b.0) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y
            }
        }
    }
    fn evaluate(&self, a: [f64; 4], b: [f64; 4]) -> f64 {
        self.0
            .iter()
            .zip(a)
            .map(|(row, x)| x * row.iter().zip(b).map(|(v, y)| v * y).sum::<f64>())
            .sum()
    }
    fn best(&self, a: V, b: V) -> (f64, f64) {
        let extend = |[x, y, z]: V, w| [x, y, z, w];
        let d = extend(sub(b, a), 0.);
        let denom = self.evaluate(d, d);
        let t = if denom > 1e-20 {
            (-self.evaluate(d, extend(a, 1.)) / denom).clamp(0., 1.)
        } else {
            0.5
        };
        let v = extend(add(a, mul(sub(b, a), t)), 1.);
        (self.evaluate(v, v).max(0.), t)
    }
}
fn quadrics(o: &Object, t: &Topology) -> Vec<Quadric> {
    let mut qs = vec![Quadric::default(); t.points.len()];
    for f in &o.faces {
        let tri = f.vertices.map(|i| t.points[i]);
        let raw = edit::normal(tri);
        let n = mul(raw, 1. / len(raw));
        let plane = [n[0], n[1], n[2], -dot(n, tri[0])];
        let q = Quadric(plane.map(|x| plane.map(|y| x * y)));
        for i in f.vertices {
            qs[i].add(&q)
        }
    }
    qs
}
pub(crate) fn contract(
    o: &Object,
    t: &Topology,
    a: usize,
    b: usize,
    p: V,
    unit: Unit,
) -> Option<(Object, Topology)> {
    let mut neighbours = [BTreeSet::new(), BTreeSet::new()];
    for &(i, j) in t.edges.keys() {
        for (k, v) in [a, b].into_iter().enumerate() {
            if i == v {
                neighbours[k].insert(j);
            }
            if j == v {
                neighbours[k].insert(i);
            }
        }
    }
    if neighbours[0].intersection(&neighbours[1]).count() != t.edges[&edge(a, b)].len() {
        return None;
    }
    let mut result = o.clone();
    result.vertices[a].position = mul(p, 1. / unit.scale());
    result.vertices.remove(b);
    let mut valid = true;
    result.faces.retain_mut(|face| {
        let ids = face.vertices;
        if ids.contains(&a) && ids.contains(&b) {
            return false;
        }
        let next = ids.map(|v| if v == a || v == b { p } else { t.points[v] });
        if !edit::preserves_orientation(ids.map(|i| t.points[i]), next) {
            valid = false
        }
        face.vertices = ids
            .map(|i| if i == b { a } else { i })
            .map(|i| if i > b { i - 1 } else { i });
        true
    });
    if !valid {
        return None;
    }
    let next = Topology::new(&result, unit).ok()?;
    Some((result, next))
}

struct Candidate {
    keep: usize,
    remove: usize,
    t: f64,
    geometry_cost: f64,
    attribute_cost: Option<f64>,
    length: f64,
}

impl Candidate {
    fn total_cost(&self) -> f64 {
        self.geometry_cost + self.attribute_cost.unwrap_or_default()
    }
}

fn ranked_edges(
    object: &Object,
    mesh: &Topology,
    quadrics: &[Quadric],
    locked: &BTreeSet<String>,
    asset: Option<&attributes::State>,
) -> Vec<Candidate> {
    let id = |i: usize| object.vertices[i].id.as_str();
    let mut candidates = Vec::new();
    for (&(mut a, mut b), adj) in &mesh.edges {
        if adj.len() != 2 || locked.contains(id(a)) || locked.contains(id(b)) {
            continue;
        }
        if id(a) > id(b) {
            std::mem::swap(&mut a, &mut b)
        }
        let mut q = quadrics[a];
        q.add(&quadrics[b]);
        let (geometry_cost, t) = q.best(mesh.points[a], mesh.points[b]);
        let position = crate::lerp(mesh.points[a], mesh.points[b], t);
        candidates.push(Candidate {
            keep: a,
            remove: b,
            t,
            geometry_cost,
            attribute_cost: asset.map(|s| s.penalty(id(a), id(b), position, t)),
            length: len(sub(mesh.points[a], mesh.points[b])),
        })
    }
    candidates.sort_unstable_by(|x, y| {
        x.total_cost()
            .total_cmp(&y.total_cost())
            .then(x.length.total_cmp(&y.length))
            .then(id(x.keep).cmp(id(y.keep)))
            .then(id(x.remove).cmp(id(y.remove)))
    });
    candidates
}

pub fn decimate(r: Request) -> Result<Report, String> {
    if r.schema_version != 1
        || !id(&r.revision)
        || !(1..=512).contains(&r.max_collapses)
        || r.max_deviation_m.is_some_and(|d| !d.is_finite() || d < 0.)
    {
        return Err("invalid revision or simplification budget".into());
    }
    let mut o = r.object;
    let mut t = edit::validate(&o, r.unit, &r.face_materials)?;
    let target = match (r.target_faces, r.target_ratio) {
        (Some(f), None) if f >= 1 && f <= o.faces.len() => f,
        (None, Some(x)) if x > 0. && x <= 1. => (x * o.faces.len() as f64).ceil() as usize,
        _ => return Err("supply one valid target_faces or target_ratio".into()),
    };
    let mut locked = edit::locked(
        &o,
        &t,
        &r.face_materials,
        &r.protected_edges,
        r.feature_angle_deg,
    )?;
    let mut asset = r
        .attributes
        .map(|fields| {
            attributes::State::prepare(
                fields,
                &o,
                &t,
                &r.face_materials,
                &mut locked,
                r.max_deviation_m,
            )
        })
        .transpose()?;
    let before = edit::quality(&o, &t);
    let source = edit::triangles(&o, r.unit);
    let mut qs = quadrics(&o, &t);
    let mut vertex_map: BTreeMap<_, _> = o
        .vertices
        .iter()
        .map(|v| (v.id.clone(), v.id.clone()))
        .collect();
    let mut face_map: BTreeMap<_, _> = o.faces.iter().map(|f| (f.id.clone(), None)).collect();
    let mut collapses = vec![];
    let mut work = 100_000_000usize;
    let reason = 'reduce: loop {
        if o.faces.len() <= target {
            break "target_reached";
        }
        if collapses.len() >= r.max_collapses {
            break "collapse_budget";
        }
        if o.faces.len() - target < 2 {
            break "topology_or_protection";
        }
        let mut limit_reason = "topology_or_protection";
        for edge in ranked_edges(&o, &t, &qs, &locked, asset.as_ref()) {
            let (a, b, u) = (edge.keep, edge.remove, edge.t);
            let effort = o.faces.len()
                * if r.max_deviation_m.is_some() && asset.is_none() {
                    14 * source.len()
                } else {
                    1
                };
            let Some(rest) = work.checked_sub(effort) else {
                break 'reduce "work_budget";
            };
            work = rest;
            let p = add(t.points[a], mul(sub(t.points[b], t.points[a]), u));
            let Some((candidate, next)) = contract(&o, &t, a, b, p, r.unit) else {
                continue;
            };
            let kept = o.vertices[a].id.clone();
            let removed = o.vertices[b].id.clone();
            if let Some(limit) = r.max_deviation_m {
                let triangles = edit::triangles(&candidate, r.unit);
                if let Some(state) = &mut asset {
                    let Ok(rest) = edit::sample_stats(&source, &triangles, &mut work) else {
                        break 'reduce "work_budget";
                    };
                    if rest.max_m > limit {
                        limit_reason = "sampled_error_limit";
                        continue;
                    }
                    let step = attributes::Step {
                        keep: &kept,
                        remove: &removed,
                        t: u,
                        object: &candidate,
                        topology: &next,
                    };
                    match state.trial(&step, rest, &mut work) {
                        Ok(staged) => state.commit(staged, &candidate),
                        Err("work_budget") => break 'reduce "work_budget",
                        Err(reason) => {
                            limit_reason = reason;
                            continue;
                        }
                    }
                } else if edit::deviation(&source, &triangles).max_m > limit {
                    limit_reason = "sampled_error_limit";
                    continue;
                }
            }
            for dst in vertex_map.values_mut() {
                if *dst == removed {
                    dst.clone_from(&kept)
                }
            }
            collapses.push(Collapse {
                kept,
                removed,
                segment_parameter: u,
                quadric_cost_m2: edge.geometry_cost,
                attribute_cost_m2: edge.attribute_cost,
            });
            let other = qs[b];
            qs[a].add(&other);
            qs.remove(b);
            o = candidate;
            t = next;
            continue 'reduce;
        }
        break limit_reason;
    };
    let mut materials = Materials::new();
    for f in &o.faces {
        face_map.insert(f.id.clone(), Some(f.id.clone()));
        if let Some(m) = r.face_materials.get(&f.id) {
            materials.insert(f.id.clone(), m.clone());
        }
    }
    let after = edit::quality(&o, &t);
    let sampled_deviation = edit::deviation(&source, &edit::triangles(&o, r.unit));
    Ok(Report {
        schema_version: 1,
        unit: r.unit,
        revision: r.revision,
        target_faces: target,
        stop_reason: reason,
        before,
        after,
        locked_vertices: locked,
        attributes: asset.map(|state| state.report),
        vertex_map,
        face_map,
        face_materials: materials,
        collapses,
        sampled_deviation,
        object: o,
    })
}
