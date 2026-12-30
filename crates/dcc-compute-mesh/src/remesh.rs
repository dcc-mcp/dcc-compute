//! Small, immutable manifold patch edits with explicit geometric guards.
use crate::{
    add, dot,
    edit::{self, Materials},
    len, mul, sub,
    topology::{edge, id, Edge, Topology},
    Object, Tri, Unit, Vertex, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object: Object,
    pub target_edge_m: f64,
    pub max_deviation_m: f64,
    pub feature_angle_deg: f64,
    pub max_operations: usize,
    pub selected_faces: Vec<String>,
    #[serde(default)]
    pub protected_edges: Vec<[String; 2]>,
    #[serde(default)]
    pub face_materials: Materials,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object: Object,
    pub before: edit::Quality,
    pub after: edit::Quality,
    pub sampled_deviation: edit::Deviation,
    pub locked_vertices: BTreeSet<String>,
    pub source_faces: BTreeMap<String, BTreeSet<String>>,
    pub face_materials: Materials,
    pub operations: Vec<Change>,
    pub stop_reason: &'static str,
}
#[derive(Debug, Serialize)]
pub struct Change {
    kind: &'static str,
    input_ids: Vec<String>,
    output_id: Option<String>,
}
#[derive(Clone)]
struct Patch {
    o: Object,
    source: BTreeMap<String, BTreeSet<String>>,
}
struct Reference {
    faces: Vec<Tri>,
    face_by_id: BTreeMap<String, usize>,
    locked: BTreeSet<String>,
    unit: Unit,
    target: f64,
    limit: f64,
}
impl Reference {
    fn project(&self, p: V, patch: &Patch, adjacent: &[usize]) -> V {
        // Restrict to the original triangles of this fan. Never project to a
        // disconnected sheet just because it happens to be close in space.
        let mut best = (f64::INFINITY, p);
        for &fi in adjacent {
            for source in &patch.source[&patch.o.faces[fi].id] {
                let tri = self.faces[self.face_by_id[source]];
                let q = crate::correspondence::project_valid_triangle(p, tri);
                let d = len(sub(q, p));
                if d < best.0 {
                    best = (d, q)
                }
            }
        }
        best.1
    }

    fn accept(&self, o: &Object, baseline: f64, budget: &mut usize) -> Option<Topology> {
        let t = Topology::new(o, self.unit).ok()?;
        if edit::quality(o, &t).min_angle_deg + 1e-9 < baseline {
            return None;
        }
        let work = 14 * self.faces.len() * o.faces.len();
        if *budget < work {
            *budget = 0;
            return None;
        }
        *budget -= work;
        (edit::deviation(&self.faces, &edit::triangles(o, self.unit)).max_m <= self.limit)
            .then_some(t)
    }
}
fn directed(tri: [usize; 3], (a, b): Edge) -> [usize; 3] {
    for j in 0..3 {
        if edge(tri[j], tri[(j + 1) % 3]) == (a, b) {
            return [tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3]];
        }
    }
    unreachable!("validated incidence")
}
fn split(p: &Patch, t: &Topology, e: Edge, id: &str, r: &Reference) -> Option<Patch> {
    let mut q = p.clone();
    let k = q.o.vertices.len();
    let pt = mul(add(t.points[e.0], t.points[e.1]), 0.5);
    let pt = r.project(pt, p, &t.edges[&e]);
    q.o.vertices.push(Vertex {
        id: id.into(),
        position: mul(pt, 1. / r.unit.scale()),
    });
    for &fi in &t.edges[&e] {
        let f = &mut q.o.faces[fi];
        let [a, b, c] = directed(f.vertices, e);
        let old = [a, b, c].map(|i| t.points[i]);
        if !edit::preserves_orientation(old, [old[0], pt, old[2]])
            || !edit::preserves_orientation(old, [pt, old[1], old[2]])
        {
            return None;
        }
        f.vertices = [a, k, c];
        let mut second = f.clone();
        second.vertices = [k, b, c];
        second.id = format!("{id}-f{fi}");
        q.source.insert(second.id.clone(), q.source[&f.id].clone());
        q.o.faces.push(second);
    }
    Some(q)
}
fn flip(p: &Patch, t: &Topology, e: Edge) -> Option<Patch> {
    let [i, j] = t.edges[&e][..] else { return None };
    let [a, b, c] = directed(p.o.faces[i].vertices, e);
    let [_, _, d] = directed(p.o.faces[j].vertices, e);
    if t.edges.contains_key(&edge(c, d)) {
        return None;
    }
    let old = [[a, b, c], [b, a, d]];
    let new = [[c, d, b], [d, c, a]];
    let points = |v: [usize; 3]| v.map(|x| t.points[x]);
    let angle = |pair: [[usize; 3]; 2]| {
        pair.map(|v| edit::min_angle(points(v)))
            .into_iter()
            .fold(180., f64::min)
    };
    if angle(new) <= angle(old) + 1e-7
        || !(0..2).all(|k| edit::preserves_orientation(points(old[k]), points(new[k])))
    {
        return None;
    }
    let mut q = p.clone();
    let mut tags = q.source[&p.o.faces[i].id].clone();
    tags.extend(q.source[&p.o.faces[j].id].iter().cloned());
    for (fi, ids) in [i, j].into_iter().zip(new) {
        q.o.faces[fi].vertices = ids;
        q.source.insert(p.o.faces[fi].id.clone(), tags.clone());
    }
    Some(q)
}
fn relax(p: &Patch, t: &Topology, v: usize, r: &Reference) -> Option<Patch> {
    let mut sum = [0.; 3];
    let mut count = 0;
    let mut adjacent = BTreeSet::new();
    for (&(a, b), uses) in &t.edges {
        if v == a || v == b {
            sum = add(sum, t.points[if v == a { b } else { a }]);
            count += 1;
            adjacent.extend(uses.iter().copied());
        }
    }
    let fan: Vec<_> = adjacent.into_iter().collect();
    let pos = t.points[v];
    let tri = |i: usize, x: V| {
        p.o.faces[i]
            .vertices
            .map(|j| if j == v { x } else { t.points[j] })
    };
    let normal = fan
        .iter()
        .fold([0.; 3], |a, &i| add(a, edit::normal(tri(i, pos))));
    if len(normal) <= 1e-24 {
        return None;
    }
    let n = mul(normal, 1. / len(normal));
    let delta = sub(mul(sum, 1. / count as f64), pos);
    let moved = add(pos, mul(sub(delta, mul(n, dot(n, delta))), 0.5));
    let point = r.project(moved, p, &fan);
    if len(sub(point, pos)) < r.target * 1e-6 {
        return None;
    }
    let worst = |x| {
        fan.iter()
            .map(|&i| edit::min_angle(tri(i, x)))
            .fold(180., f64::min)
    };
    if worst(point) <= worst(pos) + 1e-6
        || fan
            .iter()
            .any(|&i| !edit::preserves_orientation(tri(i, pos), tri(i, point)))
    {
        return None;
    }
    let mut q = p.clone();
    q.o.vertices[v].position = mul(point, 1. / r.unit.scale());
    Some(q)
}

pub fn remesh(r: Request) -> Result<Report, String> {
    if r.schema_version != 1
        || !id(&r.revision)
        || !r.target_edge_m.is_finite()
        || r.target_edge_m <= 0.
        || !r.max_deviation_m.is_finite()
        || r.max_deviation_m < 0.
        || !(1..=64).contains(&r.max_operations)
        || r.object.faces.len() > 512
        || r.selected_faces.is_empty()
    {
        return Err("invalid patch, revision or budget".into());
    }
    let mut t = edit::validate(&r.object, r.unit, &r.face_materials)?;
    let mut locked = edit::locked(
        &r.object,
        &t,
        &r.face_materials,
        &r.protected_edges,
        r.feature_angle_deg,
        true,
    )?;
    let mut selected: BTreeSet<_> = r.selected_faces.iter().collect();
    if selected.len() != r.selected_faces.len() {
        return Err("duplicate face selection".into());
    }
    for f in &r.object.faces {
        if !selected.remove(&f.id) {
            locked.extend(f.vertices.map(|v| r.object.vertices[v].id.clone()))
        }
    }
    if !selected.is_empty() {
        return Err("unknown selected face".into());
    }
    let occupied: BTreeSet<_> = r
        .object
        .vertices
        .iter()
        .map(|v| v.id.as_str())
        .chain(r.object.faces.iter().map(|f| f.id.as_str()))
        .filter_map(|name| {
            name.strip_prefix("remesh-")?
                .split('-')
                .next()?
                .parse::<usize>()
                .ok()
        })
        .collect();
    let generation = (0..=occupied.len())
        .find(|i| !occupied.contains(i))
        .expect("one spare prefix");
    let source = r
        .object
        .faces
        .iter()
        .map(|f| (f.id.clone(), BTreeSet::from([f.id.clone()])))
        .collect();
    let reference = Reference {
        faces: edit::triangles(&r.object, r.unit),
        face_by_id: r
            .object
            .faces
            .iter()
            .enumerate()
            .map(|(i, f)| (f.id.clone(), i))
            .collect(),
        locked,
        unit: r.unit,
        target: r.target_edge_m,
        limit: r.max_deviation_m,
    };
    let mut p = Patch {
        o: r.object,
        source,
    };
    let before = edit::quality(&p.o, &t);
    let mut operations = vec![];
    let mut budget = 80_000_000usize;
    let mut attempts = 0;
    let reason = 'passes: loop {
        if operations.len() >= r.max_operations {
            break "operation_budget";
        }
        let baseline = edit::quality(&p.o, &t).min_angle_deg;
        let free = |v: usize| !reference.locked.contains(&p.o.vertices[v].id);
        let mut edges: Vec<_> = t
            .edges
            .iter()
            .filter(|&(&(a, b), uses)| uses.len() == 2 && free(a) && free(b))
            .map(|(&(a, b), _)| ((a, b), len(sub(t.points[a], t.points[b]))))
            .collect();
        edges.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut proposals = Vec::new();
        for &(e, l) in &edges {
            if l > reference.target * 4. / 3. {
                proposals.push(("split", e))
            }
        }
        for &(e, l) in edges.iter().rev() {
            if l < reference.target * 0.8 {
                proposals.push(("collapse", e))
            }
        }
        for &(e, _) in &edges {
            if t.edges[&e]
                .iter()
                .all(|&i| p.o.faces[i].vertices.iter().all(|&v| free(v)))
            {
                proposals.push(("flip", e))
            }
        }
        for i in 0..p.o.vertices.len() {
            if free(i) {
                proposals.push(("relax", (i, i)))
            }
        }
        for (kind, (a, b)) in proposals {
            if budget == 0 || attempts >= 4096 {
                break 'passes "work_budget";
            }
            attempts += 1;
            let next_id = format!("remesh-{generation}-{}", operations.len());
            let next = match kind {
                "split" => split(&p, &t, (a, b), &next_id, &reference),
                "collapse" => {
                    let pos = reference.project(
                        mul(add(t.points[a], t.points[b]), 0.5),
                        &p,
                        &t.edges[&(a, b)],
                    );
                    crate::decimate::contract(&p.o, &t, a, b, pos, r.unit).map(|(o, _)| {
                        let mut source = p.source.clone();
                        for &fi in &t.edges[&(a, b)] {
                            source.remove(&p.o.faces[fi].id);
                        }
                        Patch { o, source }
                    })
                }
                "flip" => flip(&p, &t, (a, b)),
                _ => relax(&p, &t, a, &reference),
            };
            let Some(next) = next else { continue };
            let Some(validated) = reference.accept(&next.o, baseline, &mut budget) else {
                continue;
            };
            let kept = p.o.vertices[a].id.clone();
            operations.push(Change {
                kind,
                input_ids: if a == b {
                    vec![kept.clone()]
                } else {
                    vec![kept.clone(), p.o.vertices[b].id.clone()]
                },
                output_id: match kind {
                    "split" => Some(next_id),
                    "flip" => None,
                    _ => Some(kept),
                },
            });
            p = next;
            t = validated;
            continue 'passes;
        }
        break "no_eligible_improvement";
    };
    let mut face_materials = Materials::new();
    for (f, src) in &p.source {
        if let Some(m) = r.face_materials.get(src.first().unwrap()) {
            face_materials.insert(f.clone(), m.clone());
        }
    }
    let after = edit::quality(&p.o, &t);
    let sampled_deviation = edit::deviation(&reference.faces, &edit::triangles(&p.o, r.unit));
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        unit: r.unit,
        before,
        after,
        object: p.o,
        operations,
        stop_reason: reason,
        source_faces: p.source,
        face_materials,
        sampled_deviation,
        locked_vertices: reference.locked,
    })
}
