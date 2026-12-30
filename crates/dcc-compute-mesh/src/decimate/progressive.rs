//! Stable source slots stay valid until compaction. The queue contains cheap
//! stale entries; a generation changes whenever an endpoint moves or retires.
use super::{attributes, guard::Guard, Collapse, Quadric};
use crate::{
    edit, len, lerp, mul, sub,
    topology::{is_degenerate_triangle, Topology},
    Object, Tri, V,
};
use std::{
    cmp::Ordering,
    collections::{BTreeSet, BinaryHeap},
};

pub(super) struct Changed {
    pub index: usize,
    pub ids: [usize; 3],
    pub points: Tri,
    pub from_removed: bool,
}
pub(super) struct Patch {
    pub old: Vec<usize>,
    pub seam: Option<[(usize, usize, usize); 2]>,
    pub anchor: Option<[(usize, usize); 2]>,
    pub next: Vec<Changed>,
}

struct Entry {
    shape_cost: Option<f64>,
    ends: [usize; 2],
    ranks: [usize; 2],
    generation: [usize; 2],
    cost: f64,
    length: f64,
    geometry: f64,
    contour: Option<f64>,
    texture: Option<f64>,
    topology: Option<f64>,
    attribute: Option<f64>,
    t: f64,
}
impl Ord for Entry {
    fn cmp(&self, b: &Self) -> Ordering {
        b.cost
            .total_cmp(&self.cost)
            .then_with(|| b.length.total_cmp(&self.length))
            .then_with(|| b.ranks.cmp(&self.ranks))
            .then_with(|| b.generation.cmp(&self.generation))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}
impl PartialEq for Entry {
    fn eq(&self, b: &Self) -> bool {
        self.cmp(b) == Ordering::Equal
    }
}
impl Eq for Entry {}

pub(super) struct Mesh {
    points: Vec<V>,
    output_positions: Vec<V>,
    faces: Vec<Option<[usize; 3]>>,
    incident: Vec<Vec<usize>>,
    parent: Vec<usize>,
    locked: Vec<bool>,
    seams: Vec<bool>,
    boundary: Vec<bool>,
    allow_locked_targets: bool,
    rank: Vec<usize>,
    generation: Vec<usize>,
    geometry: Vec<Quadric>,
    contour: Option<Vec<Quadric>>,
    queue: BinaryHeap<Entry>,
    pub collapses: Vec<Collapse>,
    pub crossing_rejections: usize,
    pub texture: Option<super::signal::Metric>,
    guides: super::topology_guides::Guides,
}

impl Mesh {
    pub fn new(
        o: &Object,
        t: &Topology,
        locked: &BTreeSet<String>,
        contour: Option<Vec<Quadric>>,
        request: &super::Request,
        seams: Vec<bool>,
        guides: super::topology_guides::Guides,
    ) -> Self {
        let n = t.points.len();
        let mut boundary = vec![false; n];
        let mut geometry = super::quadrics(o, &t.points);
        if request.simplify_boundary {
            for (&(a, b), adj) in &t.edges {
                if adj.len() != 1 {
                    continue;
                }
                boundary[a] = true;
                boundary[b] = true;
                let tri = o.faces[adj[0]].vertices.map(|i| t.points[i]);
                // The plane normal to the incident triangle through this edge
                // penalizes drift across an open outline, not motion along it.
                let n = crate::cross(edit::normal(tri), sub(t.points[b], t.points[a]));
                let q = Quadric::plane(mul(n, 1. / len(n)), t.points[a], 16.);
                geometry[a].add(&q);
                geometry[b].add(&q);
            }
        }
        let mut incident = vec![vec![]; n];
        for (i, f) in o.faces.iter().enumerate() {
            for v in f.vertices {
                incident[v].push(i);
            }
        }
        let mut rank = vec![0; n];
        for (i, &v) in t.indices.values().enumerate() {
            rank[v] = i;
        }
        Self {
            points: t.points.clone(),
            output_positions: o.vertices.iter().map(|v| v.position).collect(),
            faces: o.faces.iter().map(|f| Some(f.vertices)).collect(),
            incident,
            parent: (0..n).collect(),
            allow_locked_targets: request.allow_locked_targets,
            boundary,
            seams,
            locked: o.vertices.iter().map(|v| locked.contains(&v.id)).collect(),
            rank,
            generation: vec![0; n],
            geometry,
            contour,
            queue: BinaryHeap::new(),
            collapses: vec![],
            crossing_rejections: 0,
            texture: None,
            guides,
        }
    }

    fn pinned(&self, a: usize, b: usize) -> bool {
        self.locked[a] || (self.seams[a] && !self.seams[b])
    }
    fn slots(&self, a: usize, b: usize) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.incident[a].iter().filter_map(move |&i| {
            let f = self.faces[i]?;
            Some((
                i,
                f.iter().position(|&v| v == a)?,
                f.iter().position(|&v| v == b)?,
            ))
        })
    }

    fn enqueue(
        &mut self,
        o: &Object,
        asset: Option<&attributes::State>,
        mut a: usize,
        mut b: usize,
    ) {
        if self.guides.hard(a) || self.guides.hard(b) {
            return;
        }
        if self.seams[a] != self.seams[b] {
            if !self.allow_locked_targets || self.locked[a] || self.locked[b] {
                return;
            }
            if self.seams[b] {
                std::mem::swap(&mut a, &mut b);
            }
        } else if self.locked[a] || self.locked[b] {
            if !self.allow_locked_targets || self.locked[a] == self.locked[b] {
                return;
            }
            if self.locked[b] {
                std::mem::swap(&mut a, &mut b);
            }
        } else if self.rank[a] > self.rank[b] {
            std::mem::swap(&mut a, &mut b);
        }
        // Do not bridge distinct outlines or pull a border into the interior.
        if self.boundary[a] != self.boundary[b] && !(self.locked[a] && self.boundary[a]) {
            return;
        }
        if self.boundary[b] && self.locked[a] {
            return;
        }
        let combined = |planes: &[Quadric]| {
            let mut q = planes[a];
            q.add(&planes[b]);
            q
        };
        let geo = combined(&self.geometry);
        let outline = self.contour.as_deref().map(combined);
        let mut q = geo;
        if let Some(c) = outline {
            q.add(&c);
        }
        let appearance = self.texture.as_ref().map(|m| m.quadric(a, b));
        if let Some(m) = appearance {
            q.add(&m);
        }
        let t = if self.pinned(a, b) {
            0.
        } else {
            q.segment_parameter(self.points[a], self.points[b])
        };
        let p = lerp(self.points[a], self.points[b], t);
        let homogeneous = [p[0], p[1], p[2], 1.];
        let cost = |q: Quadric| q.evaluate(homogeneous, homogeneous).max(0.);
        let geometry = cost(geo);
        let contour = outline.map(cost);
        let slot = if self.seams[a] {
            self.slots(a, b).next()
        } else {
            None
        };
        let attribute = asset.map(|s| s.penalty(o, [a, b], p, t, slot));
        let length = len(sub(self.points[a], self.points[b]));
        let texture = appearance
            .zip(self.texture.as_ref())
            .map(|(m, s)| cost(m) + s.edge(a, b, t));
        let topology = self.guides.edge_cost(a, b);
        let cost = geometry
            + contour.unwrap_or_default()
            + attribute.unwrap_or_default()
            + texture.unwrap_or_default()
            + topology.unwrap_or_default();
        self.queue.push(Entry {
            shape_cost: None,
            ends: [a, b],
            ranks: [self.rank[a], self.rank[b]],
            generation: [self.generation[a], self.generation[b]],
            cost,
            length,
            geometry,
            contour,
            texture,
            topology,
            attribute,
            t,
        });
    }

    fn rebuild(&mut self, o: &Object, asset: Option<&attributes::State>) {
        self.queue.clear();
        // An open edge may have only the descending incidence. Interior
        // chords with two boundary endpoints fail the link test below.
        for i in 0..self.faces.len() {
            if let Some(f) = self.faces[i] {
                for j in 0..3 {
                    let (a, b) = (f[j], f[(j + 1) % 3]);
                    if a < b || (self.boundary[a] && self.boundary[b]) {
                        self.enqueue(o, asset, a, b);
                    }
                }
            }
        }
    }

    fn patch(&self, [a, b]: [usize; 2], p: V) -> Option<Patch> {
        let mut old = self.incident[a].clone();
        old.extend_from_slice(&self.incident[b]);
        old.sort_unstable();
        old.dedup();
        let mut next = Vec::with_capacity(old.len());
        let mut neighbors = [BTreeSet::new(), BTreeSet::new()];
        let mut unique = BTreeSet::new();
        for &index in &old {
            let f = self.faces[index]?;
            for (i, x) in [a, b].into_iter().enumerate() {
                if f.contains(&x) {
                    neighbors[i].extend(f.into_iter().filter(|v| *v != x));
                }
            }
            if f.contains(&a) && f.contains(&b) {
                continue;
            }
            let ids = f.map(|v| if v == b { a } else { v });
            let mut key = ids;
            key.sort_unstable();
            if !unique.insert(key) {
                return None;
            }
            let points = ids.map(|v| if v == a { p } else { self.points[v] });
            let [x, y, z] = points;
            if is_degenerate_triangle(x, y, z)
                || !edit::preserves_orientation(f.map(|v| self.points[v]), points)
            {
                return None;
            }
            next.push(Changed {
                index,
                ids,
                points,
                from_removed: f.contains(&b),
            });
        }
        // Two opposite vertices for an interior edge, one on a border.
        // Reject interior chords between boundary vertices and the last
        // triangle of any connected component.
        let count = if self.boundary[a] && self.boundary[b] {
            1
        } else {
            2
        };
        if next.is_empty()
            || old.len() != next.len() + count
            || neighbors[0].intersection(&neighbors[1]).count() != count
        {
            return None;
        }
        // Anchored contractions do not touch the other side of a seam.
        // Keep the two old corner slots to identify the incoming chart.
        let anchor = if self.pinned(a, b) {
            old.retain(|&i| self.faces[i].unwrap().contains(&b));
            next.retain(|f| self.faces[f.index].unwrap().contains(&b));
            let edge_corners: Vec<_> = old
                .iter()
                .filter_map(|&i| self.faces[i]?.iter().position(|&v| v == a).map(|j| (i, j)))
                .collect();
            if next.is_empty() {
                return None;
            }
            Some(edge_corners.try_into().ok()?)
        } else {
            None
        };
        let seam = if self.seams[a] && self.seams[b] {
            Some(self.slots(a, b).collect::<Vec<_>>().try_into().ok()?)
        } else {
            None
        };
        Some(Patch {
            old,
            next,
            anchor,
            seam,
        })
    }

    fn commit(&mut self, [a, b]: [usize; 2], p: V, patch: Patch) {
        for i in patch.old {
            let f = self.faces[i].take().expect("live incidence");
            for v in f {
                self.incident[v].retain(|&j| j != i);
            }
        }
        for Changed { index, ids, .. } in patch.next {
            self.faces[index] = Some(ids);
            for v in ids {
                self.incident[v].push(index);
            }
        }
        if let Some(s) = &mut self.texture {
            s.merge(a, b);
        }
        self.parent[b] = a;
        self.points[a] = p;
        for q in std::iter::once(&mut self.geometry).chain(self.contour.as_mut()) {
            let other = q[b];
            q[a].add(&other);
        }
        self.generation[a] += 1;
        self.generation[b] += 1;
    }

    pub fn reduce(
        &mut self,
        r: &super::Request,
        target: usize,
        asset: &mut Option<attributes::State>,
        mut guard: Option<Guard>,
        plan: &mut Option<super::character::Plan>,
    ) -> &'static str {
        let o = &r.object;
        let mut work = 1_000_000_000usize;
        let mut last_rebuild = 0;
        let mut remaining = o.faces.len() - target;
        if remaining == 0 {
            return "target_reached";
        }
        self.rebuild(o, asset.as_ref());
        let mut reason = "topology_or_protection";
        let mut limited = false;
        loop {
            if remaining == 0 {
                return "target_reached";
            }
            if self.collapses.len() >= r.max_collapses {
                return "collapse_budget";
            }
            if remaining < 2 && !r.simplify_boundary {
                return "topology_or_protection";
            }
            let Some(mut entry) = self.queue.pop() else {
                // A previously rejected edge can become legal after a change
                // in its one-ring even if neither endpoint moved.
                if last_rebuild == self.collapses.len() {
                    if !limited {
                        return reason;
                    }
                    if !plan.as_mut().is_some_and(|p| p.release()) {
                        return "region_floor";
                    }
                    limited = false;
                }
                last_rebuild = self.collapses.len();
                self.rebuild(o, asset.as_ref());
                continue;
            };
            let [a, b] = entry.ends;
            if entry.generation != [self.generation[a], self.generation[b]] {
                continue;
            }
            if remaining == 1 && !(self.boundary[a] && self.boundary[b]) {
                continue;
            }
            let count = if self.boundary[a] && self.boundary[b] {
                1
            } else {
                2
            };
            if plan.as_ref().is_some_and(|p| !p.permits(b, count)) {
                limited = true;
                continue;
            }
            let size = self.incident[a].len() + self.incident[b].len();
            let Some(left) = work.checked_sub(size.saturating_mul(size)) else {
                return "work_budget";
            };
            work = left;
            let p = lerp(self.points[a], self.points[b], entry.t);
            let output = if self.pinned(a, b) {
                self.output_positions[a]
            } else {
                mul(p, 1. / r.unit.scale())
            };
            let p = mul(output, r.unit.scale());
            let Some(patch) = self.patch([a, b], p) else {
                continue;
            };
            if let Some(limit) = r.topology_min_angle_deg {
                let creates_new_sliver = patch.next.iter().any(|face| {
                    let old = self.faces[face.index]
                        .expect("live incidence")
                        .map(|i| self.points[i]);
                    let before = edit::min_angle(old);
                    let after = edit::min_angle(face.points);
                    after + 1e-9 < limit && before + 1e-9 >= limit
                });
                if creates_new_sliver {
                    reason = "topology_min_angle";
                    continue;
                }
            }
            // Pay for the shape calculation only when a live, legal edge
            // reaches the front. Requeue at most once per endpoint generation.
            if r.shape_weight > 0. && entry.shape_cost.is_none() {
                let loss = patch
                    .next
                    .iter()
                    .map(|face| {
                        let old = self.faces[face.index]
                            .expect("live incidence")
                            .map(|i| self.points[i]);
                        shape_loss(old, face.points)
                    })
                    .fold(0., f64::max);
                let extra = r.shape_weight * entry.length * entry.length * loss;
                entry.shape_cost = Some(extra);
                if extra > 0. {
                    entry.cost += extra;
                    self.queue.push(entry);
                    continue;
                }
            }
            let keep = &o.vertices[a].id;
            let remove = &o.vertices[b].id;
            let step = attributes::Step {
                object: o,
                patch: &patch,
                keep,
                remove,
                t: entry.t,
                ends: entry.ends,
                point: p,
            };
            let mut attempt = || -> Result<(), &'static str> {
                let change = if let Some(g) = guard.as_ref() {
                    let next: Vec<_> = patch.next.iter().map(|f| (f.index, f.points)).collect();
                    Some(g.trial(&patch.old, &next, &mut work, "sampled_error_limit")?)
                } else {
                    None
                };
                if let Some(state) = asset.as_mut() {
                    state.apply(&step, &mut work)?;
                }
                if let (Some(g), Some(assignment)) = (&mut guard, change) {
                    g.commit(&patch.old, assignment);
                }
                Ok(())
            };
            match attempt() {
                Err("work_budget") => return "work_budget",
                Err(msg) => {
                    if msg == "layer_crossing" {
                        self.crossing_rejections += 1;
                    }
                    reason = msg;
                    continue;
                }
                Ok(()) => {}
            }
            debug_assert_eq!(count, patch.old.len() - patch.next.len());
            if let Some(budget) = plan.as_mut() {
                budget.charge(b, count);
            }
            remaining -= count;
            self.output_positions[a] = output;
            self.commit([a, b], p, patch);
            self.collapses.push(Collapse {
                kept: keep.clone(),
                removed: remove.clone(),
                segment_parameter: entry.t,
                quadric_cost_m2: entry.geometry,
                attribute_cost_m2: entry.attribute,
                silhouette_cost_m2: entry.contour,
                texture_cost_m2: entry.texture,
                topology_cost_m2: entry.topology,
                shape_cost_m2: entry.shape_cost,
            });
            reason = "topology_or_protection";
            if self.queue.len() > o.faces.len() * 4 {
                last_rebuild = self.collapses.len();
                self.rebuild(o, asset.as_ref());
            } else {
                for k in 0..self.incident[a].len() {
                    let f = self.faces[self.incident[a][k]].expect("live face");
                    let j = f.iter().position(|&v| v == a).unwrap();
                    self.enqueue(o, asset.as_ref(), a, f[(j + 1) % 3]);
                    let prev = f[(j + 2) % 3];
                    if self.boundary[a] && self.boundary[prev] {
                        self.enqueue(o, asset.as_ref(), a, prev);
                    }
                }
            }
        }
    }

    pub fn compact(&mut self, o: &Object) -> (Object, std::collections::BTreeMap<String, String>) {
        let mut index = vec![0; o.vertices.len()];
        let mut out = Object {
            id: o.id.clone(),
            transform_determinant: o.transform_determinant,
            vertices: Vec::new(),
            faces: Vec::new(),
        };
        let mut map = std::collections::BTreeMap::new();
        for (i, v) in o.vertices.iter().enumerate() {
            let mut root = i;
            while self.parent[root] != root {
                self.parent[root] = self.parent[self.parent[root]];
                root = self.parent[root];
            }
            map.insert(v.id.clone(), o.vertices[root].id.clone());
            if root == i {
                index[i] = out.vertices.len();
                let mut vertex = v.clone();
                vertex.position = self.output_positions[i];
                out.vertices.push(vertex);
            }
        }
        for (f, ids) in o.faces.iter().zip(&self.faces) {
            if let Some(ids) = ids {
                let mut face = f.clone();
                face.vertices = ids.map(|v| index[v]);
                out.faces.push(face);
            }
        }
        (out, map)
    }

    pub fn topology_audit(&self) -> super::topology_guides::Audit {
        self.guides.audit.clone()
    }
}

// Normalized mean-ratio quality. A motion that leaves quality unchanged
// or improves it never earns an additional penalty.
fn quality([a, b, c]: Tri) -> f64 {
    let lens = [sub(a, b), sub(b, c), sub(c, a)];
    let sum = lens.into_iter().map(|d| crate::dot(d, d)).sum::<f64>();
    2. * 3.0_f64.sqrt() * len(crate::cross(lens[0], lens[1])) / sum
}

fn shape_loss(old: Tri, next: Tri) -> f64 {
    let before = quality(old);
    let after = quality(next);
    ((before - after).max(0.) * (1. - after)).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loss_only_penalizes_worsening_and_is_scale_invariant() {
        let regular = [[0., 0., 0.], [1., 0., 0.], [0.5, 3.0_f64.sqrt() / 2., 0.]];
        let narrow = [regular[0], regular[1], [0.5, 0.01, 0.]];
        assert_eq!(shape_loss(regular, regular), 0.);
        assert_eq!(shape_loss(narrow, regular), 0.);
        let loss = shape_loss(regular, narrow);
        assert!(loss > 0.8);
        assert!(
            (loss - shape_loss(regular.map(|v| mul(v, 10.)), narrow.map(|v| mul(v, 10.)))).abs()
                < 1e-12
        );
    }

    #[test]
    fn minimum_angle_is_a_local_quality_measure() {
        let regular = [[0., 0., 0.], [1., 0., 0.], [0.5, 3.0_f64.sqrt() / 2., 0.]];
        let narrow = [regular[0], regular[1], [0.5, 0.01, 0.]];
        assert!((edit::min_angle(regular) - 60.).abs() < 1e-10);
        assert!(edit::min_angle(narrow) < 10.);
    }
}
