//! Semantic edge-flow and joint-loop guidance for character reduction.
//!
//! Adapters describe authored lines by stable vertex IDs. The reducer only
//! consumes edge penalties and hard pins, so the capability remains host
//! neutral and deterministic.

use super::character::Policy;
use crate::{
    edit,
    topology::{edge, Topology},
    Object,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize)]
pub struct Audit {
    pub semantic_lines: usize,
    pub joint_loops: usize,
    pub authored_edges: usize,
    pub flow_edges: usize,
    pub global_flow_edges: usize,
    pub singularities: usize,
    pub symmetric_pairs: usize,
    pub hard_vertices: usize,
}

pub(super) struct Guides {
    edge_cost: BTreeMap<(usize, usize), f64>,
    hard_vertices: BTreeSet<usize>,
    pub audit: Audit,
}

fn unit(v: crate::V) -> Option<crate::V> {
    let n = crate::len(v);
    (n > 1e-12).then(|| crate::mul(v, 1. / n))
}

// Each triangle contributes one angle per corner, regardless of how
// many of its edges lie on an open boundary.
fn irregularity(o: &Object, t: &Topology) -> Vec<f64> {
    let n = t.points.len();
    let mut degree = vec![0usize; n];
    let mut border = vec![false; n];
    let mut sum = vec![0.; n];
    for (&(a, b), adj) in &t.edges {
        for i in [a, b] {
            degree[i] += 1;
            border[i] |= adj.len() == 1;
        }
    }
    for face in &o.faces {
        let p = face.vertices.map(|i| t.points[i]);
        for (j, &i) in face.vertices.iter().enumerate() {
            let x = crate::sub(p[(j + 1) % 3], p[j]);
            let y = crate::sub(p[(j + 2) % 3], p[j]);
            sum[i] += crate::len(crate::cross(x, y)).atan2(crate::dot(x, y));
        }
    }
    (0..n)
        .map(|i| {
            let (valence, angle) = if border[i] {
                (4., std::f64::consts::PI)
            } else {
                (6., std::f64::consts::TAU)
            };
            ((degree[i] as f64 - valence).abs() / valence + (sum[i] - angle).abs() / angle).min(2.)
        })
        .collect()
}

fn mirror_map(t: &Topology, plane: [f64; 4]) -> Result<Vec<Option<usize>>, String> {
    let [x, y, z, d] = plane;
    let magnitude = crate::len([x, y, z]);
    let offset = d / magnitude;
    if !magnitude.is_finite() || magnitude <= 1e-12 || !offset.is_finite() || offset.abs() > 1e20 {
        return Err("invalid symmetry plane".into());
    }
    let normal = crate::mul([x, y, z], 1. / magnitude);
    const TOLERANCE_M: f64 = 1e-4;
    // The accepted coordinate range divided by the cell size can exceed i64.
    let cell = |p: crate::V| p.map(|v| (v / TOLERANCE_M).floor() as i128);
    let mut grid = BTreeMap::new();
    for (i, &p) in t.points.iter().enumerate() {
        grid.entry(cell(p)).or_insert_with(Vec::new).push(i);
    }
    let mut closest = vec![None; t.points.len()];
    let mut work = 32_000_000usize;
    for (i, &p) in t.points.iter().enumerate() {
        let distance = crate::dot(normal, p) + offset;
        let q = crate::sub(p, crate::mul(normal, 2. * distance));
        let [a, b, c] = cell(q);
        let mut best = f64::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(ids) = grid.get(&[a + dx, b + dy, c + dz]) {
                        work = work
                            .checked_sub(ids.len())
                            .ok_or("symmetry work budget exceeded")?;
                        for &j in ids {
                            let error = crate::len(crate::sub(q, t.points[j]));
                            if error < best && error <= TOLERANCE_M {
                                best = error;
                                closest[i] = Some(j);
                            }
                        }
                    }
                }
            }
        }
    }
    // A nearest point shared by multiple candidates cannot represent
    // multiple pairs. Keep centre-line vertices as self matches.
    Ok(closest
        .iter()
        .enumerate()
        .map(|(i, other)| other.filter(|&j| closest[j] == Some(i)))
        .collect())
}

impl Guides {
    pub fn build(o: &Object, t: &Topology, policy: Option<&Policy>) -> Result<Self, String> {
        let Some(policy) = policy else {
            return Ok(Self {
                edge_cost: BTreeMap::new(),
                hard_vertices: BTreeSet::new(),
                audit: Audit {
                    semantic_lines: 0,
                    joint_loops: 0,
                    authored_edges: 0,
                    flow_edges: 0,
                    global_flow_edges: 0,
                    singularities: 0,
                    symmetric_pairs: 0,
                    hard_vertices: 0,
                },
            });
        };
        if !(0.0..=1e6).contains(&policy.edge_flow_weight)
            || !(0.0..=1e6).contains(&policy.global_flow_weight)
            || !(0.0..=1e6).contains(&policy.singularity_weight)
            || !(0.0..=1e6).contains(&policy.symmetry_weight)
            || !(0.0..=1e6).contains(&policy.joint_loop_weight)
        {
            return Err("invalid topology guide weight".into());
        }
        let mut edge_cost = BTreeMap::new();
        let mut hard_vertices = BTreeSet::new();
        let mut authored_edges = 0;
        let mut add_line =
            |line: &super::character::GuideLine, scale: f64| -> Result<usize, String> {
                if line.vertices.len() < if line.closed { 3 } else { 2 }
                    || !line.weight.is_finite()
                    || line.weight < 0.0
                    || line.weight > 1e6
                {
                    return Err("invalid topology guide line".into());
                }
                let ids: Vec<_> = line
                    .vertices
                    .iter()
                    .map(|id| t.index(id))
                    .collect::<Result<_, _>>()?;
                let pairs = ids
                    .windows(2)
                    .map(|w| (w[0], w[1]))
                    .chain(line.closed.then_some((*ids.last().unwrap(), ids[0])));
                let mut count = 0;
                for (a, b) in pairs {
                    let key = edge(a, b);
                    if !t.edges.contains_key(&key) {
                        return Err("topology guide contains a non-edge".into());
                    }
                    let length = crate::len(crate::sub(t.points[a], t.points[b]));
                    *edge_cost.entry(key).or_insert(0.0) += scale * line.weight * length * length;
                    count += 1;
                }
                if line.hard {
                    hard_vertices.extend(ids);
                }
                Ok(count)
            };
        for line in &policy.semantic_lines {
            authored_edges += add_line(line, 1.0)?;
        }
        for line in &policy.joint_loops {
            authored_edges += add_line(line, policy.joint_loop_weight)?;
        }

        // Keep a soft neighborhood around a joint loop so that a single
        // authored segment does not become an isolated surviving edge.
        if policy.joint_loop_weight > 0.0 {
            let loop_vertices: BTreeSet<_> = policy
                .joint_loops
                .iter()
                .flat_map(|line| line.vertices.iter().filter_map(|id| t.index(id).ok()))
                .collect();
            for &key in t.edges.keys() {
                if loop_vertices.contains(&key.0) || loop_vertices.contains(&key.1) {
                    let length = crate::len(crate::sub(t.points[key.0], t.points[key.1]));
                    *edge_cost.entry(key).or_insert(0.0) +=
                        policy.joint_loop_weight * 0.25 * length * length;
                }
            }
        }

        let irregular = if policy.singularity_weight > 0. {
            irregularity(o, t)
        } else {
            Vec::new()
        };
        let singularities = irregular.iter().filter(|&&x| x > 0.35).count();
        let mirror = if policy.symmetry_weight > 0. {
            mirror_map(t, policy.symmetry_plane.unwrap_or([1., 0., 0., 0.]))?
        } else {
            Vec::new()
        };
        let symmetric_pairs = mirror
            .iter()
            .enumerate()
            .filter(|(i, j)| j.is_some_and(|v| v > *i))
            .count();
        let mut flow_edges = 0;
        let mut global_flow_edges = 0;
        if policy.edge_flow_weight > 0.
            || policy.global_flow_weight > 0.
            || !irregular.is_empty()
            || !mirror.is_empty()
        {
            for (&key, adj) in &t.edges {
                let (a, b) = key;
                let segment = crate::sub(t.points[a], t.points[b]);
                let squared = crate::dot(segment, segment);
                let mut cost = 0.;
                if !irregular.is_empty() {
                    cost += policy.singularity_weight * (irregular[a] + irregular[b]) * 0.5;
                }
                if !mirror.is_empty() {
                    if let (Some(ma), Some(mb)) = (mirror[a], mirror[b]) {
                        if !t.edges.contains_key(&edge(ma, mb)) {
                            cost += policy.symmetry_weight;
                        }
                    }
                }
                if let &[left, right] = adj.as_slice() {
                    let opposite = |index: usize| {
                        o.faces[index]
                            .vertices
                            .into_iter()
                            .find(|&v| v != a && v != b)
                            .expect("valid triangle")
                    };
                    let x = unit(crate::sub(t.points[opposite(left)], t.points[a]));
                    let y = unit(crate::sub(t.points[opposite(right)], t.points[b]));
                    let continuity = x.zip(y).map_or(0., |(x, y)| crate::dot(x, y).abs());
                    if policy.edge_flow_weight > 0. && continuity >= 0.82 {
                        let normal =
                            |i: usize| unit(edit::normal(o.faces[i].vertices.map(|v| t.points[v])));
                        let bend = normal(left)
                            .zip(normal(right))
                            .map_or(1., |(x, y)| (1. - crate::dot(x, y).abs()).clamp(0., 1.));
                        cost += policy.edge_flow_weight * continuity * (1. - 0.5 * bend);
                        flow_edges += 1;
                    }
                    if policy.global_flow_weight > 0. && continuity >= 0.65 {
                        cost += policy.global_flow_weight * continuity;
                        global_flow_edges += 1;
                    }
                }
                if cost > 0. {
                    *edge_cost.entry(key).or_default() += cost * squared;
                }
            }
        }
        let hard_count = hard_vertices.len();
        Ok(Self {
            edge_cost,
            hard_vertices,
            audit: Audit {
                semantic_lines: policy.semantic_lines.len(),
                joint_loops: policy.joint_loops.len(),
                authored_edges,
                flow_edges,
                global_flow_edges,
                singularities,
                symmetric_pairs,
                hard_vertices: hard_count,
            },
        })
    }

    pub(super) fn edge_cost(&self, a: usize, b: usize) -> Option<f64> {
        self.edge_cost.get(&edge(a, b)).copied()
    }
    pub(super) fn hard(&self, i: usize) -> bool {
        self.hard_vertices.contains(&i)
    }
    pub(super) fn hard_vertices(&self) -> impl Iterator<Item = usize> + '_ {
        self.hard_vertices.iter().copied()
    }
}
