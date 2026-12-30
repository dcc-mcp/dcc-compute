//! Optional component budgets. Hosts assign semantic roles to stable IDs.
//! Nothing in the kernel depends on node names, a file format or a rig convention.
use super::attributes::State;
use crate::{dot, edit, len, mul, topology::Topology, Object};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(default)]
    pub parts: BTreeMap<String, Part>,
    /// Allow paired motion of two-sided interior seams only.
    #[serde(default)]
    pub simplify_seams: bool,
    #[serde(default)]
    pub layer_distance_m: f64,
    #[serde(default)]
    pub edge_flow_weight: f64,
    #[serde(default)]
    pub global_flow_weight: f64,
    #[serde(default)]
    pub singularity_weight: f64,
    #[serde(default)]
    pub symmetry_weight: f64,
    #[serde(default)]
    pub symmetry_plane: Option<[f64; 4]>,
    #[serde(default)]
    pub joint_loop_weight: f64,
    #[serde(default)]
    pub semantic_lines: Vec<GuideLine>,
    #[serde(default)]
    pub joint_loops: Vec<GuideLine>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GuideLine {
    pub vertices: Vec<String>,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub weight: f64,
    #[serde(default)]
    pub hard: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    #[default]
    Generic,
    Body,
    Face,
    Eye,
    Hand,
    Garment,
    Hair,
    Accessory,
    Appendage,
}

impl Role {
    fn priority(self) -> f64 {
        match self {
            Self::Generic | Self::Body | Self::Appendage => 1.,
            Self::Face => 1.35,
            Self::Eye => 3.5,
            Self::Hand => 1.4,
            Self::Garment => 1.05,
            Self::Hair => 1.2,
            Self::Accessory => 1.12,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    #[serde(default)]
    pub role: Role,
    #[serde(default)]
    pub min_faces: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub importance: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Share {
    pub role: Role,
    pub source_faces: usize,
    pub min_faces: usize,
    pub target_faces: usize,
    pub actual_faces: usize,
    pub mean_bend: f64,
    pub mean_peak_strain: f64,
    pub importance: f64,
}

#[derive(Debug, Serialize)]
pub struct Allocation {
    pub parts: BTreeMap<String, Share>,
    pub redistributed: bool,
    pub layer_vertices: usize,
}

pub(super) struct Plan {
    names: Vec<String>,
    shares: Vec<Share>,
    vertex_part: Vec<usize>,
    released: bool,
}

// Continuous proportional allocation with lower and upper bounds. Round by
// largest fractional remainder, resolving ties in component ID order.
fn distribute(shares: &mut [Share], target: usize) -> Result<(), String> {
    if shares.iter().any(|s| s.min_faces > s.source_faces)
        || shares.iter().map(|s| s.min_faces).sum::<usize>() > target
    {
        return Err("component minimum exceeds its source or the total budget".into());
    }
    let quota = |s: &Share, k: f64| {
        (s.source_faces as f64 * s.importance * k).clamp(s.min_faces as f64, s.source_faces as f64)
    };
    let mut lo = 0.;
    let mut hi = shares.iter().map(|s| 1. / s.importance).fold(0., f64::max);
    for _ in 0..56 {
        let k = (lo + hi) * 0.5;
        if shares.iter().map(|s| quota(s, k)).sum::<f64>() < target as f64 {
            lo = k;
        } else {
            hi = k;
        }
    }
    let mut fractions = Vec::new();
    let mut left = target;
    for (i, s) in shares.iter_mut().enumerate() {
        let n = quota(s, lo);
        s.target_faces = n.floor() as usize;
        left = left
            .checked_sub(s.target_faces)
            .ok_or("regional rounding overflow")?;
        if s.target_faces < s.source_faces {
            fractions.push((i, n.fract()));
        }
    }
    fractions.sort_by(|a, b| b.1.total_cmp(&a.1));
    if left > fractions.len() {
        return Err("regional rounding underflow".into());
    }
    for &(i, _) in fractions.iter().take(left) {
        shares[i].target_faces += 1;
    }
    Ok(())
}

impl Plan {
    pub fn new(
        policy: &Policy,
        o: &Object,
        t: &Topology,
        asset: Option<&State>,
        target: usize,
    ) -> Result<Self, String> {
        let component = |i: usize| o.faces[i].component_id.as_deref().unwrap_or(&o.id);
        let mut index = BTreeMap::new();
        for i in 0..o.faces.len() {
            index.insert(component(i), 0usize);
        }
        if policy
            .parts
            .keys()
            .any(|id| !index.contains_key(id.as_str()))
        {
            return Err("unknown character component".into());
        }
        let mut names = Vec::new();
        let mut shares = Vec::new();
        for (i, (&name, slot)) in index.iter_mut().enumerate() {
            *slot = i;
            names.push(name.to_owned());
            let p = policy.parts.get(name).copied().unwrap_or_default();
            let importance = p.importance.unwrap_or_else(|| p.role.priority());
            if !(0.01..=100.).contains(&importance) {
                return Err("invalid component importance".into());
            }
            shares.push(Share {
                role: p.role,
                source_faces: 0,
                min_faces: p.min_faces,
                target_faces: 0,
                actual_faces: 0,
                mean_bend: 0.,
                mean_peak_strain: 0.,
                importance,
            });
        }
        let mut vertex_part = vec![0; t.points.len()];
        let mut normals = Vec::with_capacity(o.faces.len());
        let mut edges = vec![0usize; shares.len()];
        for (i, f) in o.faces.iter().enumerate() {
            let k = index[component(i)];
            shares[k].source_faces += 1;
            // Vertices shared across components are locked and never removed.
            for v in f.vertices {
                vertex_part[v] = k;
            }
            let normal = edit::normal(f.vertices.map(|j| t.points[j]));
            normals.push(mul(normal, 1. / len(normal)));
        }
        for (&(a, b), adj) in &t.edges {
            let bend = if let [i, j] = adj.as_slice() {
                (1. - dot(normals[*i], normals[*j])).clamp(0., 2.) * 0.5
            } else {
                0.
            };
            let strain = asset.map_or(0., |s| s.peak_strain(t, a, b));
            for &face in adj {
                let k = index[component(face)];
                shares[k].mean_bend += bend;
                shares[k].mean_peak_strain += strain;
                edges[k] += 1;
            }
        }
        for (s, n) in shares.iter_mut().zip(edges) {
            s.actual_faces = s.source_faces;
            s.mean_bend /= n as f64;
            s.mean_peak_strain /= n as f64;
            s.importance *= 1. + 0.5 * s.mean_bend.sqrt() + s.mean_peak_strain.min(0.5);
        }
        distribute(&mut shares, target)?;
        Ok(Self {
            names,
            shares,
            vertex_part,
            released: false,
        })
    }

    pub fn permits(&self, v: usize, count: usize) -> bool {
        let s = &self.shares[self.vertex_part[v]];
        let floor = if self.released {
            s.min_faces
        } else {
            s.target_faces
        };
        s.actual_faces >= floor + count
    }

    pub fn charge(&mut self, v: usize, count: usize) {
        self.shares[self.vertex_part[v]].actual_faces -= count;
    }

    pub fn release(&mut self) -> bool {
        !std::mem::replace(&mut self.released, true)
    }

    pub fn finish(self, layer_vertices: usize) -> Allocation {
        let redistributed = self.shares.iter().any(|s| s.actual_faces < s.target_faces);
        Allocation {
            parts: self.names.into_iter().zip(self.shares).collect(),
            redistributed,
            layer_vertices,
        }
    }
}
/// Keep close vertices on disconnected sheets fixed. This samples authored
/// vertices, not arbitrary point-to-face contact or continuous collision.
pub(super) fn layer_pins(
    policy: &Policy,
    o: &Object,
    t: &Topology,
    asset: Option<&State>,
) -> Result<Vec<usize>, String> {
    let radius = policy.layer_distance_m;
    if !(0.0..=1e6).contains(&radius) {
        return Err("invalid layer distance".into());
    }
    if radius == 0. {
        return Ok(Vec::new());
    }
    let mut parent = crate::island_parents(t.points.len(), o.faces.iter().map(|f| f.vertices));
    let roots: Vec<_> = (0..parent.len())
        .map(|i| crate::root(&mut parent, i))
        .collect();
    let mut reserved = vec![false; t.points.len()];
    let poses = asset.into_iter().flat_map(State::objective_points);
    for points in std::iter::once(t.points.as_slice()).chain(poses) {
        let boxes: Vec<_> = points
            .iter()
            .map(|&p| crate::spatial::Aabb { min: p, max: p })
            .collect();
        for (a, b) in crate::spatial::sweep_pairs(&boxes, radius)?.pairs {
            if roots[a] != roots[b] && len(crate::sub(points[a], points[b])) <= radius {
                reserved[a] = true;
                reserved[b] = true;
            }
        }
    }
    Ok(reserved
        .into_iter()
        .enumerate()
        .filter_map(|(i, pin)| pin.then_some(i))
        .collect())
}
