//! Intrinsic selection along original edges, optionally compared with a heat field.
use crate::{
    len, sub,
    topology::{id, Topology},
    Object, Unit,
};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::{BTreeSet, BinaryHeap},
};
mod heat;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object: Object,
    pub sources: Vec<String>,
    pub radius_m: f64,
    #[serde(default)]
    pub blocked_edges: Vec<[String; 2]>,
    #[serde(default)]
    pub blocked_vertices: Vec<String>,
    pub component_id: Option<String>,
    #[serde(default)]
    pub compare_heat: bool,
}
#[derive(Debug, Serialize)]
pub struct VertexDistance {
    pub id: String,
    pub source_id: Option<String>,
    pub distance_m: Option<f64>,
    pub heat_m: Option<f64>,
    pub weight: f64,
    pub selected: bool,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub radius_m: f64,
    pub method: &'static str,
    pub reachable: usize,
    pub heat: Option<heat::Diagnostics>,
    pub vertices: Vec<VertexDistance>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
struct Visit {
    distance: f64,
    source: usize,
    vertex: usize,
}
impl Eq for Visit {}
impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Visit {
    fn cmp(&self, b: &Self) -> Ordering {
        b.distance
            .total_cmp(&self.distance)
            .then(b.source.cmp(&self.source))
            .then(b.vertex.cmp(&self.vertex))
    }
}
pub fn distances(mut r: Request) -> Result<Report, String> {
    let n = r.object.vertices.len();
    if r.schema_version != 1
        || !id(&r.revision)
        || r.sources.is_empty()
        || r.sources.len() > n
        || r.blocked_vertices.len() > n
        || r.blocked_edges.len() > 600000
        || !r.radius_m.is_finite()
        || r.radius_m <= 0.
    {
        return Err("invalid distance query or budget".into());
    }
    if r.compare_heat
        && (!r.blocked_vertices.is_empty()
            || !r.blocked_edges.is_empty()
            || r.component_id.is_some())
    {
        return Err("heat comparison requires an uncut mesh".into());
    }
    let mesh = Topology::new(&r.object, r.unit)?;
    let mut graph = vec![vec![]; n];
    let mut eligible = vec![false; n];
    let blocked = r
        .blocked_vertices
        .iter()
        .map(|s| mesh.index(s))
        .collect::<Result<BTreeSet<_>, _>>()?;
    let cuts = r
        .blocked_edges
        .iter()
        .map(|s| mesh.resolve(s))
        .collect::<Result<BTreeSet<_>, _>>()?;
    for (&(a, b), adjacent) in &mesh.edges {
        if let Some(component) = &r.component_id {
            if !adjacent
                .iter()
                .any(|&i| r.object.faces[i].component_id.as_ref() == Some(component))
            {
                continue;
            }
        }
        eligible[a] = true;
        eligible[b] = true;
        if blocked.contains(&a) || blocked.contains(&b) || cuts.contains(&(a, b)) {
            continue;
        }
        let d = len(sub(mesh.points[a], mesh.points[b]));
        graph[a].push((b, d));
        graph[b].push((a, d));
    }
    r.sources.sort_unstable();
    let mut best = vec![None::<Visit>; n];
    let mut queue = BinaryHeap::new();
    let mut seeds = vec![false; n];
    for (source, s) in r.sources.iter().enumerate() {
        let vertex = mesh.index(s)?;
        if blocked.contains(&vertex) || !eligible[vertex] || seeds[vertex] {
            return Err("blocked, excluded or duplicate source".into());
        }
        seeds[vertex] = true;
        let item = Visit {
            vertex,
            source,
            distance: 0.,
        };
        queue.push(item);
        best[vertex] = Some(item)
    }
    while let Some(item) = queue.pop() {
        if Some(item) != best[item.vertex] {
            continue;
        }
        for &(vertex, edge) in &graph[item.vertex] {
            let candidate = Visit {
                source: item.source,
                vertex,
                distance: item.distance + edge,
            };
            if best[vertex].is_none_or(|old| candidate > old) {
                best[vertex] = Some(candidate);
                queue.push(candidate);
            }
        }
    }
    let mut heat = None;
    let mut values = vec![0.; n];
    if r.compare_heat {
        let reached = best.iter().map(Option::is_some).collect::<Vec<_>>();
        let (v, diagnostics) = heat::solve(&mesh, &r.object, &seeds, &reached)?;
        heat = Some(diagnostics);
        values = v;
    }
    let vertices = r
        .object
        .vertices
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let d = best[i].map(|x| x.distance);
            VertexDistance {
                id: v.id,
                source_id: best[i].map(|x| r.sources[x.source].clone()),
                distance_m: d,
                heat_m: if heat.is_some() && d.is_some() {
                    Some(values[i])
                } else {
                    None
                },
                weight: d.map_or(0., |v| (1. - v / r.radius_m).max(0.)),
                selected: d.is_some_and(|v| v <= r.radius_m),
            }
        })
        .collect();
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        unit: r.unit,
        object_id: r.object.id,
        radius_m: r.radius_m,
        method: "edge_path_approximation",
        reachable: best.iter().flatten().count(),
        vertices,
        heat,
    })
}
