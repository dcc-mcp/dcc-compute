//! Validation shared by algorithms that require an indexed triangle manifold.
//! Surface inspection itself intentionally accepts broken topology.
use crate::{cross, finite, len, sub, Object, Unit, V};
use std::collections::{BTreeMap, BTreeSet};
pub(crate) type Edge = (usize, usize);
pub(crate) fn edge(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}
pub(crate) fn id(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 256
}
pub(crate) fn is_degenerate_triangle(a: V, b: V, c: V) -> bool {
    let u = sub(b, a);
    let v = sub(c, a);
    let longest = len(u).max(len(v)).max(len(sub(c, b)));
    longest < 1e-15 || len(cross(u, v)) <= 1e-12 * longest * longest
}

enum WindingCheck {
    SharedEdges,
    BoundCorners,
}

#[derive(Debug)]
pub(crate) struct Topology {
    pub points: Vec<V>,
    pub indices: BTreeMap<String, usize>,
    pub edges: BTreeMap<Edge, Vec<usize>>,
}
impl Topology {
    /// Points are converted to metres. No welding or repair is performed.
    pub fn new(o: &Object, unit: Unit) -> Result<Self, String> {
        Self::build(o, unit, WindingCheck::SharedEdges)
    }

    /// Follow checks each binding against its ordered corner IDs. Return only
    /// the metric positions so no editing caller can use an unoriented index.
    pub fn anchor_points(o: &Object, unit: Unit) -> Result<Vec<V>, String> {
        Ok(Self::build(o, unit, WindingCheck::BoundCorners)?.points)
    }

    fn build(o: &Object, unit: Unit, winding: WindingCheck) -> Result<Self, String> {
        let n = o.vertices.len();
        if !(3..=100000).contains(&n)
            || !(1..=200000).contains(&o.faces.len())
            || !id(&o.id)
            || !o.transform_determinant.is_finite()
            || o.transform_determinant == 0.
        {
            return Err("invalid mesh or size budget".into());
        }
        let mut indices = BTreeMap::new();
        let mut points = Vec::with_capacity(n);
        for (i, v) in o.vertices.iter().enumerate() {
            if !id(&v.id)
                || indices.insert(v.id.clone(), i).is_some()
                || !finite(v.position)
                || v.position.iter().any(|x| x.abs() > 1e20)
            {
                return Err("invalid vertex identity or position".into());
            }
            points.push(v.position.map(|x| x * unit.scale()))
        }
        let mut edges = BTreeMap::<Edge, Vec<usize>>::new();
        let mut face_ids = BTreeSet::new();
        let mut unique = BTreeSet::new();
        let mut incident = vec![vec![]; n];
        for (fi, f) in o.faces.iter().enumerate() {
            let mut key = f.vertices;
            key.sort_unstable();
            if key[2] >= n
                || !unique.insert(key)
                || !id(&f.id)
                || !face_ids.insert(&f.id)
                || f.component_id.as_deref().is_some_and(|s| !id(s))
            {
                return Err("invalid, repeated or out-of-range triangle".into());
            }
            let [a, b, c] = f.vertices;
            if is_degenerate_triangle(points[a], points[b], points[c]) {
                return Err("degenerate triangle".into());
            }
            for (i, j) in [(a, b), (b, c), (c, a)] {
                incident[i].push(fi);
                let adjacent = edges.entry(edge(i, j)).or_default();
                if adjacent.len() >= 2 {
                    return Err("nonmanifold edge".into());
                }
                if let Some(&other) = adjacent.first() {
                    let t = o.faces[other].vertices;
                    if matches!(winding, WindingCheck::SharedEdges)
                        && (0..3).any(|k| t[k] == i && t[(k + 1) % 3] == j)
                    {
                        return Err("inconsistent winding".into());
                    }
                }
                adjacent.push(fi)
            }
        }
        // A pinched vertex can have manifold edges but two disconnected fans.
        for (i, fan) in incident.into_iter().enumerate() {
            if fan.is_empty() {
                return Err("isolated vertex".into());
            }
            let mut visited = BTreeSet::new();
            let mut stack = vec![fan[0]];
            while let Some(f) = stack.pop() {
                if !visited.insert(f) {
                    continue;
                }
                for j in o.faces[f].vertices {
                    if i != j {
                        stack.extend(&edges[&edge(i, j)])
                    }
                }
            }
            if visited.len() != fan.len() {
                return Err("disconnected vertex fan".into());
            }
        }
        Ok(Self {
            points,
            indices,
            edges,
        })
    }
    pub fn index(&self, id: &str) -> Result<usize, String> {
        self.indices
            .get(id)
            .copied()
            .ok_or_else(|| "unknown vertex ID".into())
    }
    pub fn resolve(&self, ids: &[String]) -> Result<Edge, String> {
        let [a, b] = ids else {
            return Err("expected two vertex IDs".into());
        };
        let e = edge(self.index(a)?, self.index(b)?);
        if !self.edges.contains_key(&e) {
            return Err("unknown mesh edge".into());
        }
        Ok(e)
    }
}
