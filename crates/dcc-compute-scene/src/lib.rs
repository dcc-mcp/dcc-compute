//! Revision-aware impact queries on caller-owned dependency graphs.
//! Edges run from an input to its consumer. No assets are opened or scheduled.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub id: String,
    pub kind: String,
    pub revision: u64,
    pub digest: String,
    pub measured_ms: Option<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    pub input: String,
    pub consumer: String,
    pub relation: Relation,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    Samples,
    Uses,
    Instances,
    Deforms,
    Contains,
    Cache,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub id: String,
    pub expected_revision: u64,
    pub new_revision: u64,
    pub new_digest: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub assets: Vec<Asset>,
    pub edges: Vec<Edge>,
    pub changes: Vec<Change>,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub partial: bool,
    pub changed: Vec<String>,
    pub unchanged: Vec<String>,
    pub downstream: Vec<String>,
    pub upstream: Vec<String>,
    pub refresh_order: Vec<String>,
    pub cycles: Vec<Vec<String>>,
    pub missing: Vec<Edge>,
    pub unknown: Vec<Edge>,
    pub known_total_ms: f64,
    pub missing_costs: usize,
    pub changes: Vec<Change>,
}
type Graph = Vec<Vec<usize>>;
#[derive(Debug)]
pub struct DependencyIndex {
    revision: String,
    assets: Vec<Asset>,
    by_name: BTreeMap<String, usize>,
    forward: Graph,
    reverse: Graph,
    cycles: Vec<Vec<String>>,
    missing: Vec<Edge>,
    unknown: Vec<Edge>,
}
fn valid(x: &str) -> bool {
    !x.trim().is_empty() && x.chars().take(257).count() <= 256
}

fn reachable(graph: &Graph, seeds: &BTreeSet<usize>) -> BTreeSet<usize> {
    let mut seen = seeds.clone();
    let mut todo: Vec<_> = seeds.iter().copied().collect();
    while let Some(u) = todo.pop() {
        for &v in &graph[u] {
            if seen.insert(v) {
                todo.push(v)
            }
        }
    }
    seen
}

// Iterative Kosaraju. Report SCCs rather than Kahn's unresolved suffix,
// which can include innocent dependents of a cycle.
fn find_cycles(fwd: &Graph, rev: &Graph, assets: &[Asset]) -> Vec<Vec<String>> {
    let mut order = Vec::with_capacity(fwd.len());
    let mut seen = vec![false; fwd.len()];
    for root in 0..fwd.len() {
        if seen[root] {
            continue;
        }
        let mut stack = vec![(root, false)];
        while let Some((v, exit)) = stack.pop() {
            if exit {
                order.push(v);
                continue;
            }
            if std::mem::replace(&mut seen[v], true) {
                continue;
            }
            stack.push((v, true));
            for &w in &fwd[v] {
                if !seen[w] {
                    stack.push((w, false))
                }
            }
        }
    }
    let mut cycles = vec![];
    while let Some(root) = order.pop() {
        if !seen[root] {
            continue;
        }
        let mut group = vec![];
        let mut stack = vec![root];
        seen[root] = false;
        while let Some(v) = stack.pop() {
            group.push(v);
            for &w in &rev[v] {
                if std::mem::replace(&mut seen[w], false) {
                    stack.push(w)
                }
            }
        }
        if group.len() > 1 || fwd[root].contains(&root) {
            group.sort_unstable();
            cycles.push(group.into_iter().map(|v| assets[v].id.clone()).collect())
        }
    }
    cycles.sort_unstable();
    cycles
}

impl DependencyIndex {
    pub fn new(revision: String, mut assets: Vec<Asset>, edges: Vec<Edge>) -> Result<Self, String> {
        if !valid(&revision) || assets.len() > 100_000 || edges.len() > 500_000 {
            return Err("graph identity or budget".into());
        }
        assets.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        let mut names = BTreeMap::new();
        for (i, a) in assets.iter().enumerate() {
            if !valid(&a.id)
                || !valid(&a.digest)
                || !valid(&a.kind)
                || a.measured_ms.is_some_and(|n| !n.is_finite() || n < 0.)
                || names.insert(a.id.clone(), i).is_some()
            {
                return Err("invalid or duplicate asset".into());
            }
        }
        let mut missing = vec![];
        let mut unknown = vec![];
        let mut forward = vec![vec![]; assets.len()];
        let mut reverse = vec![vec![]; assets.len()];
        for edge in edges.into_iter().collect::<BTreeSet<_>>() {
            if !valid(&edge.input) || !valid(&edge.consumer) {
                return Err("invalid relation identity".into());
            }
            if edge.relation == Relation::Unknown {
                unknown.push(edge.clone())
            }
            let (Some(&u), Some(&v)) = (names.get(&edge.input), names.get(&edge.consumer)) else {
                missing.push(edge);
                continue;
            };
            if edge.relation == Relation::Unknown || forward[u].last() == Some(&v) {
                continue;
            }
            forward[u].push(v);
            reverse[v].push(u)
        }
        let cycles = find_cycles(&forward, &reverse, &assets);
        Ok(Self {
            revision,
            assets,
            by_name: names,
            forward,
            reverse,
            cycles,
            unknown,
            missing,
        })
    }

    pub fn impact(&self, mut changes: Vec<Change>) -> Result<Report, String> {
        if changes.len() > self.assets.len() {
            return Err("too many changes".into());
        }
        changes.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        let mut changed = BTreeSet::new();
        let mut unchanged = vec![];
        let mut last = None;
        for c in &changes {
            let &idx = self.by_name.get(&c.id).ok_or("unknown change target")?;
            let a = &self.assets[idx];
            if !valid(&c.new_digest)
                || last == Some(idx)
                || a.revision != c.expected_revision
                || c.new_revision <= a.revision
            {
                return Err("stale, conflicting or invalid change".into());
            }
            last = Some(idx);
            if c.new_digest == a.digest {
                unchanged.push(c.id.clone())
            } else {
                changed.insert(idx);
            }
        }
        let downstream = reachable(&self.forward, &changed);
        let upstream = reachable(&self.reverse, &changed);
        let names = |s: &BTreeSet<usize>| s.iter().map(|&v| self.assets[v].id.clone()).collect();
        let mut degree = BTreeMap::new();
        let mut ready = BTreeSet::new();
        let mut known_total_ms = 0.;
        let mut missing_costs = 0;
        for &v in &downstream {
            let d = self.reverse[v]
                .iter()
                .filter(|w| downstream.contains(w))
                .count();
            degree.insert(v, d);
            if d == 0 {
                ready.insert(v);
            }
            if let Some(n) = self.assets[v].measured_ms {
                known_total_ms += n
            } else {
                missing_costs += 1
            }
        }
        if !known_total_ms.is_finite() {
            return Err("cost overflow".into());
        }
        let mut refresh_order = vec![];
        while let Some(u) = ready.pop_first() {
            refresh_order.push(self.assets[u].id.clone());
            for &v in &self.forward[u] {
                let d = degree.get_mut(&v).expect("reachable closure");
                *d -= 1;
                if *d == 0 {
                    ready.insert(v);
                }
            }
        }
        let partial =
            !self.cycles.is_empty() || !self.missing.is_empty() || !self.unknown.is_empty();
        if partial {
            refresh_order.clear()
        }
        Ok(Report {
            schema_version: 1,
            revision: self.revision.clone(),
            partial,
            changed: names(&changed),
            unchanged,
            downstream: names(&downstream),
            upstream: names(&upstream),
            refresh_order,
            cycles: self.cycles.clone(),
            missing: self.missing.clone(),
            unknown: self.unknown.clone(),
            known_total_ms,
            missing_costs,
            changes,
        })
    }
}
pub fn impact(r: Request) -> Result<Report, String> {
    if r.schema_version != 1 {
        return Err("unsupported dependency schema".into());
    }
    DependencyIndex::new(r.revision, r.assets, r.edges)?.impact(r.changes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        serde_json::from_str(include_str!("../../../examples/scene/impact.json")).unwrap()
    }
    #[test]
    fn schema_counts_unicode_characters() {
        let mut q = fixture();
        q.revision = "材".repeat(256);
        assert!(impact(q.clone()).is_ok());
        q.revision.push('料');
        assert!(impact(q).is_err());
    }
    #[test]
    fn diamond_reverse_direction_and_same_content() {
        let mut r = fixture();
        let report = impact(r.clone()).unwrap();
        assert_eq!(report.refresh_order, ["paint", "left", "right", "shot"]);
        assert_eq!(report.upstream, ["paint", "texture"]);
        assert_eq!(report.known_total_ms, 6.);
        assert_eq!(report.missing_costs, 1);
        r.assets.reverse();
        r.edges.push(r.edges[0].clone());
        r.edges.reverse();
        assert_eq!(
            report.refresh_order,
            impact(r.clone()).unwrap().refresh_order
        );
        r.changes[0].new_digest = "paint-v1".into();
        assert!(impact(r.clone()).unwrap().downstream.is_empty());
        r.changes[0].expected_revision = 0;
        assert!(impact(r).is_err());
    }
    #[test]
    fn strongly_connected_sets_exclude_downstream_nodes() {
        let mut r = fixture();
        for (a, b, relation) in [
            ("left", "paint", Relation::Uses),
            ("right", "right", Relation::Uses),
            ("no", "shot", Relation::Contains),
            ("other", "paint", Relation::Unknown),
        ] {
            r.edges.push(Edge {
                input: a.into(),
                consumer: b.into(),
                relation,
            })
        }
        let x = impact(r).unwrap();
        assert_eq!(x.cycles, vec![vec!["left", "paint"], vec!["right"]]);
        assert!(x.partial && x.refresh_order.is_empty());
        assert_eq!((x.missing.len(), x.unknown.len()), (1, 1));
        assert!(!x.upstream.iter().any(|x| x == "other"))
    }
    #[test]
    fn independent_sparse_chain_oracle() {
        let n = 100_000;
        let assets = (0..n)
            .map(|i| Asset {
                id: i.to_string(),
                kind: "mesh".into(),
                digest: "a".into(),
                revision: 1,
                measured_ms: None,
            })
            .collect();
        let edges = (0..n)
            .filter(|i| i % 100 != 0)
            .map(|i| Edge {
                input: (i - 1).to_string(),
                consumer: i.to_string(),
                relation: Relation::Uses,
            })
            .collect();
        let t = std::time::Instant::now();
        let index = DependencyIndex::new("test".into(), assets, edges).unwrap();
        let build = t.elapsed();
        let changes: Vec<_> = (0..n)
            .step_by(100)
            .map(|i| Change {
                id: (i + 50).to_string(),
                expected_revision: 1,
                new_revision: 2,
                new_digest: "b".into(),
            })
            .collect();
        let t = std::time::Instant::now();
        let r = index.impact(changes).unwrap();
        println!("build={build:?} warm={:?}", t.elapsed());
        assert_eq!(r.downstream.len(), 50_000);
        assert!(r
            .downstream
            .iter()
            .all(|id| id.parse::<usize>().unwrap() % 100 >= 50));
        assert_eq!(r.upstream.len(), 51_000);
        assert!(r
            .upstream
            .iter()
            .all(|id| id.parse::<usize>().unwrap() % 100 <= 50));
    }
}
