//! Host-neutral inspection, editing and mechanics over explicit snapshots.
//! Geometry predicates use f64 and report numerical uncertainty where supported.
#[cfg(feature = "cloth")]
pub mod cloth;
pub mod contact;
#[cfg(any(feature = "cloth", feature = "soft-body"))]
pub mod continuum;
pub mod correspondence;
pub mod curve_sweep;
pub mod decimate;
pub mod distance;
mod edit;
pub mod follow;
pub mod reference_projection;
pub mod remesh;
pub mod ribbon;
pub mod rig;
#[cfg(feature = "rigid")]
pub mod rigid;
pub mod scatter;
pub mod scene;
pub mod skinning;
#[cfg(feature = "soft-body")]
pub mod soft_body;
pub mod spatial;
pub mod strand;
mod topology;
pub mod transfer;
pub mod uv;
pub mod xpbd;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
pub type V = [f64; 3];
pub type Tri = [V; 3];
const LIMIT: usize = 100;

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn finite(a: V) -> bool {
    a.into_iter().all(f64::is_finite)
}
fn point_seg(p: V, a: V, b: V) -> f64 {
    let d = sub(b, a);
    let den = dot(d, d);
    let t = if den == 0. {
        0.
    } else {
        (dot(sub(p, a), d) / den).clamp(0., 1.)
    };
    len(sub(p, add(a, mul(d, t))))
}
fn point_tri(p: V, [a, b, c]: Tri) -> f64 {
    let u = sub(b, a);
    let v = sub(c, a);
    let n = cross(u, v);
    let n2 = dot(n, n);
    if n2 > 0. {
        let q = sub(sub(p, a), mul(n, dot(sub(p, a), n) / n2));
        let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
        let den = uu * vv - uv * uv;
        if den > 0. {
            let s = (dot(q, u) * vv - dot(q, v) * uv) / den;
            let t = (dot(q, v) * uu - dot(q, u) * uv) / den;
            if s >= 0. && t >= 0. && s + t <= 1. {
                return dot(sub(p, a), n).abs() / n2.sqrt();
            }
        }
    }
    point_seg(p, a, b)
        .min(point_seg(p, b, c))
        .min(point_seg(p, c, a))
}
fn edge_distance([a, b]: [V; 2], [c, d]: [V; 2]) -> f64 {
    let (u, v, w) = (sub(b, a), sub(d, c), sub(a, c));
    let (aa, bb, cc, dd, ee) = (dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w));
    let den = aa * cc - bb * bb;
    let mut best = point_seg(a, c, d)
        .min(point_seg(b, c, d))
        .min(point_seg(c, a, b))
        .min(point_seg(d, a, b));
    if den > 0. {
        let s = (bb * ee - cc * dd) / den;
        let t = (aa * ee - bb * dd) / den;
        if (0. ..=1.).contains(&s) && (0. ..=1.).contains(&t) {
            best = best.min(len(sub(add(a, mul(u, s)), add(c, mul(v, t)))));
        }
    }
    best
}
fn tri_distance(a: Tri, b: Tri) -> f64 {
    let mut d = f64::INFINITY;
    for x in a {
        d = d.min(point_tri(x, b));
    }
    for x in b {
        d = d.min(point_tri(x, a));
    }
    for i in 0..3 {
        for j in 0..3 {
            d = d.min(edge_distance(
                [a[i], a[(i + 1) % 3]],
                [b[j], b[(j + 1) % 3]],
            ));
        }
    }
    d
}
fn unit_normal(t: Tri) -> V {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    mul(n, 1. / len(n))
}
fn bounds(t: Tri) -> (V, V) {
    let mut lo = t[0];
    let mut hi = t[0];
    for p in t {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}
fn near(a: Tri, b: Tri, e: f64) -> bool {
    let (al, ah) = bounds(a);
    let (bl, bh) = bounds(b);
    (0..3).all(|k| ah[k] + e >= bl[k] && bh[k] + e >= al[k])
}
fn interval(t: Tri, d: [f64; 3], axis: V, eps: f64) -> Option<(f64, f64)> {
    let mut s = Vec::new();
    for i in 0..3 {
        if d[i].abs() <= eps {
            s.push(dot(t[i], axis));
        }
        let j = (i + 1) % 3;
        if (d[i] > eps && d[j] < -eps) || (d[i] < -eps && d[j] > eps) {
            s.push(dot(
                add(t[i], mul(sub(t[j], t[i]), d[i] / (d[i] - d[j]))),
                axis,
            ));
        }
    }
    if s.is_empty() {
        None
    } else {
        Some((
            s.iter().copied().fold(f64::INFINITY, f64::min),
            s.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ))
    }
}
type P = [f64; 2];
fn project(x: V, k: usize) -> P {
    [x[(k + 1) % 3], x[(k + 2) % 3]]
}
fn orient(a: P, b: P, c: P) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
fn clip_coplanar(a: Tri, b: Tri, n: V) -> (Vec<P>, usize, f64) {
    let k = (0..3)
        .max_by(|&i, &j| n[i].abs().total_cmp(&n[j].abs()))
        .unwrap();
    let q = b.map(|x| project(x, k));
    let sign = orient(q[0], q[1], q[2]).signum();
    let mut p: Vec<_> = a.map(|x| project(x, k)).to_vec();
    for i in 0..3 {
        let x = q[i];
        let y = q[(i + 1) % 3];
        let old = std::mem::take(&mut p);
        if old.is_empty() {
            break;
        }
        for j in 0..old.len() {
            let s = old[j];
            let t = old[(j + 1) % old.len()];
            let ds = orient(x, y, s) * sign;
            let dt = orient(x, y, t) * sign;
            if ds >= 0. {
                p.push(s);
            }
            if (ds > 0. && dt < 0.) || (ds < 0. && dt > 0.) {
                let f = ds / (ds - dt);
                p.push([s[0] + f * (t[0] - s[0]), s[1] + f * (t[1] - s[1])]);
            }
        }
    }
    let area = (0..p.len())
        .map(|j| {
            let a = p[j];
            let b = p[(j + 1) % p.len()];
            a[0] * b[1] - a[1] * b[0]
        })
        .sum::<f64>()
        .abs()
        / 2.;
    (p, k, area)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Contact {
    Separated,
    Crossing,
    Touch,
    CoplanarOverlap,
    ExpectedAdjacency,
    Uncertain,
}
fn near_shared(p: V, shared: &[V], e: f64) -> bool {
    match shared {
        [a] => len(sub(p, *a)) <= e,
        [a, b] => point_seg(p, *a, *b) <= e,
        _ => false,
    }
}
fn contact(a: Tri, b: Tri, shared: &[V], e: f64) -> Contact {
    if !near(a, b, e) {
        return Contact::Separated;
    }
    let na = unit_normal(a);
    let nb = unit_normal(b);
    let da = a.map(|p| dot(sub(p, b[0]), nb));
    let db = b.map(|p| dot(sub(p, a[0]), na));
    let strict_straddle = |d: [f64; 3]| d.iter().any(|x| *x > e) && d.iter().any(|x| *x < -e);
    let axis = cross(na, nb);
    let l = len(axis);
    if da.iter().chain(db.iter()).all(|d| d.abs() <= e) && l < 1e-8 {
        // Tolerant coplanarity is not proof: offset parallel surfaces within tolerance are uncertain.
        if da.iter().chain(db.iter()).any(|d| d.abs() > e * 1e-3) {
            return Contact::Uncertain;
        }
        let (poly, k, area) = clip_coplanar(a, b, na);
        if area > e * e {
            return Contact::CoplanarOverlap;
        }
        if area > 0. {
            return Contact::Uncertain;
        }
        if !poly.is_empty() {
            if !shared.is_empty()
                && poly.iter().all(|&p| {
                    let p = [p[0], p[1], 0.];
                    let ss: Vec<_> = shared
                        .iter()
                        .map(|&x| {
                            let q = project(x, k);
                            [q[0], q[1], 0.]
                        })
                        .collect();
                    near_shared(p, &ss, e)
                })
            {
                return Contact::ExpectedAdjacency;
            }
            return Contact::Touch;
        }
        let d = tri_distance(a, b);
        return if d > e {
            Contact::Separated
        } else {
            Contact::Uncertain
        };
    }
    if l < 1e-8 {
        return if tri_distance(a, b) > e {
            Contact::Separated
        } else {
            Contact::Uncertain
        };
    }
    let axis = mul(axis, 1. / l);
    if let (Some((al, ah)), Some((bl, bh))) = (interval(a, da, axis, e), interval(b, db, axis, e)) {
        let low = al.max(bl);
        let high = ah.min(bh);
        if high - low > e && strict_straddle(da) && strict_straddle(db) {
            return Contact::Crossing;
        }
        if high + e >= low {
            if !shared.is_empty() && shared.len() <= 2 {
                let s = shared
                    .iter()
                    .map(|&p| dot(p, axis))
                    .fold(f64::INFINITY, f64::min);
                let t = shared
                    .iter()
                    .map(|&p| dot(p, axis))
                    .fold(f64::NEG_INFINITY, f64::max);
                if low >= s - e && high <= t + e {
                    return Contact::ExpectedAdjacency;
                }
            }
            let exact = tri_distance(a, b) <= e * 1e-3;
            if exact {
                return Contact::Touch;
            } else {
                return Contact::Uncertain;
            }
        }
    }
    if tri_distance(a, b) > e {
        Contact::Separated
    } else {
        Contact::Uncertain
    }
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub schema_version: u32,
    pub coordinate_space: CoordinateSpace,
    #[serde(default = "default_checks")]
    pub checks: Vec<Check>,
    pub revision: String,
    pub unit: Unit,
    pub tolerance_m: f64,
    pub objects: Vec<Object>,
}
#[derive(Debug, Copy, Clone, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Check {
    Topology,
    Normals,
    StaticContact,
    BroadPhase,
}
fn default_checks() -> Vec<Check> {
    vec![Check::Topology, Check::Normals, Check::StaticContact]
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSpace {
    World,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Meters,
    Centimeters,
    Millimeters,
}
impl Unit {
    fn scale(&self) -> f64 {
        match self {
            Self::Meters => 1.,
            Self::Centimeters => 0.01,
            Self::Millimeters => 0.001,
        }
    }
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    pub id: String,
    pub transform_determinant: f64,
    pub vertices: Vec<Vertex>,
    pub faces: Vec<Face>,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Vertex {
    pub id: String,
    pub position: V,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub id: String,
    /// Adapter-provided stable component identity, if known; never inferred from names.
    pub component_id: Option<String>,
    pub vertices: [usize; 3],
    pub corner_normals: Option<Tri>,
}
#[derive(Debug, Serialize)]
pub struct Finding {
    pub kind: &'static str,
    pub severity: &'static str,
    pub object_id: String,
    pub face_id: Option<String>,
    pub component_id: Option<String>,
    pub vertex_ids: Vec<String>,
    pub other_object_id: Option<String>,
    pub other_face_id: Option<String>,
    pub other_component_id: Option<String>,
    pub other_vertex_ids: Vec<String>,
}
/// Exact indexed connectivity; no welding, removal or inferred semantic labels.
#[derive(Debug, Serialize)]
pub struct ComponentSummary {
    pub object_id: String,
    pub seed_vertex_id: String,
    pub vertex_count: usize,
    pub valid_face_count: usize,
    pub example_vertex_ids: Vec<String>,
    pub example_face_ids: Vec<String>,
}
#[derive(Debug, Serialize)]
pub struct ComponentsReport {
    pub component_count: usize,
    pub isolated_vertices: usize,
    pub components: Vec<ComponentSummary>,
    pub truncated: bool,
}
#[derive(Debug, Serialize)]
pub struct CandidatePair {
    pub object_id: String,
    pub face_id: String,
    pub component_id: Option<String>,
    pub vertex_ids: Vec<String>,
    pub other_object_id: String,
    pub other_face_id: String,
    pub other_component_id: Option<String>,
    pub other_vertex_ids: Vec<String>,
}
#[derive(Debug, Serialize)]
pub struct BroadPhaseReport {
    pub input_valid_faces: usize,
    pub candidate_pair_count: usize,
    pub active_pair_tests: usize,
    pub sweep_axis: usize,
    pub examples: Vec<CandidatePair>,
    pub examples_truncated: bool,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub unit: Unit,
    pub tolerance_m: f64,
    pub coordinate_space: &'static str,
    pub checks: BTreeMap<Check, &'static str>,
    pub input_vertices: usize,
    pub input_faces: usize,
    pub evaluated_valid_faces: usize,
    pub revision: String,
    pub status: &'static str,
    pub scope: &'static str,
    pub counts: BTreeMap<&'static str, usize>,
    pub findings: Vec<Finding>,
    pub truncated: bool,
    pub total_detailed_findings: usize,
    pub pairs_checked: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub components: Option<ComponentsReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub broad_phase: Option<BroadPhaseReport>,
}
impl Report {
    fn count(&mut self, k: &'static str) {
        *self.counts.entry(k).or_default() += 1;
    }
    fn add(&mut self, mut f: Finding) {
        f.severity = match f.kind {
            "invalid_face_index"
            | "degenerate_face"
            | "nonfinite_position"
            | "corner_normal_nonfinite"
            | "corner_normal_zero"
            | "nonmanifold_edge"
            | "inconsistent_edge_winding"
            | "triangle_crossing"
            | "coplanar_overlap"
            | "duplicate_indexed_face" => "error",
            "open_boundary_edge" | "mirrored_transform" | "triangle_touch" => "info",
            _ => "review",
        };
        self.count(f.kind);
        self.total_detailed_findings += 1;
        if self.findings.len() < LIMIT {
            self.findings.push(f);
        } else {
            self.truncated = true;
        }
    }
}
struct ValidFace {
    object: usize,
    face: usize,
    t: Tri,
    idx: [usize; 3],
}
fn root(parent: &mut [usize], mut n: usize) -> usize {
    while parent[n] != n {
        parent[n] = parent[parent[n]];
        n = parent[n];
    }
    n
}
fn island_parents(n: usize, triangles: impl Iterator<Item = [usize; 3]>) -> Vec<usize> {
    let mut parent: Vec<_> = (0..n).collect();
    let mut size = vec![1usize; n];
    for [a, b, c] in triangles {
        for (a, b) in [(a, b), (a, c)] {
            let (mut x, mut y) = (root(&mut parent, a), root(&mut parent, b));
            if x == y {
                continue;
            }
            if size[x] < size[y] {
                std::mem::swap(&mut x, &mut y);
            }
            parent[y] = x;
            size[x] += size[y];
        }
    }
    parent
}
fn indexed_components(object: &Object, fs: &[ValidFace], report: &mut ComponentsReport) {
    let n = object.vertices.len();
    let mut parent = island_parents(n, fs.iter().map(|f| f.idx));
    // Count all groups, but allocate stable-ID details only for the bounded result.
    let mut members = vec![0usize; n];
    let mut face_counts = vec![0usize; n];
    let mut slots = vec![usize::MAX; n];
    for (i, v) in object.vertices.iter().enumerate() {
        let r = root(&mut parent, i);
        if members[r] == 0 {
            report.component_count += 1;
            if report.components.len() < LIMIT {
                slots[r] = report.components.len();
                report.components.push(ComponentSummary {
                    object_id: object.id.clone(),
                    seed_vertex_id: v.id.clone(),
                    vertex_count: 0,
                    valid_face_count: 0,
                    example_vertex_ids: vec![],
                    example_face_ids: vec![],
                });
            } else {
                report.truncated = true;
            }
        }
        members[r] += 1;
        if slots[r] != usize::MAX {
            let c = &mut report.components[slots[r]];
            c.vertex_count += 1;
            if v.id < c.seed_vertex_id {
                c.seed_vertex_id = v.id.clone();
            }
            if c.example_vertex_ids.len() < 16 {
                c.example_vertex_ids.push(v.id.clone());
            }
        }
    }
    for f in fs {
        let r = root(&mut parent, f.idx[0]);
        face_counts[r] += 1;
        if slots[r] != usize::MAX {
            let c = &mut report.components[slots[r]];
            c.valid_face_count += 1;
            if c.example_face_ids.len() < 16 {
                c.example_face_ids.push(object.faces[f.face].id.clone());
            }
        }
    }
    report.isolated_vertices += members
        .iter()
        .zip(face_counts)
        .filter(|(n, f)| **n > 0 && *f == 0)
        .count();
}
pub fn inspect(s: Snapshot) -> Result<Report, String> {
    if s.schema_version != 1
        || s.revision.is_empty()
        || !s.tolerance_m.is_finite()
        || s.tolerance_m <= 0.
    {
        return Err("revision and positive finite tolerance_m required".into());
    }
    let choices: BTreeSet<_> = s.checks.iter().copied().collect();
    if choices.is_empty() || choices.len() != s.checks.len() {
        return Err("checks must be nonempty and unique".into());
    }
    let topo = choices.contains(&Check::Topology);
    let normals = choices.contains(&Check::Normals);
    let pair = choices.contains(&Check::StaticContact);
    let broad = choices.contains(&Check::BroadPhase);
    let mut ids = BTreeSet::new();
    let scale = s.unit.scale();
    let eps = s.tolerance_m;
    let mut r=Report{schema_version:1,unit:s.unit,tolerance_m:eps,coordinate_space:"world",checks:choices.iter().map(|&x|(x,"verified_reference")).collect(),input_vertices:0,input_faces:0,evaluated_valid_faces:0,revision:s.revision,status:"sampled_surface_report",scope:"world-space triangle surface checks only; no enclosed-volume containment, no physical penetration depth, no repair, ordinary f64; uncertain is not clean",counts:BTreeMap::new(),findings:vec![],truncated:false,total_detailed_findings:0,pairs_checked:0,components:topo.then(||ComponentsReport{component_count:0,isolated_vertices:0,components:vec![],truncated:false}),broad_phase:None};
    let mut fs = Vec::new();
    let mut face_total = 0usize;
    for o in &s.objects {
        r.input_vertices += o.vertices.len();
        face_total = face_total.saturating_add(o.faces.len());
    }
    r.input_faces = face_total;
    for (oi, o) in s.objects.iter().enumerate() {
        if o.id.is_empty() || !ids.insert(&o.id) {
            return Err("missing or duplicate object id".into());
        }
        if !o.transform_determinant.is_finite() || o.transform_determinant == 0. {
            return Err("invalid transform determinant".into());
        }
        if normals && o.transform_determinant < 0. {
            r.add(Finding {
                kind: "mirrored_transform",
                severity: "info",
                object_id: o.id.clone(),
                face_id: None,
                component_id: None,
                vertex_ids: vec![],
                other_object_id: None,
                other_face_id: None,
                other_component_id: None,
                other_vertex_ids: vec![],
            });
        }
        let mut vids = BTreeSet::new();
        for v in &o.vertices {
            if v.id.is_empty() || !vids.insert(&v.id) {
                return Err("missing or duplicate vertex id".into());
            }
        }
        let mut fids = BTreeSet::new();
        let start = fs.len();
        let mut seen_faces = BTreeMap::<[usize; 3], usize>::new();
        let mut edges = BTreeMap::<(usize, usize), Vec<(usize, bool)>>::new();
        for (i, f) in o.faces.iter().enumerate() {
            if f.id.is_empty() || !fids.insert(&f.id) {
                return Err("missing or duplicate face id".into());
            }
            let mk = |kind| Finding {
                kind,
                severity: "review",
                object_id: o.id.clone(),
                face_id: Some(f.id.clone()),
                component_id: f.component_id.clone(),
                vertex_ids: f
                    .vertices
                    .iter()
                    .filter_map(|&v| o.vertices.get(v).map(|x| x.id.clone()))
                    .collect(),
                other_object_id: None,
                other_face_id: None,
                other_component_id: None,
                other_vertex_ids: vec![],
            };
            if f.vertices.iter().any(|&v| v >= o.vertices.len()) {
                r.add(mk("invalid_face_index"));
                continue;
            }
            let t = f.vertices.map(|v| mul(o.vertices[v].position, scale));
            if t.iter().any(|&x| !finite(x)) {
                r.add(mk("nonfinite_position"));
                continue;
            }
            let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
            if len(n) <= eps * eps {
                r.add(mk("degenerate_face"));
                continue;
            }
            let n = mul(n, 1. / len(n));
            if normals {
                if let Some(ns) = f.corner_normals {
                    for (corner, v) in ns.into_iter().enumerate() {
                        let cmk = |kind| {
                            let mut q = mk(kind);
                            q.vertex_ids = vec![o.vertices[f.vertices[corner]].id.clone()];
                            q
                        };
                        let l = len(v);
                        if !finite(v) {
                            r.add(cmk("corner_normal_nonfinite"));
                        } else if l <= 1e-12 {
                            r.add(cmk("corner_normal_zero"));
                        } else {
                            if (l - 1.).abs() > 1e-3 {
                                r.add(cmk("corner_normal_nonunit"));
                            }
                            let d = dot(mul(v, 1. / l), n);
                            if d < -1e-3 {
                                r.add(cmk("corner_normal_opposed_to_face"));
                            } else if d <= 1e-3 {
                                r.add(cmk("corner_normal_tangent_or_uncertain"));
                            }
                            // positive-angle smooth normals are not defects.
                        }
                    }
                } else {
                    r.count("corner_normals_missing_face");
                }
            }
            if topo {
                let mut key = f.vertices;
                key.sort_unstable();
                if let Some(&first) = seen_faces.get(&key) {
                    let mut q = mk("duplicate_indexed_face");
                    q.other_object_id = Some(o.id.clone());
                    q.other_face_id = Some(o.faces[first].id.clone());
                    q.other_component_id = o.faces[first].component_id.clone();
                    q.other_vertex_ids = o.faces[first]
                        .vertices
                        .iter()
                        .map(|&i| o.vertices[i].id.clone())
                        .collect();
                    r.add(q);
                } else {
                    seen_faces.insert(key, i);
                }
                for j in 0..3 {
                    let a = f.vertices[j];
                    let b = f.vertices[(j + 1) % 3];
                    edges
                        .entry((a.min(b), a.max(b)))
                        .or_default()
                        .push((i, a < b));
                }
            }
            fs.push(ValidFace {
                object: oi,
                face: i,
                t,
                idx: f.vertices,
            });
        }
        if let Some(c) = r.components.as_mut() {
            indexed_components(o, &fs[start..], c);
        }
        for ((a, b), e) in edges {
            let k = if e.len() == 1 {
                Some("open_boundary_edge")
            } else if e.len() > 2 {
                Some("nonmanifold_edge")
            } else if e[0].1 == e[1].1 {
                Some("inconsistent_edge_winding")
            } else {
                None
            };
            if let Some(kind) = k {
                r.add(Finding {
                    kind,
                    severity: "review",
                    object_id: o.id.clone(),
                    face_id: Some(o.faces[e[0].0].id.clone()),
                    component_id: o.faces[e[0].0].component_id.clone(),
                    vertex_ids: vec![o.vertices[a].id.clone(), o.vertices[b].id.clone()],
                    other_object_id: None,
                    other_face_id: None,
                    other_component_id: None,
                    other_vertex_ids: vec![],
                });
            }
        }
    }
    r.evaluated_valid_faces = fs.len();
    if pair || broad {
        let boxes: Vec<_> = fs
            .iter()
            .map(|f| {
                let (min, max) = bounds(f.t);
                spatial::Aabb { min, max }
            })
            .collect();
        let candidates = spatial::sweep_pairs(&boxes, eps)?;
        let examples = if broad {
            candidates
                .pairs
                .iter()
                .take(LIMIT)
                .map(|&(i, j)| {
                    let a = &fs[i];
                    let b = &fs[j];
                    let oa = &s.objects[a.object];
                    let ob = &s.objects[b.object];
                    CandidatePair {
                        object_id: oa.id.clone(),
                        face_id: oa.faces[a.face].id.clone(),
                        component_id: oa.faces[a.face].component_id.clone(),
                        vertex_ids: a.idx.iter().map(|&i| oa.vertices[i].id.clone()).collect(),
                        other_object_id: ob.id.clone(),
                        other_face_id: ob.faces[b.face].id.clone(),
                        other_component_id: ob.faces[b.face].component_id.clone(),
                        other_vertex_ids: b
                            .idx
                            .iter()
                            .map(|&i| ob.vertices[i].id.clone())
                            .collect(),
                    }
                })
                .collect()
        } else {
            vec![]
        };
        r.broad_phase = Some(BroadPhaseReport {
            input_valid_faces: fs.len(),
            candidate_pair_count: candidates.pairs.len(),
            active_pair_tests: candidates.active_pair_tests,
            sweep_axis: candidates.axis,
            examples_truncated: broad && candidates.pairs.len() > LIMIT,
            examples,
        });
        if pair {
            for (i, j) in candidates.pairs {
                let a = &fs[i];
                let b = &fs[j];
                r.pairs_checked += 1;
                let shared: Vec<_> = if a.object == b.object {
                    a.idx
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| b.idx.contains(v))
                        .map(|(i, _)| a.t[i])
                        .collect()
                } else {
                    vec![]
                };
                let c = contact(a.t, b.t, &shared, eps);
                let kind = match c {
                    Contact::Separated => continue,
                    Contact::ExpectedAdjacency => {
                        r.count("expected_adjacency");
                        continue;
                    }
                    Contact::Crossing => "triangle_crossing",
                    Contact::Touch => "triangle_touch",
                    Contact::CoplanarOverlap => "coplanar_overlap",
                    Contact::Uncertain => "uncertain_contact",
                };
                let oa = &s.objects[a.object];
                let ob = &s.objects[b.object];
                r.add(Finding {
                    kind,
                    severity: "review",
                    object_id: oa.id.clone(),
                    face_id: Some(oa.faces[a.face].id.clone()),
                    component_id: oa.faces[a.face].component_id.clone(),
                    vertex_ids: a.idx.iter().map(|&v| oa.vertices[v].id.clone()).collect(),
                    other_object_id: Some(ob.id.clone()),
                    other_face_id: Some(ob.faces[b.face].id.clone()),
                    other_component_id: ob.faces[b.face].component_id.clone(),
                    other_vertex_ids: b.idx.iter().map(|&v| ob.vertices[v].id.clone()).collect(),
                });
            }
        }
    }
    if [
        "invalid_face_index",
        "degenerate_face",
        "nonfinite_position",
    ]
    .iter()
    .any(|k| r.counts.get(k).copied().unwrap_or(0) > 0)
    {
        r.status = "partial_invalid_geometry";
    } else if r.counts.get("uncertain_contact").copied().unwrap_or(0) > 0 {
        r.status = "review_uncertain";
    }
    let invalid = r.evaluated_valid_faces != r.input_faces;
    if invalid {
        for status in r.checks.values_mut() {
            *status = "partial_invalid_geometry";
        }
    }
    if r.input_faces == 0 {
        for (check, status) in &mut r.checks {
            if *check != Check::Topology || r.input_vertices == 0 {
                *status = "unsupported_empty_mesh";
            }
        }
    }
    if normals {
        let missing = r
            .counts
            .get("corner_normals_missing_face")
            .copied()
            .unwrap_or(0);
        if missing == r.evaluated_valid_faces && missing > 0 {
            r.checks
                .insert(Check::Normals, "unsupported_missing_normals");
        } else if missing > 0 {
            r.checks.insert(Check::Normals, "partial_missing_normals");
        }
    }
    if pair && r.counts.get("uncertain_contact").copied().unwrap_or(0) > 0 {
        r.checks.insert(Check::StaticContact, "partial_uncertain");
    }
    Ok(r)
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SweepRequest {
    pub schema_version: u32,
    pub coordinate_space: CoordinateSpace,
    pub unit: Unit,
    pub thickness_m: f64,
    pub tolerance_m: f64,
    pub intervals: Vec<SweptInterval>,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SweptInterval {
    pub pair_id: String,
    pub from_revision: String,
    pub to_revision: String,
    pub start_time_s: f64,
    pub end_time_s: f64,
    pub primitives: Pair,
}
#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Pair {
    VertexFace {
        point_from: V,
        point_to: V,
        triangle_from: Tri,
        triangle_to: Tri,
    },
    EdgeEdge {
        first_from: [V; 2],
        first_to: [V; 2],
        second_from: [V; 2],
        second_to: [V; 2],
    },
}
#[derive(Debug, Serialize)]
pub struct SweepFinding {
    pub pair_id: String,
    pub from_revision: String,
    pub to_revision: String,
    pub start_time_s: f64,
    pub end_time_s: f64,
    pub status: &'static str,
    pub time_lower_bound_normalized: Option<f64>,
    pub distance_m: Option<f64>,
}
fn lerp(a: V, b: V, t: f64) -> V {
    add(a, mul(sub(b, a), t))
}
#[derive(Debug, Serialize)]
pub struct SweepReport {
    pub schema_version: u32,
    pub unit: Unit,
    pub coordinate_space: &'static str,
    pub thickness_m: f64,
    pub tolerance_m: f64,
    pub scope: &'static str,
    pub intervals: Vec<SweepFinding>,
}
pub fn sweep(s: SweepRequest) -> Result<SweepReport, String> {
    let scale = s.unit.scale();
    let h = s.thickness_m;
    let e = s.tolerance_m;
    if s.schema_version != 1 || !h.is_finite() || h <= 0. || !e.is_finite() || e <= 0. || e >= h {
        return Err("positive thickness_m and smaller positive tolerance_m required".into());
    }
    let mut out = Vec::new();
    let mut keys = BTreeSet::new();
    for i in s.intervals {
        if i.pair_id.is_empty()
            || i.from_revision.is_empty()
            || i.to_revision.is_empty()
            || !i.start_time_s.is_finite()
            || !i.end_time_s.is_finite()
            || i.end_time_s <= i.start_time_s
            || !keys.insert((
                i.pair_id.clone(),
                i.from_revision.clone(),
                i.to_revision.clone(),
                i.start_time_s.to_bits(),
                i.end_time_s.to_bits(),
            ))
        {
            return Err("invalid or duplicate interval identity".into());
        }
        let (a, b, c, d, kind) = match i.primitives {
            Pair::VertexFace {
                point_from,
                point_to,
                triangle_from,
                triangle_to,
            } => (
                vec![point_from],
                vec![point_to],
                triangle_from.to_vec(),
                triangle_to.to_vec(),
                0,
            ),
            Pair::EdgeEdge {
                first_from,
                first_to,
                second_from,
                second_to,
            } => (
                first_from.to_vec(),
                first_to.to_vec(),
                second_from.to_vec(),
                second_to.to_vec(),
                1,
            ),
        };
        if a.iter()
            .chain(b.iter())
            .chain(c.iter())
            .chain(d.iter())
            .any(|&v| !finite(v))
        {
            return Err("nonfinite primitive coordinates".into());
        }
        // Conservative speed bound for linearly interpolated points (ordinary floating point reference).
        let speed = (a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| len(sub(y, x)))
            .fold(0., f64::max)
            + c.iter()
                .zip(&d)
                .map(|(&x, &y)| len(sub(y, x)))
                .fold(0., f64::max))
            * scale;
        let dist = |t| {
            let x: Vec<_> = a.iter().zip(&b).map(|(&u, &v)| lerp(u, v, t)).collect();
            let y: Vec<_> = c.iter().zip(&d).map(|(&u, &v)| lerp(u, v, t)).collect();
            scale
                * if kind == 0 {
                    point_tri(x[0], [y[0], y[1], y[2]])
                } else {
                    edge_distance([x[0], x[1]], [y[0], y[1]])
                }
        };
        let mut t = 0.;
        let initial = dist(0.);
        let mut status = if initial < h - e {
            "initial_overlap"
        } else {
            "uncertain"
        };
        let mut when = if status == "initial_overlap" {
            Some(0.)
        } else {
            None
        };
        let mut dm = Some(initial);
        if status != "initial_overlap" {
            for _ in 0..128 {
                let g = dist(t);
                dm = Some(g);
                if g <= h + e {
                    status = "contact_or_grazing";
                    when = Some(t);
                    break;
                }
                if speed == 0. {
                    status = "separated_reference";
                    when = None;
                    break;
                }
                let step = (g - h) / speed;
                if t + step > 1. {
                    status = "separated_reference";
                    when = None;
                    break;
                }
                if step <= 1e-12 {
                    when = Some(t);
                    break;
                }
                t += step;
            }
        }
        out.push(SweepFinding {
            pair_id: i.pair_id,
            from_revision: i.from_revision,
            to_revision: i.to_revision,
            start_time_s: i.start_time_s,
            end_time_s: i.end_time_s,
            status,
            time_lower_bound_normalized: when,
            distance_m: dm,
        });
    }
    Ok(SweepReport{schema_version:1,unit:s.unit,coordinate_space:"world",thickness_m:h,tolerance_m:e,
       scope:"explicit linear VF/EE primitive intervals only; ordinary f64 conservative advancement reference, no arbitrary mesh CCD, no certification, no automatic repair",intervals:out})
}
#[cfg(test)]
mod tests {
    use super::*;
    const E: f64 = 1e-6;
    #[test]
    fn triangle_classification() {
        let a = [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]];
        let b = [[0.5, 0.5, -1.], [0.5, 0.5, 1.], [1.5, 0.5, 0.]];
        assert_eq!(contact(a, b, &[], E), Contact::Crossing);
        let c = [[0.2, 0.2, 0.], [0.8, 0.2, 0.], [0.2, 0.8, 0.]];
        assert_eq!(contact(a, c, &[], E), Contact::CoplanarOverlap);
        let d = [[0., 0., 0.], [2., 0., 0.], [1., -1., 0.]];
        assert_eq!(contact(a, d, &[a[0], a[1]], E), Contact::ExpectedAdjacency);
        assert_eq!(contact(a, d, &[], E), Contact::Touch);
        let w = [
            [0., 0., 0.0000005],
            [2., 0., 0.0000005],
            [0., 2., 0.0000005],
        ];
        assert_eq!(contact(a, w, &[], E), Contact::Uncertain);
        assert_eq!(
            contact(a, w.map(|v| add(v, [0., 0., 1.])), &[], E),
            Contact::Separated
        );
        // Adjacent duplicate surface is overlap, not suppressed by sharing all 3 vertices.
        assert_eq!(contact(a, a, &a, E), Contact::CoplanarOverlap);
    }
    #[test]
    fn topology_and_authored_normals() {
        let s:Snapshot=serde_json::from_value(serde_json::json!({"schema_version":1,"coordinate_space":"world","revision":"r1","unit":"meters","tolerance_m":E,"objects":[{"id":"o","transform_determinant":-1.,"vertices":[{"id":"v0","position":[0.,0.,0.]},{"id":"v1","position":[1.,0.,0.]},{"id":"v2","position":[0.,1.,0.]},{"id":"v3","position":[0.,-1.,0.]},{"id":"v4","position":[0.,0.,1.]}],"faces":[{"id":"f0","vertices":[0,1,2],"corner_normals":[[0.,0.,-1.],[0.,0.,0.],[0.,0.,2.]]},{"id":"f1","vertices":[0,1,3],"corner_normals":[[0.,-0.6,-0.8],[0.,0.,-1.],[0.,0.,-1.]]},{"id":"f2","vertices":[0,1,4]},{"id":"bad","vertices":[0,1,99]},{"id":"zero","vertices":[0,0,1]}]}]})).unwrap();
        let r = inspect(s).unwrap();
        for k in [
            "mirrored_transform",
            "corner_normal_opposed_to_face",
            "corner_normal_zero",
            "corner_normal_nonunit",
            "invalid_face_index",
            "degenerate_face",
            "nonmanifold_edge",
            "open_boundary_edge",
        ] {
            assert_eq!(r.counts[k], if k == "open_boundary_edge" { 6 } else { 1 });
        }
    }
    #[test]
    fn inconsistent_winding_and_smooth_normal() {
        let s:Snapshot=serde_json::from_value(serde_json::json!({"schema_version":1,"coordinate_space":"world","revision":"r2","unit":"centimeters","tolerance_m":E,"objects":[{"id":"o","transform_determinant":1.,"vertices":[{"id":"a","position":[0.,0.,0.]},{"id":"b","position":[100.,0.,0.]},{"id":"c","position":[0.,100.,0.]},{"id":"d","position":[0.,-100.,0.]}],"faces":[{"id":"p","vertices":[0,1,2],"corner_normals":[[0.,0.6,0.8],[0.,0.6,0.8],[0.,0.6,0.8]]},{"id":"q","vertices":[0,1,3],"corner_normals":[[0.,0.,-1.],[0.,0.,-1.],[0.,0.,-1.]]}]}]})).unwrap();
        let r = inspect(s).unwrap();
        assert_eq!(r.counts["inconsistent_edge_winding"], 1);
        assert_eq!(r.counts["expected_adjacency"], 1);
        assert!(!r.counts.contains_key("corner_normal_opposed_to_face"));
        assert!(!r.counts.contains_key("corner_normal_nonunit"));
    }
    #[test]
    fn oriented_box_and_self_crossing() {
        let pts = [
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 1.],
            [1., 1., 1.],
            [0., 1., 1.],
        ];
        let tris = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let make = |id: &str, pts: &[V], tris: &[[usize; 3]]| Object {
            id: id.into(),
            transform_determinant: 1.,
            vertices: pts
                .iter()
                .enumerate()
                .map(|(i, &position)| Vertex {
                    id: format!("v{i}"),
                    position,
                })
                .collect(),
            faces: tris
                .iter()
                .enumerate()
                .map(|(i, &vertices)| Face {
                    id: format!("f{i}"),
                    component_id: Some("shell".into()),
                    vertices,
                    corner_normals: None,
                })
                .collect(),
        };
        let s = Snapshot {
            schema_version: 1,
            coordinate_space: CoordinateSpace::World,
            checks: vec![Check::Topology, Check::StaticContact],
            revision: "box".into(),
            unit: Unit::Meters,
            tolerance_m: E,
            objects: vec![make("box", &pts, &tris)],
        };
        let b = inspect(s).unwrap();
        for k in [
            "open_boundary_edge",
            "inconsistent_edge_winding",
            "nonmanifold_edge",
            "triangle_crossing",
            "coplanar_overlap",
            "triangle_touch",
            "uncertain_contact",
        ] {
            assert!(!b.counts.contains_key(k), "unexpected {k}: {:?}", b.counts);
        }
        assert!(b.counts["expected_adjacency"] > 0);
        let p = [
            [0., 0., 0.],
            [2., 0., 0.],
            [0., 2., 0.],
            [0.5, 0.5, -1.],
            [0.5, 0.5, 1.],
            [1.5, 0.5, 0.],
        ];
        let s = Snapshot {
            schema_version: 1,
            coordinate_space: CoordinateSpace::World,
            checks: vec![Check::StaticContact],
            revision: "cross".into(),
            unit: Unit::Meters,
            tolerance_m: E,
            objects: vec![make("self", &p, &[[0, 1, 2], [3, 4, 5]])],
        };
        let r = inspect(s).unwrap();
        assert_eq!(r.counts["triangle_crossing"], 1);
        assert_eq!(r.findings[0].other_object_id.as_deref(), Some("self"));
    }
    #[test]
    fn swept_reentry_and_refusal() {
        let tri = [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]];
        let mut v = Vec::new();
        for (j, (a, b)) in [(0.02, -0.02), (0.02, 0.04), (-0.02, 0.02), (0.0002, 0.04)]
            .into_iter()
            .enumerate()
        {
            v.push(SweptInterval {
                pair_id: "same".into(),
                from_revision: format!("r{j}"),
                to_revision: format!("r{}", j + 1),
                start_time_s: j as f64,
                end_time_s: (j + 1) as f64,
                primitives: Pair::VertexFace {
                    point_from: [0.5, 0.5, a],
                    point_to: [0.5, 0.5, b],
                    triangle_from: tri,
                    triangle_to: tri,
                },
            });
        }
        v.push(SweptInterval {
            pair_id: "edge".into(),
            from_revision: "r1".into(),
            to_revision: "r2".into(),
            start_time_s: 0.,
            end_time_s: 1.,
            primitives: Pair::EdgeEdge {
                first_from: [[-1., 0., 0.], [1., 0., 0.]],
                first_to: [[-1., 0., 0.], [1., 0., 0.]],
                second_from: [[0., 0.02, -1.], [0., 0.02, 1.]],
                second_to: [[0., -0.02, -1.], [0., -0.02, 1.]],
            },
        });
        let r = sweep(SweepRequest {
            schema_version: 1,
            coordinate_space: CoordinateSpace::World,
            unit: Unit::Meters,
            thickness_m: 0.0015,
            tolerance_m: 1e-7,
            intervals: v,
        })
        .unwrap();
        let val = serde_json::to_value(r).unwrap();
        let a = val["intervals"].as_array().unwrap();
        assert_eq!(a[0]["status"], "contact_or_grazing");
        assert_eq!(a[1]["status"], "separated_reference");
        assert_eq!(a[2]["status"], "contact_or_grazing");
        assert_eq!(a[3]["status"], "initial_overlap");
        assert_eq!(a[4]["status"], "contact_or_grazing");
        assert!((a[0]["time_lower_bound_normalized"].as_f64().unwrap() - 0.4625).abs() < 1e-6);
    }
}
