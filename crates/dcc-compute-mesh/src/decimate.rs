//! Deterministic bounded edge-restricted quadric simplification.
mod adaptive;
pub mod attributes;
pub mod character;
mod contour;
pub mod crossings;
mod guard;
pub mod morph;
mod parallel;
mod progressive;
pub mod quads;
pub mod review;
mod signal;
pub mod skin;
pub mod surface;
pub mod topology_guides;

use crate::{
    dot,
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
    /// Weight of projected contour planes. Zero keeps the geometry-only objective.
    #[serde(default)]
    pub silhouette_weight: f64,
    /// A locked point may absorb an unlocked neighbor without moving.
    #[serde(default)]
    pub allow_locked_targets: bool,
    /// Permit one-face contractions along unprotected open outlines.
    #[serde(default)]
    pub simplify_boundary: bool,
    #[serde(default)]
    pub shape_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_min_angle_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_guides: Option<character::Policy>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub quad_materials: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_crossing_tolerance_m: Option<f64>,
    #[serde(default, skip_serializing_if = "crossings::Scope::strict")]
    pub layer_scope: crossings::Scope,
    #[serde(default)]
    pub protected_edges: Vec<[String; 2]>,
    #[serde(default)]
    pub face_materials: Materials,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attributes: Option<attributes::Attributes>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character: Option<character::Policy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<review::Policy>,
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
    pub quad_candidates: Option<Vec<quads::Pair>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_audit: Option<crossings::Audit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attributes: Option<attributes::AttributeReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allocation: Option<character::Allocation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology_audit: Option<topology_guides::Audit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review: Option<review::Review>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silhouette_cost_m2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture_cost_m2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_cost_m2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology_cost_m2: Option<f64>,
}
#[derive(Clone, Copy, Default)]
struct Quadric([[f64; 4]; 4]);
impl Quadric {
    fn plane(n: V, p: V, weight: f64) -> Self {
        let plane = [n[0], n[1], n[2], -dot(n, p)];
        Self(plane.map(|x| plane.map(|y| x * y * weight)))
    }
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
    fn segment_parameter(&self, a: V, b: V) -> f64 {
        let extend = |[x, y, z]: V, w| [x, y, z, w];
        let d = extend(sub(b, a), 0.);
        let denom = self.evaluate(d, d);
        if denom > 1e-20 {
            (-self.evaluate(d, extend(a, 1.)) / denom).clamp(0., 1.)
        } else {
            0.5
        }
    }
}
fn quadrics(o: &Object, points: &[V]) -> Vec<Quadric> {
    let mut qs = vec![Quadric::default(); points.len()];
    for f in &o.faces {
        let tri = f.vertices.map(|i| points[i]);
        let raw = edit::normal(tri);
        let n = mul(raw, 1. / len(raw));
        let q = Quadric::plane(n, tri[0], 1.);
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

/// Solve several triangle budgets independently against the original request.
/// The list replaces the single target. Results preserve caller order. This is
/// a typed SDK convenience for inputs larger than a transport frame.
pub fn decimate_levels(source: &Request, targets: &[usize]) -> Result<Vec<Report>, String> {
    if !(1..=8).contains(&targets.len())
        || targets
            .iter()
            .any(|&n| n == 0 || n > source.object.faces.len())
        || targets.iter().copied().collect::<BTreeSet<_>>().len() != targets.len()
    {
        return Err("expected one to eight distinct valid face targets".into());
    }
    // The inner verifier uses up to eight workers. Run a second solve only
    // where both worker groups fit, and never launch all levels at once.
    let parallelism = std::thread::available_parallelism().map_or(1, usize::from);
    let lanes = if parallelism >= 2 * parallel::MAX_WORKERS {
        2
    } else {
        1
    };
    parallel::ordered(targets, lanes, |&target| {
        let mut request = source.clone();
        request.target_faces = Some(target);
        request.target_ratio = None;
        decimate(request)
    })
}

pub fn decimate(mut r: Request) -> Result<Report, String> {
    if let Some(policy) = r.review.take() {
        review::run(r, policy)
    } else {
        solve(r, None, None).map(|(report, _)| report)
    }
}
fn solve(
    mut r: Request,
    policy: Option<&review::Policy>,
    sequence: Option<&adaptive::Sequence>,
) -> Result<(Report, f64), String> {
    if r.schema_version != 1
        || !id(&r.revision)
        || !(1..=100_000).contains(&r.max_collapses)
        || r.max_deviation_m.is_some_and(|d| !d.is_finite() || d < 0.)
        || !(0.0..=1e6).contains(&r.silhouette_weight)
        || !(0.0..=100.).contains(&r.shape_weight)
        || r.topology_min_angle_deg
            .is_some_and(|x| !(0.0..=60.).contains(&x))
    {
        return Err("invalid revision or simplification budget".into());
    }
    if r.layer_crossing_tolerance_m
        .is_some_and(|e| !(1e-12..=1.).contains(&e) || r.max_deviation_m.is_none())
    {
        return Err("layer protection needs a positive tolerance and explicit rest bound".into());
    }
    if !r.layer_scope.strict() && r.layer_crossing_tolerance_m.is_none() {
        return Err("layer scope requires explicit tolerance".into());
    }
    let o = &r.object;
    let t = edit::validate_fields(o, r.unit, &r.face_materials)?;
    let target = match (r.target_faces, r.target_ratio) {
        (Some(f), None) if f >= 1 && f <= o.faces.len() => f,
        (None, Some(x)) if x > 0. && x <= 1. => (x * o.faces.len() as f64).ceil() as usize,
        _ => return Err("supply one valid target_faces or target_ratio".into()),
    };
    let mut locked = edit::locked(
        o,
        &t,
        &r.face_materials,
        &r.protected_edges,
        r.feature_angle_deg,
        !r.simplify_boundary,
    )?;
    let guide_policy = r.topology_guides.as_ref().or(r.character.as_ref());
    let guides = topology_guides::Guides::build(o, &t, guide_policy)?;
    for i in guides.hard_vertices() {
        locked.insert(o.vertices[i].id.clone());
    }
    let dense = r.silhouette_weight > 0.;
    let mut asset = r
        .attributes
        .take()
        .map(|fields| attributes::State::prepare(fields, o, &t, &r.face_materials, &mut locked, &r))
        .transpose()?;
    if let (Some(state), Some(seq)) = (&mut asset, sequence) {
        state.guard_frames(seq, &r)?;
    }
    let pins = r
        .character
        .as_ref()
        .map(|c| character::layer_pins(c, o, &t, asset.as_ref()))
        .transpose()?
        .unwrap_or_default();
    for &i in &pins {
        locked.insert(o.vertices[i].id.clone());
        if let Some(s) = &mut asset {
            s.seams[i] = false;
        }
    }
    let mut plan = r
        .character
        .as_ref()
        .map(|c| character::Plan::new(c, o, &t, asset.as_ref(), target))
        .transpose()?;
    let before = edit::quality(o, &t);
    let source = edit::triangles(o, r.unit);
    let contour = dense
        .then(|| contour::planes(o, &t, &t.points, r.silhouette_weight))
        .transpose()?;
    let guard = r
        .max_deviation_m
        .map(|d| guard::Guard::new(source.clone(), d, dense).protect(o, &r))
        .transpose()?;
    let mut mesh = progressive::Mesh::new(
        o,
        &t,
        &locked,
        contour,
        &r,
        asset
            .as_mut()
            .map(|s| std::mem::take(&mut s.seams))
            .unwrap_or_else(|| vec![false; o.vertices.len()]),
        guides,
    );
    if let Some(p) = policy.filter(|p| p.texture_weight_m > 0.) {
        let surface = asset
            .as_ref()
            .and_then(|s| s.surface())
            .ok_or("missing texture fields")?;
        mesh.texture = Some(signal::Metric::build(
            o,
            &t,
            surface,
            &r.face_materials,
            &p.signals,
            p.texture_weight_m,
        ));
    }
    drop(t);
    let stop_reason = mesh.reduce(&r, target, &mut asset, guard, &mut plan);
    let (out, vertex_map) = mesh.compact(o);
    let topology = Topology::new(&out, r.unit)?;
    let after = edit::quality(&out, &topology);
    let (sampled_deviation, rest) = guard::audit(&source, &edit::triangles(&out, r.unit), None)?;
    if r.max_deviation_m.is_some_and(|d| rest.max_m > d) {
        return Err("final sampled deviation exceeds the declared limit".into());
    }
    let p95 = rest.p95_m;
    let attributes = asset
        .map(|state| state.finish(&out, &topology, rest))
        .transpose()?;
    let mut face_map: BTreeMap<_, _> = o.faces.iter().map(|f| (f.id.clone(), None)).collect();
    let mut materials = Materials::new();
    for f in &out.faces {
        face_map.insert(f.id.clone(), Some(f.id.clone()));
        if let Some(m) = r.face_materials.get(&f.id) {
            materials.insert(f.id.clone(), m.clone());
        }
    }
    let layer_audit = r
        .layer_crossing_tolerance_m
        .map(|eps| -> Result<crossings::Audit, String> {
            let slots: Vec<_> = o
                .faces
                .iter()
                .enumerate()
                .filter_map(|(i, f)| face_map[&f.id].as_ref().map(|_| i))
                .collect();
            let rest = crossings::compare(o, &source, &edit::triangles(&out, r.unit), &slots, eps)?;
            Ok(crossings::Audit {
                tolerance_m: eps,
                rest,
                rejected_steps: mesh.crossing_rejections,
                scope: r.layer_scope,
            })
        })
        .transpose()?;
    let quad_candidates = (!r.quad_materials.is_empty())
        .then(|| {
            quads::candidates(
                &out,
                &topology,
                &materials,
                attributes.as_ref().and_then(|a| a.fields.surface.as_ref()),
                &r.quad_materials,
            )
        })
        .transpose()?;
    Ok((
        Report {
            quad_candidates,
            layer_audit,
            review: None,
            schema_version: 1,
            revision: r.revision,
            unit: r.unit,
            target_faces: target,
            stop_reason,
            before,
            after,
            sampled_deviation,
            locked_vertices: locked,
            attributes,
            allocation: plan.map(|p| p.finish(pins.len())),
            topology_audit: guide_policy.map(|_| mesh.topology_audit()),
            vertex_map,
            face_map,
            face_materials: materials,
            collapses: mesh.collapses,
            object: out,
        },
        p95,
    ))
}
