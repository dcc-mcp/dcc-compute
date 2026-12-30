//! Deterministic read-only point-to-triangle surface correspondence.
//!
//! The operation keeps candidate search separate from the verified closest-point
//! predicate. A small median-split AABB tree narrows candidates, then the exact
//! point-to-triangle routine evaluates every surviving face. Ties within the
//! declared physical tolerance are returned as `ambiguous` so callers never
//! silently transfer attributes across folded, mirrored, or chart-separated
//! surfaces.

use crate::{cross, dot, finite, len, sub, Unit, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SCHEMA_VERSION: u32 = 1;
const MAX_FACES: usize = 1_000_000;
const MAX_VISITS: usize = 8_000_000;
const MAX_TIE_IDS: usize = 100_000;
const MAX_QUERIES: usize = 100_000;
const MAX_ID_BYTES: usize = 256;
const LEAF_SIZE: usize = 8;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CorrespondenceRequest {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    /// Physical ambiguity and acceptance tolerance in metres.
    pub tolerance_m: f64,
    pub faces: Vec<CorrespondenceFace>,
    pub queries: Vec<CorrespondenceQuery>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CorrespondenceFace {
    pub object_id: String,
    pub face_id: String,
    #[serde(default)]
    pub component_id: Option<String>,
    #[serde(default)]
    pub material_id: Option<String>,
    #[serde(default)]
    pub chart_id: Option<String>,
    /// Vertices are expressed in the declared `unit` and world coordinate space.
    pub vertices: [V; 3],
    /// Optional caller-authored normal. When omitted, the geometric winding
    /// normal is used. Either way the returned normal is unit length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<V>,
    /// One authored UV set in face corner order. Requires a chart identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corner_uvs: Option<[[f64; 2]; 3]>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CorrespondenceQuery {
    pub id: String,
    /// Point expressed in the request's declared unit and world coordinate space.
    pub position: V,
    #[serde(default)]
    pub object_id: Option<String>,
    #[serde(default)]
    pub component_id: Option<String>,
    #[serde(default)]
    pub material_id: Option<String>,
    #[serde(default)]
    pub chart_id: Option<String>,
    /// Optional physical acceptance radius. A result outside this radius is
    /// explicit `unmapped`, even when a closest face exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_distance_m: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorrespondenceResult {
    pub id: String,
    pub status: &'static str,
    pub object_id: Option<String>,
    pub face_id: Option<String>,
    pub component_id: Option<String>,
    pub material_id: Option<String>,
    pub chart_id: Option<String>,
    /// Closest point in the request's declared unit, not metres.
    pub closest_point: Option<V>,
    pub barycentric: Option<[f64; 3]>,
    /// Physical distance in metres.
    pub distance_m: Option<f64>,
    pub normal: Option<V>,
    pub interpolated_uv: Option<[f64; 2]>,
    pub tie_face_ids: Vec<String>,
    pub candidate_faces_evaluated: usize,
    pub visited_bvh_nodes: usize,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorrespondenceReport {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub tolerance_m: f64,
    pub face_count: usize,
    pub query_count: usize,
    pub indexed_face_count: usize,
    pub skipped_degenerate_faces: usize,
    pub bvh_node_count: usize,
    pub results: Vec<CorrespondenceResult>,
}

#[derive(Debug, Clone)]
struct FaceRecord {
    face: CorrespondenceFace,
    bounds: Bounds,
    normal: V,
    key: String,
}

#[derive(Debug, Clone)]
struct BvhNode {
    min: V,
    max: V,
    left: Option<usize>,
    right: Option<usize>,
    faces: Vec<usize>,
}

#[derive(Debug)]
struct SurfaceIndex {
    faces: Vec<FaceRecord>,
    nodes: Vec<BvhNode>,
    root: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct ClosestPoint {
    point: V,
    barycentric: [f64; 3],
}

#[derive(Debug)]
struct SearchHit {
    face_index: usize,
    closest: ClosestPoint,
    distance_input: f64,
}

fn valid_id(value: &str, label: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if value.len() > MAX_ID_BYTES {
        return Err(format!("{label} exceeds {MAX_ID_BYTES} UTF-8 bytes"));
    }
    Ok(())
}

fn valid_optional_id(value: Option<&str>, label: &str) -> Result<(), String> {
    if let Some(value) = value {
        valid_id(value, label)?;
    }
    Ok(())
}

fn finite_vec(value: V, label: &str) -> Result<(), String> {
    if !finite(value) || value.iter().any(|x| x.abs() > 1e30) {
        return Err(format!(
            "{label} must contain finite values with magnitude at most 1e30"
        ));
    }
    Ok(())
}

fn min3(a: V, b: V, c: V) -> V {
    [
        a[0].min(b[0]).min(c[0]),
        a[1].min(b[1]).min(c[1]),
        a[2].min(b[2]).min(c[2]),
    ]
}

fn max3(a: V, b: V, c: V) -> V {
    [
        a[0].max(b[0]).max(c[0]),
        a[1].max(b[1]).max(c[1]),
        a[2].max(b[2]).max(c[2]),
    ]
}

fn point_aabb_distance(point: V, min: V, max: V) -> f64 {
    let mut squared = 0.;
    for axis in 0..3 {
        let delta = if point[axis] < min[axis] {
            min[axis] - point[axis]
        } else if point[axis] > max[axis] {
            point[axis] - max[axis]
        } else {
            0.
        };
        squared += delta * delta;
    }
    squared.sqrt()
}

#[derive(Debug, Clone, Copy)]
struct Bounds {
    min: V,
    max: V,
    centroid: V,
}
impl Bounds {
    fn new([a, b, c]: crate::Tri) -> Self {
        Self {
            min: min3(a, b, c),
            max: max3(a, b, c),
            centroid: std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.),
        }
    }
}

/// Unfiltered nearest-surface searches over validated triangles. Shares the
/// correspondence tree and its deterministic partition order, without IDs or ties.
pub(crate) struct DistanceIndex {
    nodes: Vec<BvhNode>,
}

impl DistanceIndex {
    pub(crate) fn new(triangles: &[crate::Tri]) -> Self {
        let bounds: Vec<_> = triangles.iter().copied().map(Bounds::new).collect();
        let mut indices: Vec<_> = (0..triangles.len()).collect();
        let mut nodes = Vec::new();
        build_node(&mut indices, &bounds, &mut nodes);
        Self { nodes }
    }

    /// Refit the same indexed triangles after deformation, keeping leaf
    /// membership stable. Children always follow their parent in storage.
    pub(crate) fn refit(&mut self, triangles: &[crate::Tri]) {
        for i in (0..self.nodes.len()).rev() {
            let node = &self.nodes[i];
            let (lo, hi) = if let (Some(l), Some(r)) = (node.left, node.right) {
                let (a, b) = (&self.nodes[l], &self.nodes[r]);
                (
                    std::array::from_fn(|k| a.min[k].min(b.min[k])),
                    std::array::from_fn(|k| a.max[k].max(b.max[k])),
                )
            } else {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for &f in &node.faces {
                    for p in triangles[f] {
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                }
                (lo, hi)
            };
            self.nodes[i].min = lo;
            self.nodes[i].max = hi;
        }
    }

    /// Stop early only if a witness already satisfies the requested cutoff.
    pub(crate) fn distance(
        &self,
        triangles: &[crate::Tri],
        p: V,
        cutoff: f64,
        work: &mut usize,
    ) -> Result<f64, &'static str> {
        self.witness(triangles, p, cutoff, work).map(|hit| hit.0)
    }
    pub(crate) fn witness(
        &self,
        triangles: &[crate::Tri],
        p: V,
        cutoff: f64,
        work: &mut usize,
    ) -> Result<(f64, usize), &'static str> {
        let mut face = 0;
        let mut best = f64::INFINITY;
        // The tree is bisected by face count and the edit domain has at most 200k faces.
        let mut stack = [0usize; 32];
        let mut top = 1;
        let bound = |i: usize| point_aabb_distance(p, self.nodes[i].min, self.nodes[i].max);
        while top > 0 {
            top -= 1;
            let index = stack[top];
            let node = &self.nodes[index];
            *work = work
                .checked_sub(1 + node.faces.len())
                .ok_or("work_budget")?;
            if bound(index) > best {
                continue;
            }
            if let (Some(a), Some(b)) = (node.left, node.right) {
                let (near, far) = if bound(a) <= bound(b) { (a, b) } else { (b, a) };
                stack[top] = far;
                stack[top + 1] = near;
                top += 2;
            } else {
                for &f in &node.faces {
                    let distance = crate::point_tri(p, triangles[f]);
                    if distance < best {
                        best = distance;
                        face = f;
                    }
                    if best <= cutoff {
                        return Ok((best, face));
                    }
                }
            }
        }
        Ok((best, face))
    }
}

/// Per-solve overlap queries for a changing topology. A deleted slot can
/// retain its conservative box, but cannot contribute a narrow-phase hit.
pub(crate) struct EditableIndex {
    tree: DistanceIndex,
    parent: Vec<usize>,
    leaf: Vec<usize>,
}
impl EditableIndex {
    pub(crate) fn new(triangles: &[crate::Tri]) -> Self {
        let tree = DistanceIndex::new(triangles);
        let mut parent = vec![0; tree.nodes.len()];
        let mut leaf = vec![0; triangles.len()];
        for (i, n) in tree.nodes.iter().enumerate() {
            if let (Some(l), Some(r)) = (n.left, n.right) {
                parent[l] = i;
                parent[r] = i;
            }
            for &f in &n.faces {
                leaf[f] = i;
            }
        }
        Self { tree, parent, leaf }
    }
    pub(crate) fn grow(&mut self, slot: usize, triangle: crate::Tri) {
        let b = Bounds::new(triangle);
        let mut i = self.leaf[slot];
        loop {
            let node = &mut self.tree.nodes[i];
            if (0..3).all(|k| node.min[k] <= b.min[k] && b.max[k] <= node.max[k]) {
                break;
            }
            for k in 0..3 {
                node.min[k] = node.min[k].min(b.min[k]);
                node.max[k] = node.max[k].max(b.max[k]);
            }
            if i == 0 {
                break;
            }
            i = self.parent[i];
        }
    }
    pub(crate) fn overlap(
        &self,
        t: crate::Tri,
        eps: f64,
        work: &mut usize,
        mut test: impl FnMut(usize) -> bool,
    ) -> Result<bool, &'static str> {
        let b = Bounds::new(t);
        let mut stack = [0usize; 32];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let node = &self.tree.nodes[stack[top]];
            *work = work
                .checked_sub(1 + node.faces.len())
                .ok_or("work_budget")?;
            if (0..3).any(|k| node.max[k] + eps < b.min[k] || b.max[k] + eps < node.min[k]) {
                continue;
            }
            if let (Some(l), Some(r)) = (node.left, node.right) {
                stack[top] = l;
                stack[top + 1] = r;
                top += 2;
            } else if node.faces.iter().copied().any(&mut test) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn build_node(indices: &mut [usize], faces: &[Bounds], nodes: &mut Vec<BvhNode>) -> usize {
    let node_index = nodes.len();
    nodes.push(BvhNode {
        min: [f64::INFINITY; 3],
        max: [f64::NEG_INFINITY; 3],
        left: None,
        right: None,
        faces: Vec::new(),
    });

    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for &face_index in indices.iter() {
        let face = &faces[face_index];
        for axis in 0..3 {
            min[axis] = min[axis].min(face.min[axis]);
            max[axis] = max[axis].max(face.max[axis]);
        }
    }

    if indices.len() <= LEAF_SIZE {
        let mut leaf_faces = indices.to_vec();
        leaf_faces.sort_unstable();
        nodes[node_index] = BvhNode {
            min,
            max,
            left: None,
            right: None,
            faces: leaf_faces,
        };
        return node_index;
    }

    let mut axis = 0;
    let mut span = max[0] - min[0];
    for candidate in 1..3 {
        let candidate_span = max[candidate] - min[candidate];
        if candidate_span > span {
            axis = candidate;
            span = candidate_span;
        }
    }
    indices.sort_unstable_by(|&a, &b| {
        faces[a].centroid[axis]
            .total_cmp(&faces[b].centroid[axis])
            .then(a.cmp(&b))
    });
    let split = indices.len() / 2;
    let (left_indices, right_indices) = indices.split_at_mut(split);
    let left = build_node(left_indices, faces, nodes);
    let right = build_node(right_indices, faces, nodes);
    nodes[node_index] = BvhNode {
        min,
        max,
        left: Some(left),
        right: Some(right),
        faces: Vec::new(),
    };
    node_index
}

fn normalize(value: V) -> Option<V> {
    let length = len(value);
    if length.is_finite() && length > 0.0 {
        Some(value.map(|component| component / length))
    } else {
        None
    }
}

fn identity(face: &CorrespondenceFace) -> String {
    fn escape(id: &str) -> String {
        id.replace('%', "%25").replace(':', "%3A")
    }
    format!("{}::{}", escape(&face.object_id), escape(&face.face_id))
}

fn make_face(face: CorrespondenceFace) -> Result<Option<FaceRecord>, String> {
    valid_id(&face.object_id, "face.object_id")?;
    valid_id(&face.face_id, "face.face_id")?;
    valid_optional_id(face.component_id.as_deref(), "face.component_id")?;
    valid_optional_id(face.material_id.as_deref(), "face.material_id")?;
    valid_optional_id(face.chart_id.as_deref(), "face.chart_id")?;
    for (index, vertex) in face.vertices.iter().enumerate() {
        finite_vec(*vertex, &format!("face.vertices[{index}]"))?;
    }
    if let Some(uvs) = face.corner_uvs {
        if face.chart_id.is_none() || uvs.iter().flatten().any(|v| !v.is_finite()) {
            return Err("corner UVs require a chart and finite coordinates".into());
        }
    }
    if let Some(normal) = face.normal {
        finite_vec(normal, "face.normal")?;
    }
    let [a, b, c] = face.vertices;
    let ab = sub(b, a);
    let ac = sub(c, a);
    let area = cross(ab, ac);
    let span = len(ab).max(len(ac)).max(len(sub(c, b)));
    if span < 1e-30 || len(area) <= span * span * 1e-12 {
        return Ok(None);
    }
    let normal = normalize(face.normal.unwrap_or(area)).ok_or("invalid face normal")?;
    let bounds = Bounds::new(face.vertices);
    let key = identity(&face);
    Ok(Some(FaceRecord {
        face,
        bounds,
        normal,
        key,
    }))
}

impl SurfaceIndex {
    fn build(mut faces: Vec<FaceRecord>) -> Self {
        faces.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        let mut nodes = Vec::new();
        let mut indices: Vec<_> = (0..faces.len()).collect();
        let root = if indices.is_empty() {
            None
        } else {
            let bounds: Vec<_> = faces.iter().map(|f| f.bounds).collect();
            Some(build_node(&mut indices, &bounds, &mut nodes))
        };
        Self { faces, nodes, root }
    }

    fn matches(face: &CorrespondenceFace, query: &CorrespondenceQuery) -> bool {
        query
            .object_id
            .as_deref()
            .is_none_or(|id| face.object_id == id)
            && query
                .component_id
                .as_deref()
                .is_none_or(|id| face.component_id.as_deref() == Some(id))
            && query
                .material_id
                .as_deref()
                .is_none_or(|id| face.material_id.as_deref() == Some(id))
            && query
                .chart_id
                .as_deref()
                .is_none_or(|id| face.chart_id.as_deref() == Some(id))
    }

    fn query(
        &self,
        query: &CorrespondenceQuery,
        tolerance_input: f64,
        scale: f64,
        budget: &mut usize,
    ) -> Result<CorrespondenceResult, String> {
        let limit = query
            .max_distance_m
            .map(|m| m / scale)
            .unwrap_or(f64::INFINITY);
        let mut pending: Vec<_> = self.root.into_iter().collect();
        let mut best: Option<SearchHit> = None;
        let mut nearest = limit;
        let mut ties = Vec::new();
        let mut candidate_faces_evaluated = 0;
        let mut visited_bvh_nodes = 0;
        let bound =
            |id: usize| point_aabb_distance(query.position, self.nodes[id].min, self.nodes[id].max);
        while let Some(node_index) = pending.pop() {
            *budget = budget
                .checked_sub(1)
                .ok_or("surface query exceeds node budget")?;
            if bound(node_index) > limit.min(nearest + tolerance_input) {
                continue;
            }
            visited_bvh_nodes += 1;
            let node = &self.nodes[node_index];
            if let (Some(l), Some(r)) = (node.left, node.right) {
                // LIFO visits the closer child first. Bounds are checked on pop.
                pending.extend(if bound(l) <= bound(r) { [r, l] } else { [l, r] });
                continue;
            }
            for &face_index in &node.faces {
                let face = &self.faces[face_index].face;
                if !Self::matches(face, query) {
                    continue;
                }
                candidate_faces_evaluated += 1;
                let [a, b, c] = face.vertices;
                let closest = closest_point_triangle(query.position, a, b, c);
                let distance_input = len(sub(query.position, closest.point));
                if !distance_input.is_finite() || !finite(closest.barycentric) {
                    return Err("unstable surface projection".into());
                }
                if distance_input > limit.min(nearest + tolerance_input) {
                    continue;
                }
                // Tolerance is relative to the final minimum, never transitive.
                if best.as_ref().is_none_or(|old| {
                    distance_input < nearest
                        || (distance_input == nearest && face_index < old.face_index)
                }) {
                    best = Some(SearchHit {
                        face_index,
                        closest,
                        distance_input,
                    });
                    nearest = distance_input;
                }
                ties.push((face_index, distance_input));
            }
        }
        ties.retain(|&(_, d)| d <= nearest + tolerance_input);
        ties.sort_unstable_by_key(|&(i, _)| i);
        let Some(hit) = best else {
            return Ok(CorrespondenceResult {
                id: query.id.clone(),
                status: "unmapped",
                object_id: None,
                face_id: None,
                component_id: None,
                material_id: None,
                chart_id: None,
                closest_point: None,
                barycentric: None,
                distance_m: None,
                normal: None,
                interpolated_uv: None,
                tie_face_ids: Vec::new(),
                candidate_faces_evaluated,
                visited_bvh_nodes,
                reason: Some(if query.max_distance_m.is_some() {
                    "no matching face within max_distance_m".into()
                } else {
                    "no matching face".into()
                }),
            });
        };
        let face = &self.faces[hit.face_index];
        let ambiguous = ties.len() > 1;
        let mut result = CorrespondenceResult {
            id: query.id.clone(),
            status: if ambiguous { "ambiguous" } else { "matched" },
            object_id: Some(face.face.object_id.clone()),
            face_id: Some(face.face.face_id.clone()),
            component_id: face.face.component_id.clone(),
            material_id: face.face.material_id.clone(),
            chart_id: face.face.chart_id.clone(),
            closest_point: Some(hit.closest.point),
            barycentric: Some(hit.closest.barycentric),
            distance_m: Some(hit.distance_input * scale),
            normal: Some(face.normal),
            interpolated_uv: None,
            tie_face_ids: ties
                .iter()
                .map(|&(index, _)| self.faces[index].key.clone())
                .collect(),
            candidate_faces_evaluated,
            visited_bvh_nodes,
            reason: ambiguous.then(|| "multiple faces are within tolerance_m".into()),
        };
        if let (false, Some(uvs)) = (ambiguous, face.face.corner_uvs) {
            result.interpolated_uv = Some(interpolate(&result, uvs)?);
        }
        Ok(result)
    }
}

/// Deterministic closest point on a non-degenerate triangle.
pub(crate) fn project_valid_triangle(p: V, [a, b, c]: crate::Tri) -> V {
    closest_point_triangle(p, a, b, c).point
}

fn closest_point_triangle(p: V, a: V, b: V, c: V) -> ClosestPoint {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0. && d2 <= 0. {
        return ClosestPoint {
            point: a,
            barycentric: [1., 0., 0.],
        };
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0. && d4 <= d3 {
        return ClosestPoint {
            point: b,
            barycentric: [0., 1., 0.],
        };
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        let v = d1 / (d1 - d3);
        return ClosestPoint {
            point: [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]],
            barycentric: [1. - v, v, 0.],
        };
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0. && d5 <= d6 {
        return ClosestPoint {
            point: c,
            barycentric: [0., 0., 1.],
        };
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        let w = d2 / (d2 - d6);
        return ClosestPoint {
            point: [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]],
            barycentric: [1. - w, 0., w],
        };
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0. {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub(c, b);
        return ClosestPoint {
            point: [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]],
            barycentric: [0., 1. - w, w],
        };
    }

    let denom = 1. / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    ClosestPoint {
        point: [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ],
        barycentric: [1. - v - w, v, w],
    }
}

/// Immutable acceleration structure. Rebuild if the source revision changes.
#[derive(Debug)]
pub struct CorrespondenceIndex {
    surface: SurfaceIndex,
    unit: Unit,
    revision: String,
    tolerance_m: f64,
    skipped: usize,
}

impl CorrespondenceIndex {
    pub fn new(
        revision: String,
        unit: Unit,
        tolerance_m: f64,
        input: Vec<CorrespondenceFace>,
    ) -> Result<Self, String> {
        valid_id(&revision, "revision")?;
        if !tolerance_m.is_finite()
            || tolerance_m <= 0.
            || !(tolerance_m / unit.scale()).is_finite()
        {
            return Err("invalid tolerance_m".into());
        }
        if input.len() > MAX_FACES {
            return Err("face budget exceeded".into());
        }
        let mut seen = BTreeSet::new();
        let mut faces = Vec::with_capacity(input.len());
        let mut skipped = 0;
        for face in input {
            if !seen.insert(identity(&face)) {
                return Err("duplicate face identity".into());
            }
            if let Some(record) = make_face(face)? {
                faces.push(record)
            } else {
                skipped += 1
            }
        }
        drop(seen);
        Ok(Self {
            surface: SurfaceIndex::build(faces),
            unit,
            revision,
            tolerance_m,
            skipped,
        })
    }

    /// Adapt existing indexed world coordinates without changing vertex numbering.
    pub fn from_snapshot(s: &crate::Snapshot) -> Result<Self, String> {
        if s.schema_version != 1 {
            return Err("unsupported snapshot".into());
        }
        let mut faces = Vec::new();
        let mut ids = BTreeSet::new();
        for o in &s.objects {
            if !ids.insert(&o.id) {
                return Err("duplicate object".into());
            }
            let mut vertices = BTreeSet::new();
            for v in &o.vertices {
                valid_id(&v.id, "vertex.id")?;
                finite_vec(v.position, "vertex.position")?;
                if !vertices.insert(&v.id) {
                    return Err("duplicate vertex identity".into());
                }
            }
            for f in &o.faces {
                if faces.len() >= MAX_FACES || f.vertices.iter().any(|&i| i >= o.vertices.len()) {
                    return Err("face limit or invalid vertex index".into());
                }
                faces.push(CorrespondenceFace {
                    object_id: o.id.clone(),
                    face_id: f.id.clone(),
                    component_id: f.component_id.clone(),
                    material_id: None,
                    chart_id: None,
                    vertices: f.vertices.map(|i| o.vertices[i].position),
                    normal: None,
                    corner_uvs: None,
                });
            }
        }
        Self::new(s.revision.clone(), s.unit, s.tolerance_m, faces)
    }

    pub fn query(&self, queries: &[CorrespondenceQuery]) -> Result<CorrespondenceReport, String> {
        if queries.len() > MAX_QUERIES {
            return Err("query budget exceeded".into());
        }
        let mut ids = BTreeSet::new();
        let scale = self.unit.scale();
        let mut budget = MAX_VISITS;
        let mut remaining = MAX_TIE_IDS;
        let mut results = Vec::with_capacity(queries.len());
        for q in queries {
            valid_id(&q.id, "query.id")?;
            if !ids.insert(&q.id) {
                return Err("duplicate query identity".into());
            }
            finite_vec(q.position, "query.position")?;
            for id in [&q.object_id, &q.component_id, &q.material_id, &q.chart_id] {
                valid_optional_id(id.as_deref(), "query filter")?;
            }
            if q.max_distance_m
                .is_some_and(|m| m < 0. || !(m / scale).is_finite())
            {
                return Err("invalid max_distance_m".into());
            }
            let result = self
                .surface
                .query(q, self.tolerance_m / scale, scale, &mut budget)?;
            remaining = remaining
                .checked_sub(result.tie_face_ids.len())
                .ok_or("tie output budget exceeded")?;
            results.push(result);
        }
        Ok(CorrespondenceReport {
            schema_version: 1,
            revision: self.revision.clone(),
            unit: self.unit,
            tolerance_m: self.tolerance_m,
            face_count: self.surface.faces.len() + self.skipped,
            query_count: queries.len(),
            indexed_face_count: self.surface.faces.len(),
            skipped_degenerate_faces: self.skipped,
            bvh_node_count: self.surface.nodes.len(),
            results,
        })
    }
}

/// Project a linear corner field only when the correspondence is unique.
/// The caller must bind source arrays by revision, object and face identity.
pub fn interpolate<const N: usize>(
    hit: &CorrespondenceResult,
    values: [[f64; N]; 3],
) -> Result<[f64; N], String> {
    if hit.status != "matched" {
        return Err("unique match required".into());
    }
    let weights = hit.barycentric.ok_or("missing barycentric coordinates")?;
    Barycentric::new(weights)?.interpolate(values)
}

pub(crate) struct Barycentric(V);

impl Barycentric {
    pub fn new(weights: V) -> Result<Self, String> {
        if !finite(weights)
            || weights.iter().any(|&x| !(-1e-12..=1. + 1e-12).contains(&x))
            || (weights.iter().sum::<f64>() - 1.).abs() > 1e-12
        {
            return Err("invalid barycentric coordinates".into());
        }

        Ok(Self(weights))
    }
    pub fn interpolate<const N: usize>(&self, values: [[f64; N]; 3]) -> Result<[f64; N], String> {
        let weights = self.0;
        let result = std::array::from_fn(|i| {
            values[0][i] * weights[0] + values[1][i] * weights[1] + values[2][i] * weights[2]
        });
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite corner field".into());
        }
        Ok(result)
    }
}

pub fn correspond(request: CorrespondenceRequest) -> Result<CorrespondenceReport, String> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("unsupported schema_version".into());
    }
    CorrespondenceIndex::new(
        request.revision,
        request.unit,
        request.tolerance_m,
        request.faces,
    )?
    .query(&request.queries)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(object: &str, id: &str, a: V, b: V, c: V) -> CorrespondenceFace {
        CorrespondenceFace {
            object_id: object.into(),
            face_id: id.into(),
            component_id: None,
            material_id: None,
            chart_id: None,
            vertices: [a, b, c],
            normal: None,
            corner_uvs: None,
        }
    }

    fn request(
        faces: Vec<CorrespondenceFace>,
        queries: Vec<CorrespondenceQuery>,
    ) -> CorrespondenceRequest {
        CorrespondenceRequest {
            schema_version: 1,
            revision: "fixture-r1".into(),
            unit: Unit::Meters,
            tolerance_m: 1e-9,
            faces,
            queries,
        }
    }

    fn query(id: &str, position: V) -> CorrespondenceQuery {
        CorrespondenceQuery {
            id: id.into(),
            position,
            object_id: None,
            component_id: None,
            material_id: None,
            chart_id: None,
            max_distance_m: None,
        }
    }

    #[test]
    fn interior_edge_vertex_and_barycentric_oracle() {
        let report = correspond(request(
            vec![face("obj", "tri", [0., 0., 0.], [1., 0., 0.], [0., 1., 0.])],
            vec![
                query("interior", [0.25, 0.25, 0.5]),
                query("edge", [0.5, -0.2, 0.3]),
                query("vertex", [-0.5, -0.5, 0.2]),
            ],
        ))
        .unwrap();
        assert_eq!(report.results[0].status, "matched");
        assert_eq!(report.results[0].barycentric.unwrap(), [0.5, 0.25, 0.25]);
        assert_eq!(report.results[0].closest_point.unwrap(), [0.25, 0.25, 0.]);
        assert_eq!(report.results[1].barycentric.unwrap(), [0.5, 0.5, 0.]);
        assert_eq!(report.results[2].barycentric.unwrap(), [1., 0., 0.]);
        assert_eq!(report.results[0].normal.unwrap(), [0., 0., 1.]);
    }

    #[test]
    fn restrictions_and_ambiguity_are_explicit() {
        let mut restricted = query("restricted", [0.25, 0.25, 0.1]);
        restricted.component_id = Some("keep".into());
        let faces = vec![
            CorrespondenceFace {
                component_id: Some("keep".into()),
                material_id: Some("mat-a".into()),
                chart_id: Some("chart-a".into()),
                ..face("obj", "a", [0., 0., 0.], [1., 0., 0.], [0., 1., 0.])
            },
            CorrespondenceFace {
                component_id: Some("other".into()),
                material_id: Some("mat-b".into()),
                chart_id: Some("chart-b".into()),
                ..face("obj", "b", [0., 0., 0.], [1., 0., 0.], [0., 1., 0.])
            },
        ];
        let report = correspond(request(
            faces,
            vec![restricted, query("all", [0.25, 0.25, 0.1])],
        ))
        .unwrap();
        assert_eq!(report.results[0].status, "matched");
        assert_eq!(report.results[0].face_id.as_deref(), Some("a"));
        assert_eq!(report.results[1].status, "ambiguous");
        assert_eq!(report.results[1].tie_face_ids.len(), 2);
    }

    #[test]
    fn unit_scaling_and_max_distance_are_physical() {
        let mut q = query("q", [0., 0., 1.]);
        q.max_distance_m = Some(0.02);
        let mut req = request(
            vec![face(
                "obj",
                "tri",
                [0., 0., 0.],
                [100., 0., 0.],
                [0., 100., 0.],
            )],
            vec![q],
        );
        req.unit = Unit::Centimeters;
        let report = correspond(req).unwrap();
        assert_eq!(report.results[0].status, "matched");
        assert_eq!(report.results[0].distance_m, Some(0.01));

        let mut q = query("q", [0., 0., 1.]);
        q.max_distance_m = Some(0.009);
        let mut req = request(
            vec![face(
                "obj",
                "tri",
                [0., 0., 0.],
                [100., 0., 0.],
                [0., 100., 0.],
            )],
            vec![q],
        );
        req.unit = Unit::Centimeters;
        assert_eq!(correspond(req).unwrap().results[0].status, "unmapped");
    }

    #[test]
    fn bvh_matches_brute_force_on_deterministic_grid() {
        let mut faces = Vec::new();
        for x in 0..12 {
            for y in 0..9 {
                let x = x as f64;
                let y = y as f64;
                faces.push(face(
                    "grid",
                    &format!("f-{x}-{y}"),
                    [x, y, 0.],
                    [x + 0.9, y, 0.],
                    [x, y + 0.9, 0.],
                ));
            }
        }
        let index_faces: Vec<_> = faces
            .clone()
            .into_iter()
            .map(|face| make_face(face).unwrap().unwrap())
            .collect();
        let index = SurfaceIndex::build(index_faces);
        for i in 0..40 {
            let q = query(
                "q",
                [(i * 17 % 11) as f64 / 3., (i * 13 % 8) as f64 / 2., 0.2],
            );
            let indexed = index.query(&q, 1e-9, 1., &mut 10000).unwrap();
            let mut brute: Option<(String, f64)> = None;
            for face in &index.faces {
                let distance = crate::point_tri(q.position, face.face.vertices);
                let key = face.key.clone();
                if brute.as_ref().is_none_or(|current| distance < current.1) {
                    brute = Some((key, distance));
                }
            }
            assert_eq!(indexed.status, "matched");
            assert!((indexed.distance_m.unwrap() - brute.as_ref().unwrap().1).abs() < 1e-12);
            assert_eq!(indexed.tie_face_ids[0], brute.unwrap().0);
            assert!(indexed.candidate_faces_evaluated <= index.faces.len());
        }
    }

    #[test]
    fn invalid_and_empty_inputs_refuse_explicitly() {
        let mut invalid = request(Vec::new(), vec![]);
        invalid.tolerance_m = 0.;
        assert!(correspond(invalid).is_err());
        let mut degenerate = face(
            "obj",
            "degenerate",
            [0., 0., 0.],
            [0., 0., 0.],
            [1., 0., 0.],
        );
        degenerate.normal = Some([0., 0., 1.]);
        let report = correspond(request(vec![degenerate], vec![query("q", [0., 0., 0.])])).unwrap();
        assert_eq!(report.skipped_degenerate_faces, 1);
        assert_eq!(report.results[0].status, "unmapped");
    }

    #[test]
    fn ties_are_relative_to_final_minimum_and_attributes_need_unique_support() {
        let sheet = |id: &str, z: f64| face("fold", id, [0., 0., z], [1., 0., z], [0., 1., z]);
        let mut req = request(
            vec![sheet("a", 0.018), sheet("b", 0.009), sheet("c", 0.)],
            vec![query("tip", [0.25, 0.25, 0.])],
        );
        req.tolerance_m = 0.01;
        let index =
            CorrespondenceIndex::new(req.revision, req.unit, req.tolerance_m, req.faces).unwrap();
        let r = index.query(&req.queries).unwrap();
        assert_eq!(r.results[0].tie_face_ids, ["fold::b", "fold::c"]);
        assert_eq!(r.results[0].face_id.as_deref(), Some("c"));
        let uv = [[0., 0.], [1., 0.], [0., 1.]];
        assert!(interpolate(&r.results[0], uv).is_err());
        req.queries[0].max_distance_m = Some(0.);
        let r = index.query(&req.queries).unwrap();
        assert_eq!(interpolate(&r.results[0], uv).unwrap(), [0.25, 0.25]);
        assert_eq!(
            interpolate(&r.results[0], [[0.], [1.], [1.]]).unwrap(),
            [0.5]
        );
    }

    #[test]
    fn tiny_geometry_and_structured_identity() {
        let a = face("one::two", "three", [0.; 3], [1e-9, 0., 0.], [0., 1e-9, 0.]);
        let b = face("one", "two::three", [0.; 3], [0., 1e-9, 0.], [1e-9, 0., 0.]);
        let q = query("probe", [0.; 3]);
        let r = correspond(request(vec![a.clone(), b], vec![q.clone()])).unwrap();
        assert_eq!(r.results[0].tie_face_ids.len(), 2);
        assert!(correspond(request(vec![a], vec![q.clone(), q])).is_err());
    }

    #[test]
    fn uv_transfer_respects_islands_and_refuses_ambiguous_support() {
        let req: CorrespondenceRequest =
            serde_json::from_str(include_str!("../../../examples/mesh/correspondence.json"))
                .unwrap();
        let report = correspond(req).unwrap();
        assert_eq!(report.results[0].interpolated_uv, Some([0.125, 0.25]));
        assert_eq!(report.results[1].interpolated_uv, None);
        assert_eq!(report.results[2].interpolated_uv, None);
    }
}
