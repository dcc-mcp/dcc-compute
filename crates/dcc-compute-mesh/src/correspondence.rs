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
use std::cmp::Ordering;

pub const SCHEMA_VERSION: u32 = 1;
const MAX_FACES: usize = 200_000;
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
    #[serde(default)]
    pub normal: Option<V>,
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
    #[serde(default)]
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
    min: V,
    max: V,
    centroid: V,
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
    if !finite(value) {
        return Err(format!("{label} must contain only finite numbers"));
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

fn compare_key(a: &FaceRecord, b: &FaceRecord) -> Ordering {
    a.key.cmp(&b.key)
}

fn build_node(indices: &mut [usize], faces: &[FaceRecord], nodes: &mut Vec<BvhNode>) -> usize {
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
        leaf_faces.sort_unstable_by(|&a, &b| compare_key(&faces[a], &faces[b]));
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
            .then_with(|| faces[a].key.cmp(&faces[b].key))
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
    if length.is_finite() && length > f64::EPSILON {
        Some(value.map(|component| component / length))
    } else {
        None
    }
}

fn make_face(face: CorrespondenceFace) -> Result<FaceRecord, String> {
    valid_id(&face.object_id, "face.object_id")?;
    valid_id(&face.face_id, "face.face_id")?;
    valid_optional_id(face.component_id.as_deref(), "face.component_id")?;
    valid_optional_id(face.material_id.as_deref(), "face.material_id")?;
    valid_optional_id(face.chart_id.as_deref(), "face.chart_id")?;
    for (index, vertex) in face.vertices.iter().enumerate() {
        finite_vec(*vertex, &format!("face.vertices[{index}]"))?;
    }
    if let Some(normal) = face.normal {
        finite_vec(normal, "face.normal")?;
    }
    let [a, b, c] = face.vertices;
    let ab = sub(b, a);
    let ac = sub(c, a);
    let geometric_normal = normalize(cross(ab, ac))
        .ok_or_else(|| "degenerate triangle has no finite normal".to_string())?;
    let normal = face.normal.and_then(normalize).unwrap_or(geometric_normal);
    let min = min3(a, b, c);
    let max = max3(a, b, c);
    let centroid = [
        (a[0] + b[0] + c[0]) / 3.,
        (a[1] + b[1] + c[1]) / 3.,
        (a[2] + b[2] + c[2]) / 3.,
    ];
    let key = format!("{}::{}", face.object_id, face.face_id);
    Ok(FaceRecord {
        face,
        min,
        max,
        centroid,
        normal,
        key,
    })
}

impl SurfaceIndex {
    fn build(mut faces: Vec<FaceRecord>) -> Self {
        faces.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        let mut nodes = Vec::new();
        let mut indices: Vec<_> = (0..faces.len()).collect();
        let root = if indices.is_empty() {
            None
        } else {
            Some(build_node(&mut indices, &faces, &mut nodes))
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
    ) -> CorrespondenceResult {
        let max_distance_input = query
            .max_distance_m
            .map(|distance| distance / scale)
            .unwrap_or(f64::INFINITY);
        let mut pending = self
            .root
            .map(|root| {
                vec![(
                    point_aabb_distance(query.position, self.nodes[root].min, self.nodes[root].max),
                    root,
                )]
            })
            .unwrap_or_default();
        let mut best: Option<SearchHit> = None;
        let mut ties: Vec<usize> = Vec::new();
        let mut candidate_faces_evaluated = 0;
        let mut visited_bvh_nodes = 0;

        while !pending.is_empty() {
            let mut next = 0;
            for index in 1..pending.len() {
                if pending[index]
                    .0
                    .total_cmp(&pending[next].0)
                    .then(pending[index].1.cmp(&pending[next].1))
                    == Ordering::Less
                {
                    next = index;
                }
            }
            let (lower_bound, node_index) = pending.swap_remove(next);
            if lower_bound > max_distance_input {
                continue;
            }
            if best
                .as_ref()
                .is_some_and(|hit| lower_bound > hit.distance_input + tolerance_input)
            {
                break;
            }
            visited_bvh_nodes += 1;
            let node = &self.nodes[node_index];
            if node.left.is_none() && node.right.is_none() {
                for &face_index in &node.faces {
                    let face = &self.faces[face_index];
                    if !Self::matches(&face.face, query) {
                        continue;
                    }
                    candidate_faces_evaluated += 1;
                    let [a, b, c] = face.face.vertices;
                    let closest = closest_point_triangle(query.position, a, b, c);
                    let distance_input = len(sub(query.position, closest.point));
                    if !distance_input.is_finite() || distance_input > max_distance_input {
                        continue;
                    }
                    match &mut best {
                        None => {
                            best = Some(SearchHit {
                                face_index,
                                closest,
                                distance_input,
                            });
                            ties.clear();
                            ties.push(face_index);
                        }
                        Some(current) => {
                            let difference = distance_input - current.distance_input;
                            if difference < -tolerance_input {
                                *current = SearchHit {
                                    face_index,
                                    closest,
                                    distance_input,
                                };
                                ties.clear();
                                ties.push(face_index);
                            } else if difference.abs() <= tolerance_input {
                                if distance_input < current.distance_input {
                                    current.distance_input = distance_input;
                                    current.face_index = face_index;
                                    current.closest = closest;
                                }
                                ties.push(face_index);
                                if (distance_input - current.distance_input).abs() <= f64::EPSILON
                                    && self.faces[face_index].key
                                        < self.faces[current.face_index].key
                                {
                                    current.face_index = face_index;
                                    current.closest = closest;
                                }
                            }
                        }
                    }
                }
            } else {
                for child in [node.left, node.right].into_iter().flatten() {
                    let child_node = &self.nodes[child];
                    let child_bound =
                        point_aabb_distance(query.position, child_node.min, child_node.max);
                    if child_bound <= max_distance_input
                        && best
                            .as_ref()
                            .is_none_or(|hit| child_bound <= hit.distance_input + tolerance_input)
                    {
                        pending.push((child_bound, child));
                    }
                }
            }
        }

        ties.sort_unstable_by(|&a, &b| self.faces[a].key.cmp(&self.faces[b].key));
        ties.dedup();
        let Some(hit) = best else {
            return CorrespondenceResult {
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
                tie_face_ids: Vec::new(),
                candidate_faces_evaluated,
                visited_bvh_nodes,
                reason: Some(if query.max_distance_m.is_some() {
                    "no matching face within max_distance_m".into()
                } else {
                    "no matching face".into()
                }),
            };
        };
        let face = &self.faces[hit.face_index];
        let ambiguous = ties.len() > 1;
        CorrespondenceResult {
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
            tie_face_ids: ties
                .iter()
                .map(|&index| self.faces[index].key.clone())
                .collect(),
            candidate_faces_evaluated,
            visited_bvh_nodes,
            reason: ambiguous.then(|| "multiple faces are within tolerance_m".into()),
        }
    }
}

/// Deterministic closest point on a non-degenerate triangle.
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

/// Run a bounded indexed point-to-triangle correspondence query.
pub fn correspond(request: CorrespondenceRequest) -> Result<CorrespondenceReport, String> {
    if request.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported schema_version {} (expected {SCHEMA_VERSION})",
            request.schema_version
        ));
    }
    valid_id(&request.revision, "revision")?;
    if !request.tolerance_m.is_finite() || request.tolerance_m <= 0. {
        return Err("tolerance_m must be finite and greater than zero".into());
    }
    if request.faces.len() > MAX_FACES {
        return Err(format!("faces exceed bounded limit {MAX_FACES}"));
    }
    if request.queries.len() > MAX_QUERIES {
        return Err(format!("queries exceed bounded limit {MAX_QUERIES}"));
    }
    let scale = request.unit.scale();
    let tolerance_input = request.tolerance_m / scale;
    let mut faces = Vec::with_capacity(request.faces.len());
    let mut skipped_degenerate_faces = 0;
    for face in request.faces {
        match make_face(face) {
            Ok(face) => faces.push(face),
            Err(error) if error.contains("degenerate triangle") => skipped_degenerate_faces += 1,
            Err(error) => return Err(error),
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for face in &faces {
        if !seen.insert(face.key.clone()) {
            return Err(format!("duplicate face identity '{}'", face.key));
        }
    }
    let index = SurfaceIndex::build(faces);
    let mut results = Vec::with_capacity(request.queries.len());
    for query in request.queries {
        valid_id(&query.id, "query.id")?;
        finite_vec(query.position, "query.position")?;
        valid_optional_id(query.object_id.as_deref(), "query.object_id")?;
        valid_optional_id(query.component_id.as_deref(), "query.component_id")?;
        valid_optional_id(query.material_id.as_deref(), "query.material_id")?;
        valid_optional_id(query.chart_id.as_deref(), "query.chart_id")?;
        if query
            .max_distance_m
            .is_some_and(|distance| !distance.is_finite() || distance < 0.)
        {
            return Err(format!(
                "query '{}' max_distance_m must be finite and non-negative",
                query.id
            ));
        }
        results.push(index.query(&query, tolerance_input, scale));
    }
    Ok(CorrespondenceReport {
        schema_version: SCHEMA_VERSION,
        revision: request.revision,
        unit: request.unit,
        tolerance_m: request.tolerance_m,
        face_count: index.faces.len() + skipped_degenerate_faces,
        query_count: results.len(),
        indexed_face_count: index.faces.len(),
        skipped_degenerate_faces,
        bvh_node_count: index.nodes.len(),
        results,
    })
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
            .map(|face| make_face(face).unwrap())
            .collect();
        let index = SurfaceIndex::build(index_faces);
        for i in 0..40 {
            let q = query(
                "q",
                [(i * 17 % 11) as f64 / 3., (i * 13 % 8) as f64 / 2., 0.2],
            );
            let indexed = index.query(&q, 1e-9, 1.);
            let mut brute: Option<(String, f64)> = None;
            for face in &index.faces {
                let [a, b, c] = face.face.vertices;
                let closest = closest_point_triangle(q.position, a, b, c);
                let distance = len(sub(q.position, closest.point));
                let key = face.key.clone();
                if brute.as_ref().is_none_or(|current| distance < current.1) {
                    brute = Some((key, distance));
                }
            }
            assert_eq!(indexed.status, "matched");
            assert_eq!(indexed.distance_m.unwrap(), brute.as_ref().unwrap().1);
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
}
