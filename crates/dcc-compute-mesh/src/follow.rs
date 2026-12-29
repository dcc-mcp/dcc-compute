//! Evaluate saved triangle anchors after a deformation without another search.
use crate::{
    add,
    correspondence::Barycentric,
    cross, len, mul, sub,
    topology::{id, Topology},
    Object, Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Anchor {
    pub id: String,
    pub face_id: String,
    pub vertex_ids: [String; 3],
    pub barycentric: V,
    /// Signed distance along the oriented world normal of the deformed face.
    pub normal_offset_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub object_id: String,
    pub bind_revision: String,
    pub topology_revision: String,
    pub anchors: Vec<Anchor>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub topology_revision: String,
    pub unit: Unit,
    pub time_s: f64,
    pub object: Object,
    pub binding: Binding,
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub id: String,
    pub face_id: String,
    pub status: &'static str,
    pub position_m: Option<V>,
    pub normal: Option<V>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub bind_revision: String,
    pub topology_revision: String,
    pub unit: Unit,
    pub time_s: f64,
    pub object_id: String,
    pub attached: usize,
    pub complete: bool,
    pub rows: Vec<Row>,
}

fn place(
    anchor: Anchor,
    object: &Object,
    topology: &Topology,
    faces: &BTreeMap<&str, [usize; 3]>,
) -> Result<Row, String> {
    let coordinates = Barycentric::new(anchor.barycentric)?;
    let mut row = Row {
        id: anchor.id,
        face_id: anchor.face_id,
        status: "missing_face",
        position_m: None,
        normal: None,
    };
    let Some(indices) = faces.get(row.face_id.as_str()) else {
        return Ok(row);
    };
    let Some(start) = indices
        .iter()
        .position(|&i| object.vertices[i].id == anchor.vertex_ids[0])
    else {
        row.status = "changed_corners";
        return Ok(row);
    };
    let [a, b, c] = std::array::from_fn(|j| indices[(start + j) % 3]);
    let same = |i: usize, j: usize| object.vertices[i].id == anchor.vertex_ids[j];
    if !same(b, 1) || !same(c, 2) {
        row.status = if same(b, 2) && same(c, 1) {
            "reversed_winding"
        } else {
            "changed_corners"
        };
        return Ok(row);
    }
    let corners = [a, b, c].map(|i| topology.points[i]);
    let n = cross(sub(corners[1], corners[0]), sub(corners[2], corners[0]));
    let normal = mul(n, 1. / len(n));
    let p = coordinates.interpolate(corners)?;
    row.position_m = Some(add(p, mul(normal, anchor.normal_offset_m)));
    row.normal = Some(normal);
    row.status = "attached";
    Ok(row)
}

/// Stable face and corner identity is part of the binding. No fallback to a
/// nearby face is allowed, even when the current input has coincident layers.
pub fn follow(r: Request) -> Result<Report, String> {
    if r.schema_version != 1
        || !id(&r.revision)
        || !id(&r.binding.bind_revision)
        || !id(&r.topology_revision)
        || r.binding.topology_revision != r.topology_revision
        || r.binding.object_id != r.object.id
        || !r.time_s.is_finite()
        || r.time_s < 0.
        || !(1..=65536).contains(&r.binding.anchors.len())
    {
        return Err("invalid or stale surface binding, metadata or anchor budget".into());
    }
    let topology = Topology::new(&r.object, r.unit)?;
    let faces = r
        .object
        .faces
        .iter()
        .map(|f| (f.id.as_str(), f.vertices))
        .collect();
    let mut seen = BTreeSet::new();
    for a in &r.binding.anchors {
        if !id(&a.id)
            || !seen.insert(&a.id)
            || !id(&a.face_id)
            || a.vertex_ids.iter().any(|s| !id(s))
            || a.vertex_ids[0] == a.vertex_ids[1]
            || a.vertex_ids[1] == a.vertex_ids[2]
            || a.vertex_ids[0] == a.vertex_ids[2]
            || !(-1e6..=1e6).contains(&a.normal_offset_m)
        {
            return Err("invalid anchor, repeated corner or duplicate attachment ID".into());
        };
    }
    let rows: Vec<_> = r
        .binding
        .anchors
        .into_iter()
        .map(|a| place(a, &r.object, &topology, &faces))
        .collect::<Result<_, _>>()?;
    let attached = rows.iter().filter(|r| r.position_m.is_some()).count();
    Ok(Report {
        schema_version: r.schema_version,
        revision: r.revision,
        bind_revision: r.binding.bind_revision,
        topology_revision: r.topology_revision,
        unit: r.unit,
        time_s: r.time_s,
        object_id: r.object.id,
        attached,
        complete: attached == rows.len(),
        rows,
    })
}
