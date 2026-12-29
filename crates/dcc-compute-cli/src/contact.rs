//! Typed CLI/MCP wrapper for read-only static and swept VF/EE contact queries.
use dcc_compute_mesh::contact::{
    query_static_ee, query_static_vf, query_swept_ee, query_swept_vf, ContactResult, SweptConfig,
};
use dcc_compute_mesh::{Tri, V};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContactRequest {
    pub schema_version: u32,
    pub query: ContactQuery,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContactQuery {
    StaticVf {
        vertex: V,
        face: Tri,
        tolerance_m: f64,
    },
    StaticEe {
        edge_a: [V; 2],
        edge_b: [V; 2],
        tolerance_m: f64,
    },
    SweptVf {
        vertex_start: V,
        vertex_end: V,
        face_start: Tri,
        face_end: Tri,
        config: SweptConfig,
    },
    SweptEe {
        edge_a_start: [V; 2],
        edge_a_end: [V; 2],
        edge_b_start: [V; 2],
        edge_b_end: [V; 2],
        config: SweptConfig,
    },
}

pub fn run(req: ContactRequest) -> Result<ContactResult, String> {
    if req.schema_version != 1 {
        return Err("unsupported contact schema_version (expected 1)".into());
    }
    match req.query {
        ContactQuery::StaticVf {
            vertex,
            face,
            tolerance_m,
        } => query_static_vf(vertex, face, tolerance_m),
        ContactQuery::StaticEe {
            edge_a,
            edge_b,
            tolerance_m,
        } => query_static_ee(edge_a, edge_b, tolerance_m),
        ContactQuery::SweptVf {
            vertex_start,
            vertex_end,
            face_start,
            face_end,
            config,
        } => query_swept_vf(vertex_start, vertex_end, face_start, face_end, &config),
        ContactQuery::SweptEe {
            edge_a_start,
            edge_a_end,
            edge_b_start,
            edge_b_end,
            config,
        } => query_swept_ee(edge_a_start, edge_a_end, edge_b_start, edge_b_end, &config),
    }
}
