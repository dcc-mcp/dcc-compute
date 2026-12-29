//! Thin MCP stdio transport for the read-only mesh and particle SDKs. No host registry,
//! filesystem reads from tool arguments, persistent sessions or network listener.
use serde_json::{json, Value};
use std::io::{self, BufRead, Read, Write};

const PROTOCOLS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const MAX_FRAME: usize = 4 * 1024 * 1024;
const INSPECT: &str = "compute_mesh_ops__inspect_quality";
const SWEPT: &str = "compute_mesh_ops__inspect_swept_primitives";
const CONTACTS: &str = "compute_mesh_ops__query_contacts";
const REF_PROJ: &str = "compute_mesh_ops__project_reference";
const SCENE_BOUNDS: &str = "compute_mesh_ops__query_scene_bounds";
const CORRESPONDENCE: &str = "compute_mesh_ops__query_surface_correspondence";
const NEIGHBORS: &str = "compute_particle_ops__inspect_neighbors";
const TEX_EVAL: &str = "compute_texture_ops__evaluate_field";
const TEX_BAKE: &str = "compute_texture_ops__bake_material_report";

fn tools() -> Value {
    #[cfg(any(feature = "mesh", feature = "particles", feature = "texture"))]
    let annotations = json!({"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false});
    #[allow(unused_mut)]
    let mut list: Vec<Value> = Vec::new();
    #[cfg(feature = "mesh")]
    {
        let inspect: Value = serde_json::from_str(include_str!("../schemas/mesh-inspect.json"))
            .expect("checked schema");
        let swept: Value = serde_json::from_str(include_str!("../schemas/mesh-swept.json"))
            .expect("checked schema");
        let contact: Value = serde_json::from_str(include_str!("../schemas/mesh-contact.json"))
            .expect("checked schema");
        let ref_proj: Value =
            serde_json::from_str(include_str!("../schemas/mesh-reference-projection.json"))
                .expect("checked schema");
        let scene_bounds: Value =
            serde_json::from_str(include_str!("../schemas/mesh-scene-bounds.json"))
                .expect("checked schema");
        let correspondence: Value =
            serde_json::from_str(include_str!("../schemas/mesh-correspondence.json"))
                .expect("checked schema");
        list.push(json!({"name":INSPECT,"description":"Read-only host-neutral triangle surface quality reference. Inline schema-1 world snapshot; reports topology, normals, static surface contact, partial/uncertain results. No repair or solid penetration depth.","inputSchema":inspect,"annotations":annotations}));
        list.push(json!({"name":SWEPT,"description":"Read-only reference for explicitly supplied linear vertex-face and edge-edge intervals, thickness and revision IDs. Not full mesh CCD, certified exact predicates or physics.","inputSchema":swept,"annotations":annotations}));
        list.push(json!({"name":CONTACTS,"description":"Read-only conservative static and swept vertex-face (VF) and edge-edge (EE) contact queries. Explicitly rejects degenerate primitives and invalid tolerances. No solver step or repair.","inputSchema":contact,"annotations":annotations}));
        list.push(json!({"name":REF_PROJ,"description":"Read-only calibrated reference projection and geometry discrepancy assessment. Reports silhouette IoU, extra/missing discrepancy bboxes with stable face attribution, landmark reprojection errors, and explicit uncertainty/calibration status. No mesh mutation or inferred pose/scale.","inputSchema":ref_proj,"annotations":annotations}));
        list.push(json!({"name":SCENE_BOUNDS,"description":"Read-only instance-aware conservative f64 world bounds, batch region/frustum candidate queries, and incremental changed-ID BVH refit. No occlusion, pixel visibility, FPS claim, or scene mutation.","inputSchema":scene_bounds,"annotations":annotations}));
        list.push(json!({"name":CORRESPONDENCE,"description":"Read-only deterministic point-to-triangle closest-point correspondence with exact barycentric coordinates, stable face identity, physical distance, normal, component/material/chart restrictions, and explicit ambiguity. No attribute mutation or guessed transfer.","inputSchema":correspondence,"annotations":annotations}));
    }
    #[cfg(feature = "particles")]
    {
        let neighbors: Value =
            serde_json::from_str(include_str!("../schemas/particle-neighbors.json"))
                .expect("checked schema");
        list.push(json!({"name":NEIGHBORS,"description":"Read-only exact-radius particle neighbors in world metres for explicit original IDs, bounded output. Fixed positions; not a fluid solver.","inputSchema":neighbors,"annotations":annotations}));
    }
    #[cfg(feature = "texture")]
    {
        let eval_schema: Value =
            serde_json::from_str(include_str!("../schemas/texture-evaluate-field.json"))
                .expect("checked schema");
        let bake_schema: Value = serde_json::from_str(include_str!("../schemas/texture-bake.json"))
            .expect("checked schema");
        list.push(json!({"name":TEX_EVAL,"description":"Read-only deterministic evaluation of a 2D periodic scalar field (sine, multi-octave fBM, or cellular distance/edge) in world meters with explicit footprint filtering.","inputSchema":eval_schema,"annotations":annotations}));
        list.push(json!({"name":TEX_BAKE,"description":"Read-only CPU bake report for an editable procedural PBR material recipe: returns semantic channel metadata, separate recipe/payload digests, size comparison, normal convention diagnostics, and glTF 2.0 core compatibility notes.","inputSchema":bake_schema,"annotations":annotations}));
    }
    json!({"tools": list})
}

fn result(id: Value, body: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":body})
}
fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

#[cfg(any(feature = "mesh", feature = "particles", feature = "texture"))]
fn call(name: &str, args: Value, structured: bool) -> Value {
    // Deserialization is the typed snapshot boundary, the same library as local CLI.
    let report: Result<Value, String> = match name {
        #[cfg(feature = "mesh")]
        INSPECT => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_mesh::inspect)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "mesh")]
        SWEPT => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_mesh::sweep)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "mesh")]
        CONTACTS => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(crate::contact::run)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "mesh")]
        REF_PROJ => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_mesh::reference_projection::project_reference)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "mesh")]
        SCENE_BOUNDS => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_mesh::scene::evaluate_scene_bounds)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "mesh")]
        CORRESPONDENCE => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_mesh::correspondence::correspond)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "particles")]
        NEIGHBORS => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_particles::inspect_neighbors)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "texture")]
        TEX_EVAL => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_texture::evaluate_field)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        #[cfg(feature = "texture")]
        TEX_BAKE => serde_json::from_value(args)
            .map_err(|e| e.to_string())
            .and_then(dcc_compute_texture::bake_material_report)
            .and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string())),
        _ => unreachable!("only advertised tools dispatched"),
    };
    let (body, failed) = match report {
        Ok(r) => (json!({"ok":true,"report":r}), false),
        Err(e) => (
            json!({"ok":false,"error_code":"invalid_or_unsupported_input","message":e}),
            true,
        ),
    };
    let mut response =
        json!({"content":[{"type":"text","text":body.to_string()}],"isError":failed});
    if structured {
        response["structuredContent"] = body;
    }
    response
}

fn is_enabled_tool(name: &str) -> bool {
    matches!(
        name,
        n if (cfg!(feature = "mesh")
            && (n == INSPECT || n == SWEPT || n == CONTACTS || n == REF_PROJ || n == SCENE_BOUNDS || n == CORRESPONDENCE))
            || (cfg!(feature = "particles") && n == NEIGHBORS)
            || (cfg!(feature = "texture") && (n == TEX_EVAL || n == TEX_BAKE))
    )
}

fn disabled_domain_message(name: &str) -> Option<&'static str> {
    if !cfg!(feature = "mesh")
        && (name == INSPECT
            || name == SWEPT
            || name == CONTACTS
            || name == REF_PROJ
            || name == SCENE_BOUNDS
            || name == CORRESPONDENCE)
    {
        Some("Tool domain 'mesh' is not enabled in this build")
    } else if !cfg!(feature = "particles") && name == NEIGHBORS {
        Some("Tool domain 'particles' is not enabled in this build")
    } else if !cfg!(feature = "texture") && (name == TEX_EVAL || name == TEX_BAKE) {
        Some("Tool domain 'texture' is not enabled in this build")
    } else {
        None
    }
}

#[derive(Default)]
struct Connection {
    protocol: Option<&'static str>,
    initialized: bool,
}

impl Connection {
    fn request(&mut self, m: Value) -> Option<Value> {
        let id = m.get("id").cloned();
        let invalid = || error(json!(null), -32600, "Invalid Request");
        if m["jsonrpc"] != "2.0"
            || !m["method"].is_string()
            || id
                .as_ref()
                .is_some_and(|v| !v.is_string() && !v.is_i64() && !v.is_u64())
        {
            return Some(invalid());
        }
        let method = m["method"].as_str().unwrap();
        // Notifications never receive responses. No async task capability is advertised.
        if id.is_none() {
            if method == "notifications/initialized"
                && self.protocol.is_some()
                && m.get("params").is_none_or(|p| {
                    p.as_object().is_some_and(|p| {
                        p.keys().all(|k| k == "_meta")
                            && p.get("_meta").is_none_or(Value::is_object)
                    })
                })
            {
                self.initialized = true;
            }
            return None;
        }
        let id = id.unwrap();
        let p = m.get("params").cloned().unwrap_or_else(|| json!({}));
        let Some(params) = p.as_object() else {
            return Some(error(id, -32602, "Invalid params: object required"));
        };
        if params.get("_meta").is_some_and(|v| !v.is_object()) {
            return Some(error(id, -32602, "Invalid params: _meta must be an object"));
        }
        let r = match method {
            "ping" => result(id, json!({})),
            "initialize" => {
                if self.protocol.is_some() {
                    return Some(error(id, -32600, "Already initialized"));
                }
                let Some(wanted) = params.get("protocolVersion").and_then(Value::as_str) else {
                    return Some(error(id, -32602, "protocolVersion required"));
                };
                if wanted.is_empty()
                    || !p["capabilities"].is_object()
                    || !p["clientInfo"]["name"].is_string()
                    || !p["clientInfo"]["version"].is_string()
                {
                    return Some(error(id,-32602,"initialize requires protocolVersion, capabilities, clientInfo.name and clientInfo.version"));
                }
                let chosen = PROTOCOLS
                    .iter()
                    .copied()
                    .find(|&x| x == wanted)
                    .unwrap_or(PROTOCOLS[0]);
                self.protocol = Some(chosen);
                result(
                    id,
                    json!({"protocolVersion":chosen,"capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"dcc-compute","version":env!("CARGO_PKG_VERSION")},"instructions":"Only inline schema-1 mesh and particle inspection inputs. No host access, repair, certified CCD or physics solve."}),
                )
            }
            _ if !self.initialized => error(
                id,
                -32002,
                "Initialize and send notifications/initialized first",
            ),
            "tools/list" => {
                if params.keys().any(|k| k != "_meta") {
                    error(id, -32602, "One-page tools list; no cursor")
                } else {
                    result(id, tools())
                }
            }
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(error(id, -32602, "Tool name required"));
                };
                if !is_enabled_tool(name) {
                    let message = disabled_domain_message(name).unwrap_or("Unknown tool");
                    return Some(error(id, -32602, message));
                }
                if params
                    .keys()
                    .any(|k| k != "name" && k != "arguments" && k != "_meta")
                {
                    return Some(error(id, -32602, "Unsupported tool-call parameters"));
                }
                #[cfg(any(feature = "mesh", feature = "particles", feature = "texture"))]
                {
                    let Some(args) = params.get("arguments").filter(|x| x.is_object()) else {
                        return Some(error(id, -32602, "Tool arguments object required"));
                    };
                    let structured = matches!(self.protocol, Some("2025-11-25" | "2025-06-18"));
                    result(id, call(name, args.clone(), structured))
                }
                #[cfg(not(any(feature = "mesh", feature = "particles", feature = "texture")))]
                unreachable!("no tools enabled")
            }
            _ => error(id, -32601, "Method not found"),
        };
        Some(r)
    }
}

pub fn serve(mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let mut state = Connection::default();
    loop {
        let mut line = Vec::new();
        let n = input
            .by_ref()
            .take((MAX_FRAME + 1) as u64)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(());
        }
        if n > MAX_FRAME {
            writeln!(
                output,
                "{}",
                error(json!(null), -32600, "Input frame exceeds 4 MiB")
            )?;
            output.flush()?;
            return Ok(()); // Cannot safely resynchronize an oversized partial frame.
        }
        let response = match serde_json::from_slice::<Value>(&line) {
            Ok(msg) => state.request(msg),
            Err(_) => Some(error(json!(null), -32700, "Parse error")),
        };
        if let Some(r) = response {
            // stdout is protocol-only, one compact JSON message per line.
            writeln!(output, "{r}")?;
            output.flush()?;
        }
    }
}
