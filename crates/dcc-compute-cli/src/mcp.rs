//! Read-only stdio transport. Dispatch and feature discovery live in the SDK.
use dcc_compute_cli::{Operation, OPERATIONS};
use serde_json::{json, Value};
use std::io::{self, BufRead, Read, Write};

const PROTOCOLS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const MAX_FRAME: usize = dcc_compute_cli::MAX_MCP_FRAME_BYTES;

fn tools() -> Value {
    let tools:Vec<_>=OPERATIONS.iter().filter(|op| op.enabled() && !op.tool.is_empty()).map(|op|json!({
        "name":op.tool, "description":op.description, "inputSchema":op.schema(),
        "_meta":{"dcc-compute/node":op.node_descriptor()},
        "annotations":{"readOnlyHint":true,"destructiveHint":false,"idempotentHint":true,"openWorldHint":false}
    })).collect();
    json!({"tools":tools})
}

fn result(id: Value, body: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":body})
}
fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

fn call(op: &Operation, args: Value, structured: bool) -> Value {
    let body = op.invoke(args);
    let failed = body["ok"] != true;
    let mut response =
        json!({"content":[{"type":"text","text":body.to_string()}],"isError":failed});
    if structured {
        response["structuredContent"] = body;
    }
    response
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
                let version =
                    option_env!("DCC_COMPUTE_SDK_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"));
                result(
                    id,
                    json!({"protocolVersion":chosen,"capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"dcc-compute","version":version},"instructions":"Use tools/list for compiled operations. Inline requests only. No host access or scene mutation."}),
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
                let Some(op) = OPERATIONS
                    .iter()
                    .find(|op| !op.tool.is_empty() && op.tool == name)
                else {
                    return Some(error(id, -32602, "Unknown tool"));
                };
                if !op.enabled() {
                    return Some(error(id, -32602, &op.disabled_message()));
                }
                if params
                    .keys()
                    .any(|k| k != "name" && k != "arguments" && k != "_meta")
                {
                    return Some(error(id, -32602, "Unsupported tool-call parameters"));
                }
                let Some(args) = params.get("arguments").filter(|x| x.is_object()) else {
                    return Some(error(id, -32602, "Tool arguments object required"));
                };
                let structured = matches!(self.protocol, Some("2025-11-25" | "2025-06-18"));
                result(id, call(op, args.clone(), structured))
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
