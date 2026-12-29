//! A portable description of a read-only call. Hosts own evaluation and writes.
use crate::{Operation, MAX_ABI_OUTPUT_BYTES, MAX_INPUT_BYTES, MAX_MCP_FRAME_BYTES};
use serde_json::{json, Value};

type Name = &'static str;

pub(super) enum Shape {
    Array,
    Object,
}
pub(super) use Shape::{Array, Object};

pub(super) struct Spec {
    source: Name,
    result: Name,
    shape: Shape,
    units: Name,
    space: Name,
    time: Option<Name>,
}

impl Spec {
    pub(super) const fn new(
        source: Name,
        result: Name,
        shape: Shape,
        units: Name,
        space: Name,
        time: Option<Name>,
    ) -> Self {
        Self {
            source,
            result,
            shape,
            units,
            space,
            time,
        }
    }
}

impl Operation {
    /// Only a compiled backend can provide a callable descriptor. All schema
    /// pointers are relative to this operation's advertised input schema.
    pub fn node_descriptor(&self) -> Option<Value> {
        if !self.enabled() {
            return None;
        }
        let schema = self.schema();
        let required = schema["required"].as_array();
        let spec = &self.ports;
        let properties = schema["properties"]
            .as_object()
            .expect("embedded input properties");
        let inputs: Vec<_> = properties
            .iter()
            .map(|(key, field)| {
                let escaped = key.replace('~', "~0").replace('/', "~1");
                json!({
                    "id":key, "direction":"input",
                    "schema_pointer":format!("/properties/{escaped}"),
                    "type":field.get("type").cloned().unwrap_or_else(|| json!("schema")),
                    "required":required.is_some_and(|keys| keys.iter().any(|value| value == key)),
                })
            })
            .collect();
        let shape = match spec.shape {
            Array => "array",
            Object => "object",
        };
        Some(json!({
            "version":1,
            "operation":format!("{}.{}", self.domain, self.command),
            "operation_version":1, "feature":self.feature,
            "evaluation":"explicit_read_only",
            "live_cook":false,
            "attribute_policy":"adapter_explicit",
            "source_port":spec.source, "revision_port":properties.contains_key("revision").then_some("revision"),
            "units":spec.units, "space":spec.space, "time":spec.time,
            "inputs":inputs,
            "outputs":[
                {"id":"report","direction":"output","type":"object","pointer":"/report"},
                {"id":spec.result,"direction":"output","type":shape,"pointer":format!("/report/{}", spec.result)}
            ],
            "limits":{"json_input_bytes":MAX_INPUT_BYTES,"abi_output_bytes":MAX_ABI_OUTPUT_BYTES,
                "mcp_input_frame_bytes":MAX_MCP_FRAME_BYTES},
            "refusal":{"ok":false,"error_code":"invalid_or_unsupported_input"},
            "cache_exclude":if self.domain == "mesh" && self.command == "scene-bounds" {
                vec!["/report/timings_ms"]
            } else {
                Vec::new()
            },
        }))
    }
}
