use dcc_compute_cli::{capabilities, OPERATIONS};
use serde_json::Value;
use std::{collections::BTreeSet, fs, path::Path};

#[test]
fn each_compiled_port_resolves_against_its_schema_and_real_result() {
    let manifest = capabilities();
    let entries = manifest["report"]["operations"].as_array().unwrap();
    let mut ids = BTreeSet::new();
    for op in OPERATIONS {
        let entry = entries
            .iter()
            .find(|e| e["domain"] == op.domain && e["command"] == op.command);
        if !op.enabled() {
            assert!(entry.is_none());
            assert!(op.node_descriptor().is_none());
            continue;
        }
        let entry = entry.unwrap();
        let node = &entry["node"];
        let id = node["operation"].as_str().unwrap();
        assert!(ids.insert(id));
        assert_eq!(node["operation_version"], entry["operation_version"]);
        assert_eq!(node["feature"], entry["feature"]);
        assert_eq!(node["live_cook"], false);
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples")
            .join(op.example);
        let payload: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        let schema = &entry["input_schema"];
        let inputs = node["inputs"].as_array().unwrap();
        assert_eq!(
            inputs.len(),
            schema["properties"].as_object().unwrap().len()
        );
        for port in inputs {
            let key = port["id"].as_str().unwrap();
            assert_eq!(port["direction"], "input");
            assert_eq!(
                schema.pointer(port["schema_pointer"].as_str().unwrap()),
                Some(&schema["properties"][key])
            );
            if port["required"] == true {
                assert!(payload.get(key).is_some(), "{id} missing {key}");
            }
        }
        assert!(
            payload.get(node["source_port"].as_str().unwrap()).is_some(),
            "{id}"
        );
        let units = node["units"].as_str().unwrap();
        if units.starts_with('/') {
            assert!(payload.pointer(units).unwrap().is_string(), "{id}");
        }
        let answer = op.invoke(payload);
        assert_eq!(answer["ok"], true, "{id}: {answer}");
        for port in node["outputs"].as_array().unwrap() {
            assert_eq!(port["direction"], "output");
            let value = answer.pointer(port["pointer"].as_str().unwrap()).unwrap();
            match port["type"].as_str().unwrap() {
                "array" => assert!(value.is_array(), "{id} {port}"),
                "object" => assert!(value.is_object(), "{id} {port}"),
                shape => panic!("unexpected port type {shape}"),
            }
        }
    }
    assert_eq!(ids.len(), entries.len());
}
