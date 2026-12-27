use dcc_compute_mesh::{Check, Snapshot, SweepRequest};
use serde_json::Value;
use std::{path::PathBuf, process::Command};

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/mesh")
        .join(name)
}
fn cli(op: &str, path: &PathBuf) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["mesh", op])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .trim_end()
        .to_string()
}
#[test]
fn sdk_cli_parity_and_stable_ids() {
    let path = example("static-crossing.json");
    let raw = std::fs::read(&path).unwrap();
    let s: Snapshot = serde_json::from_slice(&raw).unwrap();
    let direct = dcc_compute_mesh::inspect(s).unwrap();
    assert_eq!(direct.counts["triangle_crossing"], 1);
    assert_eq!(direct.checks[&Check::Normals], "partial_missing_normals");
    let cross = direct
        .findings
        .iter()
        .find(|f| f.kind == "triangle_crossing")
        .unwrap();
    assert_eq!(cross.component_id.as_deref(), Some("a-surface"));
    assert_eq!(cross.other_component_id.as_deref(), Some("b-surface"));
    assert_eq!(cross.other_vertex_ids, vec!["b0", "b1", "b2"]);
    assert_eq!(
        cli("inspect", &path),
        serde_json::json!({"ok":true,"report":direct}).to_string()
    );
    assert_eq!(std::fs::read(path).unwrap(), raw);

    // Independently request just one atomic check; no contact or topology findings.
    let mut s: Snapshot = serde_json::from_slice(&raw).unwrap();
    s.checks = vec![Check::Normals];
    let normals = dcc_compute_mesh::inspect(s).unwrap();
    assert_eq!(normals.checks.len(), 1);
    assert_eq!(normals.pairs_checked, 0);
    assert!(!normals.counts.contains_key("open_boundary_edge"));
}
#[test]
fn sdk_cli_swept_parity_same_pair_reentry() {
    let path = example("swept-reentry.json");
    let raw = std::fs::read(&path).unwrap();
    let result =
        dcc_compute_mesh::sweep(serde_json::from_slice::<SweepRequest>(&raw).unwrap()).unwrap();
    assert_eq!(result.intervals.len(), 4);
    assert_eq!(result.intervals[0].status, "contact_or_grazing");
    assert_eq!(result.intervals[1].status, "separated_reference");
    assert_eq!(result.intervals[2].status, "contact_or_grazing");
    assert_eq!(result.intervals[0].pair_id, result.intervals[2].pair_id);
    assert_eq!(
        cli("swept", &path),
        serde_json::json!({"ok":true,"report":result}).to_string()
    );
    assert_eq!(std::fs::read(path).unwrap(), raw);
}
#[test]
fn malformed_and_version_refusal() {
    let mut s: Snapshot =
        serde_json::from_slice(&std::fs::read(example("static-crossing.json")).unwrap()).unwrap();
    s.schema_version = 99;
    assert!(dcc_compute_mesh::inspect(s).is_err());
    let out = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["mesh", "repair"])
        .arg(example("static-crossing.json"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    let q: Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(q["error_code"], "invalid_or_unsupported_input");
}
