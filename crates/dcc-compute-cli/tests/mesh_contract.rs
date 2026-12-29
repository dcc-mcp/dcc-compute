#![cfg(feature = "mesh")]
use dcc_compute_mesh::{correspondence::CorrespondenceRequest, Check, Snapshot, SweepRequest};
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
#[test]
fn indexed_components_and_broad_phase_are_independent_and_read_only() {
    let path = example("topology-broadphase.json");
    let raw = std::fs::read(&path).unwrap();
    let r = dcc_compute_mesh::inspect(serde_json::from_slice::<Snapshot>(&raw).unwrap()).unwrap();
    assert_eq!(r.input_vertices, 7);
    assert_eq!(r.input_faces, 5);
    assert_eq!(r.evaluated_valid_faces, 3);
    assert_eq!(r.counts["duplicate_indexed_face"], 1);
    assert_eq!(r.counts["invalid_face_index"], 1);
    assert_eq!(r.counts["degenerate_face"], 1);
    let c = r.components.as_ref().unwrap();
    assert_eq!(c.component_count, 3);
    assert_eq!(c.isolated_vertices, 1);
    assert_eq!(c.components[0].seed_vertex_id, "a");
    assert_eq!(c.components[0].valid_face_count, 2);
    assert_eq!(c.components[1].seed_vertex_id, "d");
    assert_eq!(c.components[1].valid_face_count, 1);
    assert_eq!(c.components[2].seed_vertex_id, "isolated");
    let duplicated = r
        .findings
        .iter()
        .find(|f| f.kind == "duplicate_indexed_face")
        .unwrap();
    assert_eq!(duplicated.face_id.as_deref(), Some("duplicate"));
    assert_eq!(duplicated.other_face_id.as_deref(), Some("first"));
    let b = r.broad_phase.as_ref().unwrap();
    assert_eq!(b.candidate_pair_count, 3);
    assert_eq!(b.examples[0].face_id, "first");
    assert_eq!(b.examples[0].other_face_id, "duplicate");
    assert_eq!(
        b.examples[1].other_component_id.as_deref(),
        Some("source-B")
    );
    assert_eq!(r.pairs_checked, 0);
    assert!(!r.counts.contains_key("coplanar_overlap"));
    assert_eq!(r.checks[&Check::BroadPhase], "partial_invalid_geometry");
    assert_eq!(
        cli("inspect", &path),
        serde_json::json!({"ok":true,"report":r}).to_string()
    );
    assert_eq!(std::fs::read(path).unwrap(), raw);
}

#[test]
fn correspondence_cli_parity_and_read_only_fixture() {
    let path = example("correspondence.json");
    let raw = std::fs::read(&path).unwrap();
    let request: CorrespondenceRequest = serde_json::from_slice(&raw).unwrap();
    let report = dcc_compute_mesh::correspondence::correspond(request).unwrap();
    assert_eq!(report.results[0].status, "matched");
    assert_eq!(report.results[1].status, "ambiguous");
    assert_eq!(report.results[2].status, "unmapped");
    assert_eq!(
        cli("correspondence", &path),
        serde_json::json!({"ok":true,"report":report}).to_string()
    );
    assert_eq!(std::fs::read(path).unwrap(), raw);
}

fn check_forwarded_request<T>(op: &str, name: &str)
where
    T: serde::de::DeserializeOwned + serde::Serialize,
{
    let path = example(name);
    let input: T = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let bytes = serde_json::to_vec(&input).unwrap();
    let forwarded = dcc_compute_cli::invoke("mesh", op, serde_json::from_slice(&bytes).unwrap());
    let direct: Value = serde_json::from_str(&cli(op, &path)).unwrap();
    assert_eq!(forwarded["ok"], true);
    assert_eq!(forwarded, direct, "{name}");
}

#[test]
fn typed_mesh_requests_forward_the_same_arguments_as_the_cli() {
    check_forwarded_request::<Snapshot>("inspect", "static-crossing.json");
    check_forwarded_request::<SweepRequest>("swept", "swept-reentry.json");
    for file in ["contact-static-vf.json", "contact-swept-vf.json"] {
        check_forwarded_request::<dcc_compute_cli::ContactRequest>("contact", file);
    }
}

#[test]
fn typed_contact_query_keeps_the_mode_and_rejects_invalid_tolerance() {
    use dcc_compute_cli::{invoke, ContactQuery, ContactRequest};
    let request = ContactRequest {
        schema_version: 1,
        query: ContactQuery::StaticEe {
            edge_a: [[0., 0., 0.], [1., 0., 0.]],
            edge_b: [[0.5, -1., 0.], [0.5, 1., 0.]],
            tolerance_m: 1e-5,
        },
    };
    let mut args = serde_json::to_value(request).unwrap();
    assert_eq!(args["query"]["mode"], "static_ee");
    let response = invoke("mesh", "contact", args.clone());
    assert_eq!(response["ok"], true);
    assert_eq!(response["report"]["min_distance_m"], 0.);
    args["query"]["tolerance_m"] = serde_json::json!(-1.);
    let refusal = invoke("mesh", "contact", args);
    assert_eq!(refusal["ok"], false);
    assert_eq!(refusal["error_code"], "invalid_or_unsupported_input");
}
