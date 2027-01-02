#[cfg(all(feature = "mesh", feature = "particles"))]
use dcc_compute_mesh::{Snapshot, SweepRequest};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};
const INSPECT: &str = "compute_mesh_ops__inspect_quality";
const SWEPT: &str = "compute_mesh_ops__inspect_swept_primitives";
const CONTACTS: &str = "compute_mesh_ops__query_contacts";
const CORRESPONDENCE: &str = "compute_mesh_ops__query_surface_correspondence";
const NEIGHBORS: &str = "compute_particle_ops__inspect_neighbors";
type Case = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
);
const CASES: &[Case] = &[
    (
        "mesh",
        "mesh",
        "transfer",
        "compute_mesh_ops__transfer_channels",
        "mesh/transfer.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "follow",
        "compute_mesh_ops__follow_surface",
        "mesh/follow.json",
        "schema_version",
    ),
    (
        "texture",
        "texture",
        "tangent-audit",
        "compute_texture_ops__audit_tangent_space",
        "texture/tangent-audit.json",
        "schema_version",
    ),
    (
        "texture",
        "texture",
        "atlas-pad",
        "compute_texture_ops__pad_atlas",
        "texture/atlas-pad.json",
        "schema_version",
    ),
    (
        "texture",
        "material",
        "channels",
        "compute_material_ops__channels",
        "material/channels.json",
        "schema_version",
    ),
    (
        "scene",
        "scene",
        "impact",
        "compute_scene_ops__dependency_impact",
        "scene/impact.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "xpbd-step",
        "compute_mesh_ops__xpbd_step",
        "mesh/xpbd-step.json",
        "schema_version",
    ),
    (
        "particles",
        "particles",
        "dynamics",
        "compute_particle_ops__dynamics",
        "particles/dynamics.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "curve-sweep",
        "compute_mesh_ops__sweep_curve",
        "mesh/curve-sweep.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "distance",
        "compute_mesh_ops__intrinsic_distance",
        "mesh/distance.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "decimate",
        "compute_mesh_ops__decimate",
        "mesh/decimate-attributes.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "remesh",
        "compute_mesh_ops__remesh_patch",
        "mesh/remesh.json",
        "schema_version",
    ),
    (
        "mesh",
        "rig",
        "bind",
        "compute_rig_ops__bind",
        "rig/bind.json",
        "schema_version",
    ),
    (
        "mesh",
        "rig",
        "bind-shell",
        "compute_rig_ops__bind_shell",
        "rig/bind-shell.json",
        "schema_version",
    ),
    (
        "mesh",
        "rig",
        "verify-skin",
        "compute_rig_ops__verify_skin",
        "rig/verify-skin.json",
        "schema_version",
    ),
    (
        "mesh",
        "rig",
        "fit-skin",
        "compute_rig_ops__fit_skin",
        "rig/fit-skin.json",
        "schema_version",
    ),
    (
        "mesh",
        "hair",
        "strand",
        "compute_hair_ops__step_rooted_strand",
        "hair/strand.json",
        "schema_version",
    ),
    (
        "mesh",
        "hair",
        "ribbon",
        "compute_hair_ops__step_ribbon",
        "hair/ribbon.json",
        "schema_version",
    ),
    (
        "motion",
        "motion",
        "retarget",
        "compute_motion_ops__retarget",
        "motion/retarget.json",
        "schema_version",
    ),
    (
        "motion",
        "motion",
        "reduce",
        "compute_motion_ops__reduce_keys",
        "motion/reduce.json",
        "schema_version",
    ),
    (
        "motion",
        "motion",
        "quality",
        "compute_motion_ops__quality",
        "motion/quality.json",
        "schema_version",
    ),
    (
        "mesh",
        "pcg",
        "scatter",
        "compute_pcg_ops__scatter",
        "pcg/tiles.json",
        "schema_version",
    ),
    (
        "render",
        "render",
        "compare",
        "compute_render_ops__compare",
        "render/compare.json",
        "schema_version",
    ),
    (
        "render",
        "render",
        "reproject",
        "compute_render_ops__reproject",
        "render/reproject.json",
        "schema_version",
    ),
    (
        "render",
        "render",
        "refine-temporal",
        "compute_render_ops__refine_temporal",
        "render/refine-temporal.json",
        "schema_version",
    ),
    (
        "render",
        "render",
        "track-camera",
        "compute_render_ops__track_camera",
        "render/track-camera.json",
        "schema_version",
    ),
    (
        "media",
        "media",
        "denoise-plan",
        "compute_media_ops__plan_render_denoise",
        "media/denoise-plan.json",
        "schema_version",
    ),
    (
        "texture",
        "texture",
        "pixels",
        "compute_texture_ops__material_pixels",
        "texture/pixels.json",
        "schema_version",
    ),
    (
        "mesh",
        "mesh",
        "reference-contour",
        "compute_mesh_ops__reference_contour",
        "mesh/reference-contour.json",
        "schema_version",
    ),
    (
        "cloth",
        "cloth",
        "membrane",
        "compute_cloth_ops__membrane",
        "cloth/membrane.json",
        "schema_version",
    ),
    (
        "soft-body",
        "soft-body",
        "deform",
        "compute_soft_body_ops__deform",
        "soft-body/deform.json",
        "schema_version",
    ),
    (
        "rigid",
        "rigid",
        "step",
        "compute_rigid_ops__step",
        "rigid/step.json",
        "schema_version",
    ),
    (
        "volume",
        "volume",
        "step",
        "compute_volume_ops__step",
        "volume/step.json",
        "schema_version",
    ),
    // Each new operation must have a fixture independent of the dispatcher.
];

fn enabled(feature: &str) -> bool {
    match feature {
        "cloth" => cfg!(feature = "cloth"),
        "soft-body" => cfg!(feature = "soft-body"),
        "rigid" => cfg!(feature = "rigid"),
        "volume" => cfg!(feature = "volume"),
        "scene" => cfg!(feature = "scene"),
        "motion" => cfg!(feature = "motion"),
        "render" => cfg!(feature = "render"),
        "media" => cfg!(feature = "media"),
        "mesh" => cfg!(feature = "mesh"),
        "texture" => cfg!(feature = "texture"),
        "particles" => cfg!(feature = "particles"),
        _ => panic!("missing test feature {feature}"),
    }
}

#[test]
fn fixture_catalogue_and_transport_equivalence() {
    let mut server = Server::new();
    server.init("2025-11-25");
    let catalogue = server.rpc(json!("catalogue"), "tools/list", json!({}));
    let list = catalogue["result"]["tools"].as_array().unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for &(feature, domain, command, name, fixture, negative) in CASES {
        assert!(seen.insert(name));
        let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples")
            .join(fixture);
        let raw = std::fs::read(&file).unwrap();
        let args: Value = serde_json::from_slice(&raw).unwrap();
        let advertised = list.iter().find(|v| v["name"] == name);
        assert_eq!(advertised.is_some(), enabled(feature), "{name}");
        let call = |server: &mut Server, a: &Value| {
            server.rpc(
                json!(name),
                "tools/call",
                json!({"name":name,"arguments":a}),
            )
        };
        let actual = call(&mut server, &args);
        let cli = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
            .args([domain, command])
            .arg(&file)
            .output()
            .unwrap();
        if !enabled(feature) {
            assert_eq!(actual["error"]["code"], -32602);
            assert_eq!(cli.status.code(), Some(2));
            assert!(String::from_utf8_lossy(&cli.stderr).contains("not enabled"));
            continue;
        }
        let sdk = dcc_compute_cli::invoke(domain, command, args.clone());
        assert_eq!(sdk["ok"], true, "{name} {sdk}");
        assert_eq!(
            actual["result"]["content"][0]["text"],
            sdk.to_string(),
            "{name}"
        );
        assert_eq!(actual["result"]["isError"], false);
        assert!(
            cli.status.success(),
            "{}",
            String::from_utf8_lossy(&cli.stderr)
        );
        assert_eq!(
            String::from_utf8(cli.stdout).unwrap().trim_end(),
            sdk.to_string(),
            "{name}"
        );
        assert_eq!(std::fs::read(&file).unwrap(), raw);
        let mut invalid = args;
        invalid[negative] = json!(99);
        let response = call(&mut server, &invalid);
        assert_eq!(response["result"]["isError"], true, "{name}");
        assert_eq!(
            response["result"]["structuredContent"]["error_code"],
            "invalid_or_unsupported_input"
        );
    }
    server.close();
}
struct Server {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}
impl Server {
    fn new() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
            .arg("mcp-serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }
    fn send(&mut self, v: Value) {
        writeln!(self.stdin, "{v}").unwrap();
        self.stdin.flush().unwrap();
    }
    fn read(&mut self) -> Value {
        let mut line = String::new();
        assert!(
            self.stdout.read_line(&mut line).unwrap() > 0,
            "server closed"
        );
        serde_json::from_str(&line).unwrap()
    }
    fn rpc(&mut self, id: Value, method: &str, params: Value) -> Value {
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}));
        let r = self.read();
        assert_eq!(r["id"], id);
        assert_eq!(r["jsonrpc"], "2.0");
        r
    }
    fn init(&mut self, requested: &str) -> Value {
        let r=self.rpc(json!("init"),"initialize",json!({"protocolVersion":requested,"capabilities":{},"clientInfo":{"name":"contract-test","version":"1"}}));
        self.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        r
    }
    fn close(self) {
        let Self {
            mut child,
            stdin,
            stdout,
        } = self;
        drop(stdin);
        assert!(child.wait().unwrap().success());
        let mut line = String::new();
        let mut stdout = stdout;
        assert_eq!(
            stdout.read_line(&mut line).unwrap(),
            0,
            "unexpected stdout or notification reply"
        );
    }
}
#[cfg(feature = "mesh")]
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/mesh")
        .join(name)
}
#[cfg(all(feature = "mesh", feature = "particles"))]
fn cli(op: &str, p: &PathBuf) -> String {
    let r = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["mesh", op])
        .arg(p)
        .output()
        .unwrap();
    assert!(r.status.success());
    String::from_utf8(r.stdout).unwrap().trim_end().to_string()
}
#[test]
fn feature_profile_catalogue_and_disabled_domain_refusal() {
    let mut s = Server::new();
    s.init("2025-11-25");
    let unlisted = s.rpc(
        json!("empty"),
        "tools/call",
        json!({"name":"","arguments":{"preset":"stone_joint_v1"}}),
    );
    assert_eq!(unlisted["error"]["code"], -32602);
    assert_eq!(unlisted["error"]["message"], "Unknown tool");
    let l = s.rpc(json!(1), "tools/list", json!({}));
    let tools = l["result"]["tools"].as_array().unwrap();
    let expected_count = (if cfg!(feature = "mesh") { 6 } else { 0 })
        + (if cfg!(feature = "particles") { 1 } else { 0 })
        + (if cfg!(feature = "texture") { 2 } else { 0 })
        + CASES.iter().filter(|case| enabled(case.0)).count();
    assert_eq!(tools.len(), expected_count);
    let manifest = dcc_compute_cli::capabilities();
    for tool in tools {
        let operation = manifest["report"]["operations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|op| op["tool"] == tool["name"])
            .unwrap();
        assert_eq!(operation["input_schema"], tool["inputSchema"]);
        assert_eq!(operation["node"], tool["_meta"]["dcc-compute/node"]);
    }
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names.contains(&INSPECT), cfg!(feature = "mesh"));
    assert_eq!(names.contains(&SWEPT), cfg!(feature = "mesh"));
    assert_eq!(names.contains(&CONTACTS), cfg!(feature = "mesh"));
    assert_eq!(
        names.contains(&"compute_mesh_ops__project_reference"),
        cfg!(feature = "mesh")
    );
    assert_eq!(
        names.contains(&"compute_mesh_ops__query_scene_bounds"),
        cfg!(feature = "mesh")
    );
    assert_eq!(names.contains(&CORRESPONDENCE), cfg!(feature = "mesh"));
    assert_eq!(names.contains(&NEIGHBORS), cfg!(feature = "particles"));
    assert_eq!(
        names.contains(&"compute_texture_ops__evaluate_field"),
        cfg!(feature = "texture")
    );
    assert_eq!(
        names.contains(&"compute_texture_ops__bake_material_report"),
        cfg!(feature = "texture")
    );

    if !cfg!(feature = "mesh") {
        let r = s.rpc(
            json!(2),
            "tools/call",
            json!({"name": INSPECT, "arguments": {}}),
        );
        assert_eq!(r["error"]["code"], -32602);
        assert!(r["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not enabled"));
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/mesh/static-crossing.json");
        let denied = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
            .args(["mesh", "inspect"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(denied.status.code(), Some(2));
        let err: Value = serde_json::from_slice(&denied.stderr).unwrap();
        assert_eq!(err["ok"], false);
        assert!(err["message"].as_str().unwrap().contains("not enabled"));
        let contact_mcp = s.rpc(
            json!(21),
            "tools/call",
            json!({"name": CONTACTS, "arguments": {}}),
        );
        assert_eq!(contact_mcp["error"]["code"], -32602);
        assert!(contact_mcp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not enabled"));
        let contact_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/mesh/contact-static-vf.json");
        let contact_denied = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
            .args(["mesh", "contact"])
            .arg(&contact_path)
            .output()
            .unwrap();
        assert_eq!(contact_denied.status.code(), Some(2));
        let contact_err: Value = serde_json::from_slice(&contact_denied.stderr).unwrap();
        assert_eq!(contact_err["ok"], false);
        assert!(contact_err["message"]
            .as_str()
            .unwrap()
            .contains("not enabled"));
    }
    if !cfg!(feature = "particles") {
        let r = s.rpc(
            json!(3),
            "tools/call",
            json!({"name": NEIGHBORS, "arguments": {}}),
        );
        assert_eq!(r["error"]["code"], -32602);
        assert!(r["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not enabled"));
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/particles/neighbor-query.json");
        let denied = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
            .args(["particles", "neighbors"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(denied.status.code(), Some(2));
        let err: Value = serde_json::from_slice(&denied.stderr).unwrap();
        assert_eq!(err["ok"], false);
        assert!(err["message"].as_str().unwrap().contains("not enabled"));
    }
    s.close();
}
#[cfg(all(feature = "mesh", feature = "particles"))]
#[test]
fn actual_stdio_three_way_parity() {
    let mut s = Server::new();
    let r = s.init("2025-11-25");
    assert_eq!(r["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(r["result"]["serverInfo"]["name"], "dcc-compute");
    let l = s.rpc(json!(1), "tools/list", json!({}));
    let tools = l["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|tool| tool["name"] == NEIGHBORS));
    for (name, op, file) in [
        (INSPECT, "inspect", "static-crossing.json"),
        (INSPECT, "inspect", "topology-broadphase.json"),
        (SWEPT, "swept", "swept-reentry.json"),
    ] {
        let t = tools.iter().find(|v| v["name"] == name).unwrap();
        assert_eq!(t["annotations"]["readOnlyHint"], true);
        assert_eq!(t["inputSchema"]["properties"]["schema_version"]["const"], 1);
        let path = fixture(file);
        let raw = std::fs::read(&path).unwrap();
        let args: Value = serde_json::from_slice(&raw).unwrap();
        let direct = if name == INSPECT {
            serde_json::to_value(
                dcc_compute_mesh::inspect(serde_json::from_slice::<Snapshot>(&raw).unwrap())
                    .unwrap(),
            )
            .unwrap()
        } else {
            serde_json::to_value(
                dcc_compute_mesh::sweep(serde_json::from_slice::<SweepRequest>(&raw).unwrap())
                    .unwrap(),
            )
            .unwrap()
        };
        let expected = json!({"ok":true,"report":direct}).to_string();
        let r = s.rpc(
            json!(2),
            "tools/call",
            json!({"name":name,"arguments":args}),
        );
        let body = &r["result"];
        assert_eq!(body["isError"], false);
        let text = body["content"][0]["text"].as_str().unwrap();
        assert_eq!(text, cli(op, &path));
        assert_eq!(text, expected);
        // JSON number parsing may change a float's last bit: compare both reparsed values.
        assert_eq!(
            body["structuredContent"],
            serde_json::from_str::<Value>(text).unwrap()
        );
        assert_eq!(std::fs::read(path).unwrap(), raw);
    }
    s.close();
}
#[cfg(feature = "mesh")]
#[test]
fn protocol_and_typed_negative_boundary() {
    let mut s = Server::new();
    assert_eq!(
        s.rpc(json!(1), "tools/list", json!({}))["error"]["code"],
        -32002
    );
    assert_eq!(
        s.rpc(
            json!(2),
            "initialize",
            json!({"protocolVersion":"2025-06-18"})
        )["error"]["code"],
        -32602
    );
    let r=s.rpc(json!(3),"initialize",json!({"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"x","version":"1"}}));
    assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(
        s.rpc(json!(4), "tools/list", json!({}))["error"]["code"],
        -32002
    );
    s.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    assert_eq!(s.rpc(json!(5), "ping", json!({}))["result"], json!({}));
    assert_eq!(
        s.rpc(json!(6), "tools/list", json!({"cursor":"unknown"}))["error"]["code"],
        -32602
    );
    assert_eq!(
        s.rpc(
            json!(7),
            "tools/call",
            json!({"name":"mesh_repair","arguments":{}})
        )["error"]["code"],
        -32602
    );
    let path = fixture("static-crossing.json");
    let mut args: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    args["schema_version"] = json!(99);
    let r = s.rpc(
        json!(8),
        "tools/call",
        json!({"name":INSPECT,"arguments":args}),
    );
    assert_eq!(r["result"]["isError"], true);
    assert_eq!(
        r["result"]["structuredContent"]["error_code"],
        "invalid_or_unsupported_input"
    );
    let path = fixture("swept-reentry.json");
    let mut args: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    args["file"] = json!("never-read.json");
    let r = s.rpc(
        json!(9),
        "tools/call",
        json!({"name":SWEPT,"arguments":args}),
    );
    assert_eq!(r["result"]["isError"], true);
    assert_eq!(
        s.rpc(json!(10), "resources/read", json!({}))["error"]["code"],
        -32601
    );
    writeln!(s.stdin, "{{not json}}").unwrap();
    s.stdin.flush().unwrap();
    assert_eq!(s.read()["error"]["code"], -32700);
    s.close();
}
#[cfg(feature = "mesh")]
#[test]
fn legacy_text_only_and_version_negotiation() {
    for requested in ["2025-03-26", "2024-11-05", "unsupported"] {
        let mut s = Server::new();
        let r = s.init(requested);
        let chosen = r["result"]["protocolVersion"].as_str().unwrap();
        assert_eq!(
            chosen,
            if requested == "unsupported" {
                "2025-11-25"
            } else {
                requested
            }
        );
        if requested != "unsupported" {
            let args: Value =
                serde_json::from_slice(&std::fs::read(fixture("static-crossing.json")).unwrap())
                    .unwrap();
            let r = s.rpc(
                json!(1),
                "tools/call",
                json!({"name":INSPECT,"arguments":args}),
            );
            assert_eq!(r["result"]["isError"], false);
            assert!(r["result"].get("structuredContent").is_none());
            assert!(r["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("triangle_crossing"));
        }
        s.close();
    }
}

#[cfg(feature = "particles")]
#[test]
fn particle_native_sdk_cli_mcp_parity_and_budget_refusal() {
    const NAME: &str = "compute_particle_ops__inspect_neighbors";
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/particles/neighbor-query.json");
    let before = std::fs::read(&path).unwrap();
    let args: Value = serde_json::from_slice(&before).unwrap();
    let report =
        dcc_compute_particles::inspect_neighbors(serde_json::from_value(args.clone()).unwrap())
            .unwrap();
    let expected = json!({"ok":true,"report":serde_json::to_value(report).unwrap()});
    let actual = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["particles", "neighbors"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(actual.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&actual.stdout).unwrap(),
        expected
    );
    let mut s = Server::new();
    s.init("2025-11-25");
    let l = s.rpc(json!(1), "tools/list", json!({}));
    let tool = l["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    let r = s.rpc(
        json!(2),
        "tools/call",
        json!({"name":NAME,"arguments":args.clone()}),
    );
    assert_eq!(r["result"]["isError"], false);
    assert_eq!(r["result"]["structuredContent"], expected);
    assert_eq!(
        r["result"]["content"][0]["text"].as_str().unwrap(),
        String::from_utf8(actual.stdout).unwrap().trim_end()
    );
    let mut bad = args.clone();
    bad["max_output_neighbors"] = json!(1);
    let r = s.rpc(json!(3), "tools/call", json!({"name":NAME,"arguments":bad}));
    assert_eq!(r["result"]["isError"], true);
    assert_eq!(r["result"]["structuredContent"]["ok"], false);
    assert!(r["result"]["structuredContent"].get("report").is_none());
    let bad_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/particles/budget-reject.json");
    let bad_before = std::fs::read(&bad_path).unwrap();
    let denied = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["particles", "neighbors"])
        .arg(&bad_path)
        .output()
        .unwrap();
    assert_eq!(denied.status.code(), Some(2));
    assert!(denied.stdout.is_empty());
    assert_eq!(
        serde_json::from_slice::<Value>(&denied.stderr).unwrap(),
        r["result"]["structuredContent"]
    );
    assert_eq!(std::fs::read(bad_path).unwrap(), bad_before);
    let mut bad = args;
    bad["query_ids"] = json!([999999]);
    let r = s.rpc(json!(4), "tools/call", json!({"name":NAME,"arguments":bad}));
    assert_eq!(r["result"]["isError"], true);
    assert_eq!(std::fs::read(path).unwrap(), before);
    s.close();
}

#[cfg(feature = "mesh")]
#[test]
fn contact_sdk_cli_mcp_parity_and_refusal() {
    let mut s = Server::new();
    s.init("2025-11-25");
    let l = s.rpc(json!(1), "tools/list", json!({}));
    let tool = l["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == CONTACTS)
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert_eq!(
        tool["inputSchema"]["properties"]["schema_version"]["const"],
        1
    );

    // Static VF parity
    let static_path = fixture("contact-static-vf.json");
    let static_raw = std::fs::read(&static_path).unwrap();
    let static_args: Value = serde_json::from_slice(&static_raw).unwrap();
    let static_cli = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["mesh", "contact"])
        .arg(&static_path)
        .output()
        .unwrap();
    assert!(static_cli.status.success());
    let static_cli_out = String::from_utf8(static_cli.stdout).unwrap();
    let static_cli_out = static_cli_out.trim_end();
    let static_sdk = dcc_compute_mesh::contact::query_static_vf(
        [0.25, 0.25, 0.0],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        0.001,
    )
    .unwrap();
    let static_expected = json!({"ok": true, "report": static_sdk}).to_string();
    let static_mcp = s.rpc(
        json!(2),
        "tools/call",
        json!({"name": CONTACTS, "arguments": static_args.clone()}),
    );
    assert_eq!(static_mcp["result"]["isError"], false);
    assert_eq!(
        static_mcp["result"]["content"][0]["text"].as_str().unwrap(),
        static_cli_out
    );
    assert_eq!(
        static_mcp["result"]["content"][0]["text"].as_str().unwrap(),
        static_expected
    );

    // Swept VF parity
    let swept_path = fixture("contact-swept-vf.json");
    let swept_raw = std::fs::read(&swept_path).unwrap();
    let swept_args: Value = serde_json::from_slice(&swept_raw).unwrap();
    let swept_cli = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["mesh", "contact"])
        .arg(&swept_path)
        .output()
        .unwrap();
    assert!(swept_cli.status.success());
    let swept_cli_out = String::from_utf8(swept_cli.stdout).unwrap();
    let swept_cli_out = swept_cli_out.trim_end();
    let swept_cfg = dcc_compute_mesh::contact::SweptConfig {
        tolerance_m: 0.001,
        time_resolution: 0.001,
        max_evals: 4096,
        max_findings: 100,
    };
    let swept_sdk = dcc_compute_mesh::contact::query_swept_vf(
        [0.25, 0.25, 0.5],
        [0.25, 0.25, -0.5],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &swept_cfg,
    )
    .unwrap();
    let swept_expected = json!({"ok": true, "report": swept_sdk}).to_string();
    let swept_mcp = s.rpc(
        json!(3),
        "tools/call",
        json!({"name": CONTACTS, "arguments": swept_args}),
    );
    assert_eq!(swept_mcp["result"]["isError"], false);
    assert_eq!(
        swept_mcp["result"]["content"][0]["text"].as_str().unwrap(),
        swept_cli_out
    );
    assert_eq!(
        swept_mcp["result"]["content"][0]["text"].as_str().unwrap(),
        swept_expected
    );

    // Negative: wrong schema_version
    let mut bad_ver = static_args.clone();
    bad_ver["schema_version"] = json!(99);
    let r = s.rpc(
        json!(4),
        "tools/call",
        json!({"name": CONTACTS, "arguments": bad_ver}),
    );
    assert_eq!(r["result"]["isError"], true);
    assert_eq!(
        r["result"]["structuredContent"]["error_code"],
        "invalid_or_unsupported_input"
    );

    // Negative: unknown field
    let mut bad_field = static_args.clone();
    bad_field["file"] = json!("never-read.json");
    let r = s.rpc(
        json!(5),
        "tools/call",
        json!({"name": CONTACTS, "arguments": bad_field}),
    );
    assert_eq!(r["result"]["isError"], true);

    // Negative: degenerate zero-area triangle
    let mut degen = static_args;
    degen["query"]["face"] = json!([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
    let r = s.rpc(
        json!(6),
        "tools/call",
        json!({"name": CONTACTS, "arguments": degen}),
    );
    assert_eq!(r["result"]["isError"], true);
    assert!(r["result"]["structuredContent"]["message"]
        .as_str()
        .unwrap()
        .contains("degenerate"));

    // Static EE parity
    let static_ee_args = json!({
        "schema_version": 1,
        "query": {
            "mode": "static_ee",
            "edge_a": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "edge_b": [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
            "tolerance_m": 0.001
        }
    });
    let static_ee_sdk = dcc_compute_mesh::contact::query_static_ee(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
        0.001,
    )
    .unwrap();
    let static_ee_mcp = s.rpc(
        json!(7),
        "tools/call",
        json!({"name": CONTACTS, "arguments": static_ee_args}),
    );
    assert_eq!(static_ee_mcp["result"]["isError"], false);
    assert_eq!(
        static_ee_mcp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
        json!({"ok": true, "report": static_ee_sdk}).to_string()
    );

    // Swept EE parity
    let swept_ee_args = json!({
        "schema_version": 1,
        "query": {
            "mode": "swept_ee",
            "edge_a_start": [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]],
            "edge_a_end": [[0.0, 0.0, -0.5], [1.0, 0.0, -0.5]],
            "edge_b_start": [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
            "edge_b_end": [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
            "config": {
                "tolerance_m": 0.001,
                "time_resolution": 0.001,
                "max_evals": 4096,
                "max_findings": 100
            }
        }
    });
    let swept_ee_sdk = dcc_compute_mesh::contact::query_swept_ee(
        [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]],
        [[0.0, 0.0, -0.5], [1.0, 0.0, -0.5]],
        [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
        [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
        &swept_cfg,
    )
    .unwrap();
    let swept_ee_mcp = s.rpc(
        json!(8),
        "tools/call",
        json!({"name": CONTACTS, "arguments": swept_ee_args.clone()}),
    );
    assert_eq!(swept_ee_mcp["result"]["isError"], false);
    assert_eq!(
        swept_ee_mcp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
        json!({"ok": true, "report": swept_ee_sdk}).to_string()
    );

    // Negative: unknown field inside SweptConfig
    let mut bad_cfg = swept_ee_args;
    bad_cfg["query"]["config"]["unknown_opt"] = json!(true);
    let r = s.rpc(
        json!(9),
        "tools/call",
        json!({"name": CONTACTS, "arguments": bad_cfg}),
    );
    assert_eq!(r["result"]["isError"], true);
    assert!(r["result"]["structuredContent"]["message"]
        .as_str()
        .unwrap()
        .contains("unknown field"));

    s.close();
}

#[cfg(feature = "mesh")]
#[test]
fn correspondence_sdk_cli_mcp_parity_and_restrictions() {
    let mut s = Server::new();
    s.init("2025-11-25");
    let list = s.rpc(json!(1), "tools/list", json!({}));
    let tool = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == CORRESPONDENCE)
        .unwrap();
    assert_eq!(tool["annotations"]["readOnlyHint"], true);
    assert_eq!(
        tool["inputSchema"]["properties"]["schema_version"]["const"],
        1
    );

    let path = fixture("correspondence.json");
    let raw = std::fs::read(&path).unwrap();
    let args: Value = serde_json::from_slice(&raw).unwrap();
    let request: dcc_compute_mesh::correspondence::CorrespondenceRequest =
        serde_json::from_value(args.clone()).unwrap();
    let direct = dcc_compute_mesh::correspondence::correspond(request).unwrap();
    let expected = json!({"ok":true,"report":direct}).to_string();

    let cli = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["mesh", "correspondence"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    assert_eq!(String::from_utf8(cli.stdout).unwrap().trim_end(), expected);

    let mcp = s.rpc(
        json!(2),
        "tools/call",
        json!({"name": CORRESPONDENCE, "arguments": args}),
    );
    assert_eq!(mcp["result"]["isError"], false);
    assert_eq!(mcp["result"]["content"][0]["text"], expected);
    assert_eq!(
        mcp["result"]["structuredContent"],
        json!({"ok":true,"report":direct})
    );
    s.close();
}

#[cfg(all(feature = "mesh", feature = "particles"))]
#[test]
fn scene_bounds_mcp_and_cli_parity_and_refusal() {
    let origin = 1_000_000.0_f64;
    let payload = json!({
        "schema_version": 1,
        "unit": "centimeters",
        "revision": 1,
        "prototypes": [
            {
                "id": "unit_cm_sliver",
                "local_bounds": { "min": [0.0, -0.5, -0.5], "max": [3.0 / 128.0, 0.5, 0.5] }
            }
        ],
        "occurrences": [
            {
                "id": "occ_precision",
                "prototype_id": "unit_cm_sliver",
                "world_transform": {
                    "rows": [
                        [1.0, 0.0, 0.0, origin + 3.0 / 128.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0]
                    ]
                }
            }
        ],
        "refit": {
            "revision": 2,
            "updates": [
                {
                    "id": "occ_precision",
                    "world_transform": {
                        "rows": [
                            [1.0, 0.0, 0.0, origin + 3.0 / 128.0 + 1.0 / 16.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0]
                        ]
                    }
                }
            ]
        },
        "region_queries": [
            {
                "id": "old_probe",
                "bounds": {
                    "min": [origin + 5.0 / 128.0, 0.0, 0.0],
                    "max": [origin + 5.0 / 128.0, 0.0, 0.0]
                }
            },
            {
                "id": "new_probe",
                "bounds": {
                    "min": [origin + 13.0 / 128.0, 0.0, 0.0],
                    "max": [origin + 13.0 / 128.0, 0.0, 0.0]
                }
            }
        ],
        "compare_refit_with_rebuild": true,
        "include_changes": true
    });

    let mut s = Server::new();
    s.init("2025-11-25");
    let mcp_res = s.rpc(
        json!(101),
        "tools/call",
        json!({"name": "compute_mesh_ops__query_scene_bounds", "arguments": payload.clone()}),
    );
    assert_eq!(mcp_res["result"]["isError"], false);
    let report = &mcp_res["result"]["structuredContent"]["report"];
    assert_eq!(report["initial_revision"], 1);
    assert_eq!(report["final_revision"], 2);
    assert_eq!(report["refit_applied"], true);
    assert_eq!(report["refit_matches_rebuild"], true);
    assert_eq!(report["region_results"][0]["id"], "old_probe");
    assert_eq!(report["region_results"][0]["candidate_count"], 0);
    assert_eq!(
        report["region_results"][0]["changes"],
        json!({"entered": [], "exited": ["occ_precision"]})
    );
    assert_eq!(
        report["region_results"][1]["changes"],
        json!({"entered": ["occ_precision"], "exited": []})
    );
    assert_eq!(report["region_results"][1]["id"], "new_probe");
    assert_eq!(
        report["region_results"][1]["occurrence_ids"],
        json!(["occ_precision"])
    );

    // Negative: revision regression must be refused.
    let mut bad_rev = payload.clone();
    bad_rev["refit"]["revision"] = json!(1);
    let err_res = s.rpc(
        json!(102),
        "tools/call",
        json!({"name": "compute_mesh_ops__query_scene_bounds", "arguments": bad_rev}),
    );
    assert_eq!(err_res["result"]["isError"], true);
    assert!(err_res["result"]["structuredContent"]["message"]
        .as_str()
        .unwrap()
        .contains("strictly greater"));

    s.close();

    // CLI smoke test using a temporary file.
    let tmp = std::env::temp_dir().join(format!(
        "dcc_compute_scene_bounds_{}.json",
        std::process::id()
    ));
    std::fs::write(&tmp, payload.to_string()).unwrap();
    let out = cli("scene-bounds", &tmp);
    let _ = std::fs::remove_file(&tmp);
    let cli_json: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(cli_json["ok"], true);
    assert_eq!(cli_json["report"]["refit_matches_rebuild"], true);
    let sdk =
        dcc_compute_mesh::scene::evaluate_scene_bounds(serde_json::from_value(payload).unwrap())
            .unwrap();
    let stable = |mut value: Value| {
        let measurements = value.as_object_mut().unwrap().remove("timings_ms").unwrap();
        assert!(measurements
            .as_object()
            .unwrap()
            .values()
            .all(|v| v.as_f64().unwrap() >= 0.0));
        value
    };
    let expected = stable(serde_json::to_value(sdk).unwrap());
    assert_eq!(expected, stable(report.clone()));
    assert_eq!(expected, stable(cli_json["report"].clone()));
    assert_eq!(
        cli_json["report"]["region_results"][1]["occurrence_ids"],
        json!(["occ_precision"])
    );
}

#[cfg(feature = "texture")]
#[test]
fn texture_mcp_and_cli_contract_roundtrip() {
    let mut s = Server::new();
    s.init("2025-11-25");

    let eval_args = json!({
        "schema_version": 1,
        "seed": 0,
        "physical_size_m": [1.0, 1.0],
        "footprint_m": [0.125, 0.125],
        "filter_mode": "exact_box",
        "field": {
            "kind": "periodic_sine",
            "cycles_x": 10.0,
            "cycles_y": 0.0,
            "phase_rad": 0.0
        },
        "sample_points_m": [
            [0.0625, 0.5], [0.1875, 0.5], [0.3125, 0.5], [0.4375, 0.5],
            [0.5625, 0.5], [0.6875, 0.5], [0.8125, 0.5], [0.9375, 0.5]
        ]
    });
    let r = s.rpc(
        json!(201),
        "tools/call",
        json!({"name": "compute_texture_ops__evaluate_field", "arguments": eval_args}),
    );
    assert_eq!(r["result"]["isError"], false);
    let rms = r["result"]["structuredContent"]["report"]["rms"]
        .as_f64()
        .unwrap();
    assert!(
        (rms - 0.12732395).abs() < 1e-6,
        "unexpected exact box RMS: {rms}"
    );

    let recipe = serde_json::to_value(dcc_compute_texture::preset_stone_joint()).unwrap();
    let bake_args = json!({
        "recipe": recipe,
        "width": 32,
        "height": 32,
        "tile_size": 16,
        "reverse_tile_order": true
    });
    let b = s.rpc(
        json!(202),
        "tools/call",
        json!({"name": "compute_texture_ops__bake_material_report", "arguments": bake_args}),
    );
    assert_eq!(b["result"]["isError"], false);
    let report = &b["result"]["structuredContent"]["report"];
    assert_eq!(report["recipe_id"], "stone_joint_v1");
    assert_ne!(report["recipe_digest"], report["payload_digest"]);
    assert_eq!(
        report["export_compatibility"]["unsupported_channels"],
        json!(["height"])
    );
    s.close();

    // CLI smoke test for bake + preset.
    let tmp_bake = std::env::temp_dir().join("dcc_compute_texture_bake_test.json");
    std::fs::write(&tmp_bake, bake_args.to_string()).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_dcc-compute"))
        .args(["texture", "bake"])
        .arg(&tmp_bake)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&tmp_bake);
    assert!(out.status.success());
    let cli_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(cli_json["ok"], true);
    assert_eq!(
        cli_json["report"]["payload_digest"],
        report["payload_digest"]
    );
}

#[cfg(feature = "render")]
#[test]
fn render_schema_and_runtime_agree_at_integer_boundaries() {
    let mut s = Server::new();
    s.init("2025-11-25");
    let list = s.rpc(json!(1), "tools/list", json!({}));
    let name = "compute_render_ops__reproject";
    let schema = &list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == name)
        .unwrap()["inputSchema"];
    let layer = &schema["$defs"]["layer"]["properties"];
    let object = &layer["object_ids"]["items"];
    assert_eq!(object["maximum"], u32::MAX);
    assert_eq!(object["minimum"], 0);
    for window in ["data_window", "display_window"] {
        let items = &layer["color"]["properties"]["metadata"]["properties"][window]["items"];
        assert_eq!(items["minimum"], i32::MIN);
        assert_eq!(items["maximum"], i32::MAX);
    }
    let mut q: Value =
        serde_json::from_str(include_str!("../../../examples/render/reproject.json")).unwrap();
    for (index, id) in [
        json!(0),
        json!(u32::MAX),
        Value::Null,
        json!(-1),
        json!(u64::from(u32::MAX) + 1),
    ]
    .into_iter()
    .enumerate()
    {
        q["previous"]["object_ids"][0] = id.clone();
        q["current"]["object_ids"][0] = id.clone();
        let rpc = s.rpc(
            json!(index + 2),
            "tools/call",
            json!({"name":name,"arguments":q}),
        );
        let actual = &rpc["result"]["structuredContent"];
        assert_eq!(rpc["result"]["isError"], index >= 3);
        assert_eq!(
            actual,
            &dcc_compute_cli::invoke("render", "reproject", q.clone())
        );
        if index < 3 {
            assert_eq!(actual["report"]["object_ids"][0], id);
        }
    }
    s.close();
}
