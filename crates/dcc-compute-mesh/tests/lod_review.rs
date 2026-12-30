use dcc_compute_mesh::decimate::{decimate, Request};
use serde_json::{json, Value};

fn input() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/mesh/decimate-attributes.json"
    ))
    .unwrap()
}
fn run(q: Value) -> Result<Value, String> {
    let r: Request = serde_json::from_value(q).map_err(|e| e.to_string())?;
    Ok(serde_json::to_value(decimate(r)?).unwrap())
}

#[test]
fn adaptive_sampling_resolves_a_short_interior_peak_and_audits_all_times() {
    let mut q = input();
    let skin = &mut q["attributes"]["skin"];
    let mut p = skin["poses"][0].clone();
    p["joint_world"][1] = skin["joints"][1]["bind"].clone();
    let mut poses = Vec::new();
    for i in 0..9 {
        p["id"] = json!(format!("p{i}"));
        p["time_s"] = json!(i as f64 / 8.);
        // Keep the ramp's poses distinct so four solver slots cannot fit the peak.
        p["joint_world"][1][2][3] = json!(0.0005 * i as f64 + if i == 3 { 0.04 } else { 0. });
        poses.push(p.clone());
    }
    skin["poses"] = json!(poses);
    q["review"] = json!({"sampling":{"max_poses":4,"tolerance_m":0.002}});
    let out = run(q.clone()).unwrap();
    let r = &out["review"];
    assert_eq!(r["frames"].as_array().unwrap().len(), 9);
    assert!(r["selected"].as_array().unwrap().contains(&json!("p3")));
    assert!(r["selected"].as_array().unwrap().len() <= 4);
    assert_eq!(r["accepted"], false);
    assert!(r["failures"]
        .as_array()
        .unwrap()
        .contains(&json!("sampling_limit")));
    q["review"]["sampling"]["max_poses"] = json!(6);
    assert_eq!(run(q.clone()).unwrap()["review"]["accepted"], true);
    q["attributes"]["skin"]["poses"][2]["time_s"] = json!(0.125);
    assert!(run(q).is_err());
}

#[test]
fn shared_endpoints_leave_room_for_a_distinct_middle_pose() {
    let mut q = input();
    let skin = &mut q["attributes"]["skin"];
    let mut frames = Vec::new();
    for k in 0..7 {
        let clip = format!("repeat{k}");
        skin["clips"][&clip] = skin["clips"]["fold"].clone();
        for i in 0..3 {
            let mut frame = skin["poses"][0].clone();
            frame["id"] = json!(format!("{clip}-{i}"));
            frame["clip"] = json!(clip);
            frame["time_s"] = json!(i);
            if i == 1 {
                for joint in frame["joint_world"].as_array_mut().unwrap() {
                    joint[2][3] = json!(joint[2][3].as_f64().unwrap() + 0.04);
                }
            }
            frames.push(frame);
        }
    }
    skin["poses"] = json!(frames);
    q["review"] = json!({"sampling":{"max_poses":2,"tolerance_m":0.001}});
    let out = run(q.clone()).unwrap();
    assert_eq!(out["review"]["selected"], json!(["repeat0-0", "repeat0-1"]));
    assert_eq!(out["review"]["frames"].as_array().unwrap().len(), 21);
    assert_eq!(out["review"]["residual_m"], 0.);
    assert_eq!(out["review"]["accepted"], true);
    q["review"]["sampling"]["max_poses"] = json!(1);
    assert_eq!(run(q.clone()).unwrap()["review"]["accepted"], false);
    // A validation frame keeps its own identity even at a repeated transform.
    q["attributes"]["skin"]["poses"][2]["objective"] = json!(false);
    assert!(run(q).is_err());
}

#[test]
fn invalid_signals_and_missed_geometry_targets_fail_closed() {
    let mut q = input();
    q["review"] = json!({"max_mask_error":0.01,"max_uv_p95_texels":1.0});
    let r = run(q.clone()).unwrap();
    assert_eq!(r["review"]["accepted"], true);
    q["target_faces"] = json!(10);
    assert_eq!(run(q.clone()).unwrap()["review"]["accepted"], false);
    q["review"]["signals"] = json!({"plate":{"width":2,"height":2,"rgb":[3,0,0]}});
    assert!(run(q).is_err());
}

#[test]
fn texture_signal_drives_cost_and_color_audit() {
    let mut q = input();
    q["review"] = json!({"texture_weight_m":0.002,"signals":{"plate":{"width":2,"height":2,"rgb":[0,0,0,255,0,0,0,255,0,255,255,0]}},"max_color_p95":0.01});
    let r = run(q.clone()).unwrap();
    assert_eq!(r["review"]["accepted"], true);
    assert!(r["review"]["color_p95"].as_f64().unwrap() < 0.01);
    assert!(r["collapses"][0]["texture_cost_m2"].as_f64().unwrap() > 0.);
    q["review"]["signals"]["plate"]["height"] = json!(5);
    assert!(run(q).is_err());
}

#[test]
fn repeated_poses_keep_full_audit_and_validation_ids() {
    let mut q = input();
    let mut p = q["attributes"]["skin"]["poses"][0].clone();
    let mut frames = vec![];
    for i in 0..20 {
        p["id"] = json!(format!("k{i}"));
        p["time_s"] = json!(i as f64 / 24.);
        p["objective"] = json!(i != 10);
        frames.push(p.clone());
    }
    q["attributes"]["skin"]["poses"] = json!(frames);
    q["review"] = json!({"sampling":{"max_poses":4,"tolerance_m":1e-8}});
    let r = run(q.clone()).unwrap();
    assert_eq!(r["review"]["selected"], json!(["k0", "k10"]));
    assert_eq!(r["review"]["frames"].as_array().unwrap().len(), 20);
    assert_eq!(
        r["attributes"]["fields"]["skin"]["poses"]
            .as_array()
            .unwrap()
            .len(),
        20
    );
    assert_eq!(r["review"]["accepted"], true);
    q["attributes"]["skin"]["poses"][7]["joint_world"][0][0][0] = json!(2.);
    assert!(run(q).is_err());
}

#[test]
fn export_precision_checks_input_before_remapping() {
    let mut q = input();
    q["attributes"]["skin"]["export_weight_floor"] = json!(0.001);
    let r = run(q.clone()).unwrap();
    assert_eq!(r["stop_reason"], "target_reached");
    q["attributes"]["skin"]["weights"]["v5"] = json!([0.0002, 0.9998]);
    assert!(run(q).is_err());
}

#[test]
fn retry_never_waives_a_failed_threshold() {
    let mut q = input();
    q["review"] = json!({"retry":true,"max_uv_p95_texels":0.,"signals":{"plate":{"width":2,"height":2,"rgb":[0,50,40,255,0,1,0,255,0,255,255,0]}}});
    q["attributes"]["surface"]["max_density_change"] = json!(2.);
    for f in q["attributes"]["surface"]["faces"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        for c in f["corners"].as_array_mut().unwrap() {
            let u = c["uv"][0][0].as_f64().unwrap();
            c["uv"][0][0] = json!(u + 0.1 * u * u);
        }
    }
    let r = run(q).unwrap();
    assert_eq!(r["review"]["attempts"], 2);
    assert_eq!(r["review"]["accepted"], false);
    assert!(r["review"]["failures"]
        .as_array()
        .unwrap()
        .contains(&json!("uv_p95")));
}
#[test]
fn influence_floor_is_applied_before_reporting_a_mixed_row() {
    let mut q = input();
    let skin = &mut q["attributes"]["skin"];
    skin["export_weight_floor"] = json!(0.01);
    skin["locked_vertices"] = json!(["v5", "v9"]);
    skin["weights"]["v6"] = json!([0.012, 0.988]);
    skin["weights"]["v10"] = json!([0., 1.]);
    skin["max_deviation_m"] = json!(1.);
    skin["poses"][0]["joint_world"][1] = skin["joints"][1]["bind"].clone();
    skin["poses"][1]["joint_world"][1] = skin["joints"][1]["bind"].clone();
    let r = run(q).unwrap();
    assert_eq!(r["stop_reason"], "target_reached");
    let id = r["collapses"][0]["kept"].as_str().unwrap();
    assert_eq!(
        r["attributes"]["fields"]["skin"]["weights"][id],
        json!([0., 1.])
    );
}

#[test]
fn layered_audit_requires_an_explicit_bound_and_retains_each_time() {
    let mut q = input();
    q["layer_scope"] = json!("islands");
    assert!(run(q.clone()).is_err());
    q["layer_crossing_tolerance_m"] = json!(0.0);
    assert!(run(q.clone()).is_err());
    q["layer_crossing_tolerance_m"] = json!(1e-7);
    q["review"] = json!({"sampling":{"max_poses":2,"tolerance_m":0.1}});
    let pose = q["attributes"]["skin"]["poses"][0].clone();
    let mut poses = Vec::new();
    for i in 0..3 {
        let mut f = pose.clone();
        f["id"] = json!(format!("step{i}"));
        f["time_s"] = json!(i as f64);
        f["joint_world"][1][2][3] = json!(0.001 * i as f64);
        poses.push(f);
    }
    q["attributes"]["skin"]["poses"] = json!(poses);
    for scope in ["measure", "faces", "islands"] {
        q["layer_scope"] = json!(scope);
        let out = run(q.clone()).unwrap();
        assert_eq!(out["layer_audit"]["scope"], scope);
        assert_eq!(out["layer_audit"]["rest"]["new_pairs"], 0);
        let frames = out["review"]["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 3);
        assert!(frames.iter().all(|f| f["layers"]["new_island_pairs"] == 0));
    }
}

#[test]
fn quad_proposals_require_a_continuous_chart_and_material() {
    use dcc_compute_mesh::decimate::quads::pair_quads;
    let mut q: Request = serde_json::from_value(input()).unwrap();
    let allowed = ["plate".into()].into_iter().collect();
    let count = |q: &Request| {
        pair_quads(
            &q.object,
            q.unit,
            &q.face_materials,
            q.attributes.as_ref().unwrap().surface.as_ref(),
            &allowed,
        )
        .unwrap()
        .len()
    };
    assert_eq!(count(&q), 9);
    q.face_materials.insert("t0".into(), "different".into());
    assert_eq!(count(&q), 8);
    q.face_materials.insert("t0".into(), "plate".into());
    q.attributes
        .as_mut()
        .unwrap()
        .surface
        .as_mut()
        .unwrap()
        .faces
        .get_mut("t0")
        .unwrap()
        .charts[0] = "seam".into();
    assert_eq!(count(&q), 8);
}

#[test]
fn topology_guides_are_reported_and_validate_source_edges() {
    let mut q = input();
    q["topology_guides"] = json!({
        "edge_flow_weight": 0.2,
        "joint_loop_weight": 0.5,
        "semantic_lines": [{"vertices":["v0","v1"],"weight":1.0}],
        "joint_loops": [{"vertices":["v1","v2","v6"],"weight":0.5}]
    });
    let r = run(q.clone()).unwrap();
    assert_eq!(r["topology_audit"]["semantic_lines"], 1);
    assert_eq!(r["topology_audit"]["joint_loops"], 1);
    assert_eq!(r["topology_audit"]["authored_edges"], 3);
    q["topology_guides"]["semantic_lines"][0]["vertices"] = json!(["v0", "v15"]);
    assert!(run(q).is_err());
}

#[test]
fn a_regular_panel_only_has_four_irregular_corners() {
    let mut q = input();
    assert!(run(q.clone()).unwrap().get("topology_audit").is_none());
    q["topology_guides"] = json!({
        "singularity_weight": 0.5,
        "global_flow_weight": 0.2,
        "symmetry_weight": 0.1,
        "symmetry_plane": [2,0,0,0]
    });
    let report = run(q.clone()).unwrap();
    assert_eq!(report["topology_audit"]["singularities"], 4);
    assert_eq!(report["topology_audit"]["symmetric_pairs"], 8);
    assert!(
        report["topology_audit"]["global_flow_edges"]
            .as_u64()
            .unwrap()
            > 0
    );
    // Reflect at x = 1/8. One column is fixed and one has no partner.
    q["topology_guides"]["symmetry_plane"] = json!([2, 0, 0, -0.25]);
    assert_eq!(
        run(q.clone()).unwrap()["topology_audit"]["symmetric_pairs"],
        4
    );
    q["topology_guides"]["symmetry_plane"] = json!([0, 0, 0, 0]);
    assert!(run(q).is_err());
}
