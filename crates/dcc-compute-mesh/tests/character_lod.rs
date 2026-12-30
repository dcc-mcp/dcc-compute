use dcc_compute_mesh::decimate::{decimate, Request};
use serde_json::{json, Value};

fn panels() -> Value {
    let mut q: Value =
        serde_json::from_str(include_str!("../../../examples/mesh/decimate.json")).unwrap();
    q["protected_edges"] = json!([]);
    q["target_faces"] = json!(54);
    q["max_collapses"] = json!(12);
    let source = q["object"].clone();
    for face in q["object"]["faces"].as_array_mut().unwrap() {
        face["component_id"] = json!("panel");
    }
    for mut v in source["vertices"].as_array().unwrap().clone() {
        v["id"] = json!(format!("b-{}", v["id"].as_str().unwrap()));
        v["position"][0] = json!(v["position"][0].as_f64().unwrap() + 10.);
        q["object"]["vertices"].as_array_mut().unwrap().push(v);
    }
    for mut f in source["faces"].as_array().unwrap().clone() {
        f["id"] = json!(format!("b-{}", f["id"].as_str().unwrap()));
        f["component_id"] = json!("detail");
        for i in f["vertices"].as_array_mut().unwrap() {
            *i = json!(i.as_u64().unwrap() + 25);
        }
        q["object"]["faces"].as_array_mut().unwrap().push(f);
    }
    q["character"] = json!({"parts":{"detail":{"role":"eye"},"panel":{"role":"body"}}});
    q
}

fn run(q: Value) -> Result<Value, String> {
    let request: Request = serde_json::from_value(q).map_err(|e| e.to_string())?;
    Ok(serde_json::to_value(decimate(request)?).unwrap())
}

#[test]
fn region_goals_conserve_the_global_budget_and_preserve_identity() {
    let q = panels();
    let r = run(q.clone()).unwrap();
    assert_eq!(r, run(q).unwrap());
    assert_eq!(r["after"]["faces"], 54);
    let a = &r["allocation"]["parts"];
    assert_eq!(a["detail"]["target_faces"], 32);
    assert_eq!(a["detail"]["actual_faces"], 32);
    assert_eq!(a["panel"]["actual_faces"], 22);
}

#[test]
fn invalid_role_unknown_component_and_impossible_minima_are_rejected() {
    for policy in [
        json!({"parts":{"detail":{"role":"magic"}}}),
        json!({"parts":{"absent":{"role":"face"}}}),
        json!({"parts":{"panel":{"min_faces":33}}}),
        json!({"parts":{"panel":{"min_faces":32},"detail":{"min_faces":32}}}),
        json!({"parts":{"panel":{"importance":-1.0}}}),
    ] {
        let mut q = panels();
        q["character"] = policy;
        assert!(run(q).is_err());
    }
}

#[test]
fn locked_regions_lend_soft_budget_without_violating_hard_floors() {
    let mut q = panels();
    let protected: Vec<_> = q["object"]["faces"]
        .as_array()
        .unwrap()
        .iter()
        .take(32)
        .map(|f| {
            let v = &f["vertices"];
            json!([format!("v{}", v[0]), format!("v{}", v[1])])
        })
        .collect();
    q["protected_edges"] = json!(protected);
    q["character"]["parts"]["detail"]["min_faces"] = json!(26);
    let r = run(q).unwrap();
    assert_eq!(r["allocation"]["parts"]["detail"]["actual_faces"], 26);
    assert_eq!(r["allocation"]["parts"]["panel"]["actual_faces"], 32);
    assert_eq!(r["after"]["faces"], 58);
    assert_eq!(r["stop_reason"], "region_floor");
}

fn asset() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/mesh/decimate-attributes.json"
    ))
    .unwrap()
}

#[test]
fn paired_seams_transfer_both_charts_without_blending_them() {
    let mut q = asset();
    q["character"] = json!({"simplify_seams":true});
    q["attributes"].as_object_mut().unwrap().remove("skin");
    // Split the first UV set down the second column. Only the interior
    // vertical edge is eligible. The other column is explicitly protected.
    q["protected_edges"] = json!([["v6", "v10"]]);
    for face in q["object"]["faces"].as_array().unwrap().clone() {
        if face["vertices"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_u64().unwrap() % 4 == 0)
        {
            let id = face["id"].as_str().unwrap();
            let record = &mut q["attributes"]["surface"]["faces"][id];
            record["charts"][0] = json!("left");
            for c in record["corners"].as_array_mut().unwrap() {
                c["uv"][0][0] = json!(c["uv"][0][0].as_f64().unwrap() + 2.);
            }
        }
    }
    let mut locked = q.clone();
    locked["character"]["simplify_seams"] = json!(false);
    assert_eq!(run(locked).unwrap()["after"]["faces"], 18);
    let out = run(q.clone()).unwrap();
    assert_eq!(out["after"]["faces"], 16);
    let mut left = false;
    let mut right = false;
    for f in out["object"]["faces"].as_array().unwrap() {
        let id = f["id"].as_str().unwrap();
        let surface = &out["attributes"]["fields"]["surface"]["faces"][id];
        let offset = if surface["charts"][0] == "left" {
            left = true;
            2.
        } else {
            right = true;
            0.
        };
        for (idx, c) in f["vertices"]
            .as_array()
            .unwrap()
            .iter()
            .zip(surface["corners"].as_array().unwrap())
        {
            let v = &out["object"]["vertices"][idx.as_u64().unwrap() as usize];
            let u = v["position"][0].as_f64().unwrap() / 0.75 + 0.5 + offset;
            assert!((u - c["uv"][0][0].as_f64().unwrap()).abs() < 1e-9);
        }
    }
    assert!(left && right);
    q["attributes"]["surface"]["faces"]["t0"]["charts"][0] = json!("third");
    assert_eq!(run(q).unwrap()["after"]["faces"], 18);
}

#[test]
fn validation_only_poses_do_not_vote_for_regional_budgets() {
    let mut q = asset();
    q["character"] = json!({});
    let skin = &mut q["attributes"]["skin"];
    skin["poses"][0]["joint_world"][1] = skin["joints"][1]["bind"].clone();
    let a = run(q.clone()).unwrap();
    let part = |r: &Value| {
        r["allocation"]["parts"]["hinge"]["mean_peak_strain"]
            .as_f64()
            .unwrap()
    };
    assert!(part(&a) < 1e-12);
    assert_eq!(
        a["attributes"]["quality"]["poses"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    q["attributes"]["skin"]["poses"][1]["objective"] = json!(true);
    let b = run(q.clone()).unwrap();
    assert!(part(&b) > 1e-5);
    assert!(b["collapses"][0]["attribute_cost_m2"].as_f64().unwrap() > 0.);
    let pose = q["attributes"]["skin"]["poses"][1].clone();
    let mut copy = pose;
    copy["id"] = json!("copy");
    q["attributes"]["skin"]["poses"]
        .as_array_mut()
        .unwrap()
        .push(copy);
    let c = run(q).unwrap();
    assert_eq!(
        c["attributes"]["quality"]["poses"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(part(&b), part(&c));
}

#[test]
fn isolated_expression_fields_are_checked_and_remapped() {
    let mut q = asset();
    q["attributes"].as_object_mut().unwrap().remove("skin");
    q["character"] = json!({});
    let mut deltas = serde_json::Map::new();
    let mut normals = serde_json::Map::new();
    for i in 0..16 {
        deltas.insert(
            format!("v{i}"),
            json!([0., 0., if i == 0 { 0.01 } else { 0.001 }]),
        );
        normals.insert(format!("v{i}"), json!([0., 0.1, 0.]));
    }
    q["attributes"]["morphs"] = json!([{"id":"lift","component_id":"hinge","offsets_m":deltas,"normal_deltas":normals,"weight":1.,"max_deviation_m":0.03}]);
    let r = run(q.clone()).unwrap();
    assert_eq!(r["after"]["faces"], 16);
    assert_eq!(
        r["attributes"]["fields"]["morphs"][0]["offsets_m"]
            .as_object()
            .unwrap()
            .len(),
        15
    );
    assert_eq!(
        r["attributes"]["fields"]["morphs"][0]["normal_deltas"]
            .as_object()
            .unwrap()
            .len(),
        15
    );
    assert_eq!(
        r["attributes"]["fields"]["morphs"][0]["offsets_m"]["v0"][2],
        0.01
    );
    assert!(
        r["attributes"]["quality"]["morphs"][0]["deviation"]["max_m"]
            .as_f64()
            .unwrap()
            < 0.03
    );
    let mut invalid = q.clone();
    invalid["attributes"]["morphs"][0]["offsets_m"]["missing"] = json!([0., 0., 0.]);
    assert!(run(invalid).is_err());
    q["attributes"]["morphs"][0]["max_deviation_m"] = json!(1e-9);
    for i in [5, 6, 9, 10] {
        q["attributes"]["morphs"][0]["offsets_m"][format!("v{i}")] =
            json!([0., 0., (i as f64) * 0.03]);
    }
    let stopped = run(q).unwrap();
    assert_eq!(stopped["after"]["faces"], 18);
    assert_eq!(stopped["stop_reason"], "morph_error_limit");
    assert_eq!(
        stopped["attributes"]["fields"]["morphs"][0]["offsets_m"]
            .as_object()
            .unwrap()
            .len(),
        16
    );
}

#[test]
fn nearby_separate_layers_are_pinned_only_inside_the_declared_range() {
    let mut q = panels();
    for i in 0..25 {
        let original = q["object"]["vertices"][i]["position"].clone();
        let mut point = original;
        // The fixture is in centimetres, while the distance threshold is in metres.
        point[2] = json!(0.1);
        q["object"]["vertices"][25 + i]["position"] = point;
    }
    q["character"]["layer_distance_m"] = json!(0.0009);
    let far = run(q.clone()).unwrap();
    assert_eq!(far["after"]["faces"], 54);
    assert_eq!(far["allocation"]["layer_vertices"], 0);
    q["character"]["layer_distance_m"] = json!(0.0011);
    let near = run(q.clone()).unwrap();
    assert_eq!(near["allocation"]["layer_vertices"], 50);
    assert_eq!(near["after"]["faces"], 64);
    q["character"]["layer_distance_m"] = json!(-1.);
    assert!(run(q).is_err());
}
