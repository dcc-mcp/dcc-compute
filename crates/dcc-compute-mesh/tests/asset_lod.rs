use dcc_compute_mesh::decimate::{decimate, Request};
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/mesh/decimate-attributes.json"
    ))
    .unwrap()
}

fn run(input: &Value) -> Result<Value, String> {
    let request: Request = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
    serde_json::to_value(decimate(request)?).map_err(|e| e.to_string())
}

#[test]
fn preserves_resources_and_corner_domains_in_both_profiles() {
    for mode in ["both", "skin", "surface"] {
        let mut q = fixture();
        if mode != "both" {
            q["attributes"]
                .as_object_mut()
                .unwrap()
                .remove(if mode == "skin" { "surface" } else { "skin" });
        }
        let original = q.clone();
        let result = run(&q).unwrap();
        assert_eq!(q, original);
        assert_eq!(result, run(&q).unwrap());
        assert_eq!(result["after"]["faces"], 16);
        assert_eq!(result["stop_reason"], "target_reached");
        let fields = &result["attributes"]["fields"];
        let metrics = &result["attributes"]["quality"];
        assert!(metrics["rest"]["max_m"].as_f64().unwrap() < 1e-8);
        if mode != "skin" {
            let surface = &fields["surface"];
            assert_eq!(surface["textures"], q["attributes"]["surface"]["textures"]);
            assert_eq!(surface["sets"], q["attributes"]["surface"]["sets"]);
            assert_eq!(surface["faces"].as_object().unwrap().len(), 16);
            assert!(metrics["max_density_change"].as_f64().unwrap() < 1e-8);
            for face in result["object"]["faces"].as_array().unwrap() {
                let id = face["id"].as_str().unwrap();
                assert_eq!(result["face_materials"][id], "plate");
                let row = &surface["faces"][id];
                assert_eq!(row["charts"], json!(["main", "light"]));
                for (corner, idx) in row["corners"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(face["vertices"].as_array().unwrap())
                {
                    let point =
                        &result["object"]["vertices"][idx.as_u64().unwrap() as usize]["position"];
                    for axis in 0..2 {
                        let uv = point[axis].as_f64().unwrap() / 0.75 + 0.5;
                        assert!((corner["uv"][0][axis].as_f64().unwrap() - uv).abs() < 1e-9);
                        assert!(
                            (corner["uv"][1][axis].as_f64().unwrap() - (uv * 0.75 + 0.125)).abs()
                                < 1e-9
                        );
                    }
                    assert_eq!(corner["normal"], json!([0., 0., 1.]));
                    assert_eq!(corner["tangent"], json!([1., 0., 0., 1.]));
                }
            }
        }
        if mode != "surface" {
            let skin = &fields["skin"];
            for key in ["joints", "poses", "clips", "locked_vertices"] {
                let authored: Value =
                    serde_json::to_value(serde_json::from_value::<Request>(q.clone()).unwrap())
                        .unwrap();
                assert_eq!(skin[key], authored["attributes"]["skin"][key]);
            }
            assert_eq!(result["vertex_map"]["v5"], "v5");
            assert_eq!(skin["weights"]["v5"], json!([0.75, 0.25]));
            assert_eq!(skin["weights"].as_object().unwrap().len(), 15);
            for row in skin["weights"].as_object().unwrap().values() {
                let w: Vec<f64> = serde_json::from_value(row.clone()).unwrap();
                assert_eq!(w.len(), 2);
                assert!(w.iter().all(|&a| a >= 0.) && (w.iter().sum::<f64>() - 1.).abs() < 1e-12);
            }
            let poses = metrics["poses"].as_array().unwrap();
            assert_eq!(poses.len(), 2);
            assert_eq!(poses[1]["id"], "twist");
            assert_eq!(poses[1]["objective"], false);
            for p in poses {
                assert!(p["deviation"]["max_m"].as_f64().unwrap() <= 0.06);
            }
        }
    }
}

#[test]
fn discontinuous_uv_charts_and_locked_weights_are_hard_constraints() {
    let mut q = fixture();
    for (i, f) in q["attributes"]["surface"]["faces"]
        .as_object_mut()
        .unwrap()
        .values_mut()
        .enumerate()
    {
        f["charts"][0] = json!(format!("island-{i}"));
    }
    let result = run(&q).unwrap();
    assert_eq!(result["after"]["faces"], 18);
    assert_eq!(result["locked_vertices"].as_array().unwrap().len(), 16);
    assert_eq!(result["stop_reason"], "topology_or_protection");
    let mut q = fixture();
    q["attributes"]["skin"]["locked_vertices"] = json!(["v5", "v6", "v9", "v10"]);
    assert_eq!(run(&q).unwrap()["after"]["faces"], 18);
}

#[test]
fn invalid_or_unknown_domains_refuse_instead_of_stripping_data() {
    for (key, value) in [
        ("/attributes/skin/weights/v5", json!([-0.25, 1.25])),
        ("/attributes/skin/weights/v5", json!([0.1, 0.5])),
        ("/attributes/skin/poses/0/joint_world", json!([])),
        ("/attributes/skin/joints/1/inverse_bind/0/3", json!(0.25)),
        ("/attributes/skin/joints/1/parent", json!("tip")),
        ("/attributes/skin/locked_vertices", json!(["absent"])),
        ("/attributes/surface/faces/t0/corners/0/uv", json!([])),
        (
            "/attributes/surface/faces/t0/corners/0/tangent",
            json!([1, 0, 0, 0]),
        ),
        (
            "/attributes/surface/textures/plate/0/sha256",
            json!("unknown"),
        ),
        ("/attributes/surface/textures/plate/0/uv_set", json!("UV2")),
        ("/attributes/surface/faces/t0/corners/1/uv/0", json!([0, 0])),
        ("/max_deviation_m", Value::Null),
        ("/attributes", json!({})),
    ] {
        let mut q = fixture();
        *q.pointer_mut(key).unwrap() = value;
        assert!(run(&q).is_err(), "{key}")
    }
    let mut q = fixture();
    q["attributes"]["morph"] = json!({});
    assert!(run(&q).is_err());
}

#[test]
fn strict_holdout_budget_stops_before_losing_skin_motion() {
    let mut q = fixture();
    let skin = &mut q["attributes"]["skin"];
    skin["max_deviation_m"] = json!(1e-10);
    skin["weights"]["v6"] = json!([0., 1.]);
    skin["weights"]["v9"] = json!([0.92, 0.08]);
    skin["weights"]["v10"] = json!([0.6, 0.4]);
    skin["poses"][0]["joint_world"][1] = skin["joints"][1]["bind"].clone();
    let r = run(&q).unwrap();
    assert_eq!(r["after"]["faces"], 18);
    assert_eq!(r["stop_reason"], "pose_error_limit");
}

#[test]
fn affine_uv_on_a_rectangular_panel_survives_edge_direction_changes() {
    let mut q = fixture();
    q["attributes"].as_object_mut().unwrap().remove("skin");
    for point in q["object"]["vertices"].as_array_mut().unwrap() {
        point["position"][0] = json!(point["position"][0].as_f64().unwrap() * 2.);
    }
    let result = run(&q).unwrap();
    assert_eq!(result["after"]["faces"], 16);
    assert!(
        result["attributes"]["quality"]["max_density_change"]
            .as_f64()
            .unwrap()
            < 1e-9
    );
}
