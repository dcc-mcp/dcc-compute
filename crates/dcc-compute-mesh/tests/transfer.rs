use dcc_compute_mesh::transfer::{transfer, Request};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/mesh/transfer.json")).unwrap()
}

fn srgb8(v: f64) -> u8 {
    let s = if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    };
    (255. * s).round() as u8
}

#[test]
fn midpoint_is_linear_and_material_multiplication_is_separate() {
    let q = fixture();
    let r = transfer(q.clone()).unwrap();
    assert_eq!(r.proposed, 3);
    let sample = r.rows[0].proposal.as_ref().unwrap();
    assert_eq!(r.rows[0].hit.material_id.as_deref(), Some("paint"));
    assert_eq!(r.rows[0].hit.chart_id.as_deref(), Some("uv-left"));
    assert_eq!(sample.uv, Some([0.25, 0.]));
    let c = sample.linear_base_color.unwrap();
    assert_eq!(c, [0.5; 3]);
    assert_eq!(c.map(srgb8), [188; 3]);
    assert_eq!(srgb8(c[0] * 0.5), 137);
    assert!((((128_f64 / 255. + 0.055) / 1.055).powf(2.4) - 0.21586).abs() < 1e-6);
    assert_eq!(
        r.rows[1].proposal.as_ref().unwrap().linear_base_color,
        Some([1., 0., 0.])
    );
    let skin = sample.influences.as_ref().unwrap();
    assert_eq!((&*skin[0].joint_id, skin[0].weight), ("hip", 0.5));
    assert_eq!((&*skin[1].joint_id, skin[1].weight), ("tip", 0.5));
    let painted = r.rows[2].proposal.as_ref().unwrap();
    assert_eq!(painted.linear_base_color, Some([0.5, 0.25, 0.25]));
    assert_eq!(
        painted
            .influences
            .as_ref()
            .unwrap()
            .iter()
            .map(|w| w.weight)
            .sum::<f64>(),
        1.
    );
    assert_eq!(
        serde_json::to_vec(&r).unwrap(),
        serde_json::to_vec(&transfer(q).unwrap()).unwrap()
    );
}

#[test]
fn ties_locks_and_missing_attributes_leave_no_partial_proposals() {
    let mut q = fixture();
    let r = transfer(q.clone()).unwrap();
    for (row, state) in
        r.rows[3..]
            .iter()
            .zip(["ambiguous", "unmapped", "protected", "missing_channel"])
    {
        assert_eq!(row.status, state);
        assert!(row.proposal.is_none() && row.hit.interpolated_uv.is_none());
    }
    q.channels.skin.as_mut().unwrap().max_influences = 1;
    let r = transfer(q.clone()).unwrap();
    assert_eq!(r.rows[0].status, "influence_limit");
    assert!(r.rows[0].proposal.is_none());
    assert_eq!(r.rows[1].status, "proposed");
    q.channels.skin = None;
    q.faces[0].influences = None;
    q.channels.uv_set_id = None;
    let r = transfer(q).unwrap();
    assert_eq!(
        serde_json::to_value(&r.channels).unwrap(),
        serde_json::json!({"base_color_id":"paint-linear"})
    );
    let row = r.rows[0].proposal.as_ref().unwrap();
    assert!(row.influences.is_none() && row.uv.is_none());
    assert_eq!(row.linear_base_color.unwrap(), [0.5; 3]);
}

#[test]
fn invalid_layers_and_unknown_or_duplicate_ids_fail_before_transfer() {
    #[track_caller]
    fn reject(f: fn(&mut Request)) {
        let mut q = fixture();
        f(&mut q);
        assert!(transfer(q).is_err());
    }
    reject(|r| r.protected_query_ids.push("unknown-id".into()));
    reject(|r| r.protected_query_ids.push("manual".into()));
    reject(|r| r.queries[1].id = "mid".into());
    reject(|r| r.faces[0].linear_base_color.as_mut().unwrap()[0][1] = f64::NAN);
    reject(|r| r.faces[0].linear_base_color.as_mut().unwrap()[0][1] = 1.01);
    reject(|r| r.faces[0].source.material_id = None);
    reject(|r| r.channels.base_color_id = None);
    reject(|r| r.channels.skin.as_mut().unwrap().joint_ids[0] = "tip".into());
    reject(|r| r.channels.skin.as_mut().unwrap().skeleton_id = String::new());
    reject(|r| r.faces[0].influences.as_mut().unwrap()[1][0].joint_id = "elsewhere".into());
    reject(|r| r.faces[0].influences.as_mut().unwrap()[0][0].weight = 0.95);
    reject(|r| r.channels.skin = None);
    reject(|r| r.faces[1] = r.faces[0].clone());
}

#[test]
fn optional_search_fields_round_trip_without_untyped_nulls() {
    let mut q = fixture();
    q.faces[0].source.normal = None;
    q.queries[0].max_distance_m = None;
    let omitted = serde_json::to_value(&q).unwrap();
    assert!(omitted["faces"][0]["source"].get("normal").is_none());
    assert!(omitted["queries"][0].get("max_distance_m").is_none());
    let mut decoded: Request = serde_json::from_value(omitted).unwrap();
    assert_eq!(decoded.faces[0].source.normal, None);
    assert_eq!(decoded.queries[0].max_distance_m, None);

    decoded.faces[0].source.normal = Some([0., 0., 1.]);
    decoded.queries[0].max_distance_m = Some(0.);
    let supplied = serde_json::to_value(&decoded).unwrap();
    assert_eq!(
        supplied["faces"][0]["source"]["normal"],
        serde_json::json!([0., 0., 1.])
    );
    assert_eq!(supplied["queries"][0]["max_distance_m"], 0.);
    let again: Request = serde_json::from_value(supplied).unwrap();
    assert_eq!(again.faces[0].source.normal, Some([0., 0., 1.]));
    assert_eq!(again.queries[0].max_distance_m, Some(0.));
}
