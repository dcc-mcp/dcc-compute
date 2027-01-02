use dcc_compute_motion::evaluate;
use dcc_compute_motion::retarget::{transfer, Link, Request};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/motion/retarget.json")).unwrap()
}

#[test]
fn renamed_rest_axes_and_different_proportions_match_dense_oracle() {
    let input = fixture();
    let rest = serde_json::to_vec(&input.target.joints).unwrap();
    let report = transfer(input).unwrap();
    assert_eq!(rest, serde_json::to_vec(&report.clip.joints).unwrap());
    assert_eq!(report.unmapped_source, ["digit"]);
    assert_eq!(report.unmapped_target, ["finger"]);
    assert!(report.clip.tracks[1].keys[1].protected);
    for i in 0..=200 {
        let t = f64::from(i) / 200.;
        let theta = t * std::f64::consts::FRAC_PI_2;
        let expected = [2. + 2. * t, theta.cos(), theta.sin()];
        let observed = evaluate(&report.clip, t).unwrap()[2].translation_m;
        for (a, b) in expected.iter().zip(observed) {
            assert!((a - b).abs() < 1e-10);
        }
    }
}

#[test]
fn masked_finger_leaves_existing_body_tracks_byte_exact() {
    let mut input = fixture();
    input.target = transfer(input.clone()).unwrap().clip;
    let untouched = serde_json::to_vec(&input.target.tracks).unwrap();
    for link in &mut input.links {
        link.weight = 0.;
    }
    input.links.push(Link {
        source: "digit".into(),
        target: "finger".into(),
        weight: 0.5,
    });
    let mut curl = input.source.tracks[1].clone();
    curl.joint_id = "digit".into();
    curl.id = "curl".into();
    input.source.tracks.push(curl);
    let result = transfer(input).unwrap();
    assert_eq!(
        untouched,
        serde_json::to_vec(&result.clip.tracks[..2]).unwrap()
    );
    let q = &result.clip.tracks[2].keys[1].value;
    assert!((q[3] - (std::f64::consts::PI / 8.).cos()).abs() < 1e-10);
    assert_eq!(result.clip.tracks[2].joint_id, "finger");
}

#[test]
fn sign_equivalent_quaternions_and_zero_root_scale() {
    let mut request = fixture();
    request.root_translation_scale = 0.;
    let base = transfer(request.clone()).unwrap();
    for key in &mut request.source.tracks[1].keys {
        for value in &mut key.value {
            *value = -*value;
        }
    }
    let flipped = transfer(request).unwrap();
    for t in [0., 0.3, 0.85, 1.] {
        let a = evaluate(&base.clip, t).unwrap();
        let b = evaluate(&flipped.clip, t).unwrap();
        assert_eq!(a[0].translation_m, [0.; 3]);
        assert_eq!(a[2].translation_m, b[2].translation_m);
    }
}

#[test]
fn invalid_hierarchy_unknown_links_and_inconsistent_binds_are_rejected() {
    let mut r = fixture();
    r.target.joints[1].parent = None;
    assert!(transfer(r).is_err());
    let mut r = fixture();
    r.links[1].target = "missing".into();
    assert!(transfer(r).is_err());
    let mut r = fixture();
    r.target.joints[1].inverse_bind = Some([[0.; 4]; 4]);
    assert!(transfer(r).is_err());
    let mut r = fixture();
    r.links[1].weight = 1.1;
    assert!(transfer(r).is_err());
}

#[test]
fn explicit_axis_changes_rotate_root_translation_and_reject_a_false_up_axis() {
    let mut r = fixture();
    r.source.tracks[0].keys[1].value = vec![0., 1., 0.];
    r.target_up = "z".into();
    assert!(transfer(r.clone()).is_err());
    let q = std::f64::consts::FRAC_1_SQRT_2;
    r.source_to_target_xyzw = [q, 0., 0., q];
    let output = transfer(r).unwrap();
    let pose = evaluate(&output.clip, 1.).unwrap();
    assert!((pose[0].translation_m[2] - 2.).abs() < 1e-12);
}

#[test]
fn child_translation_uses_parent_basis_and_length_ratio() {
    let mut r = fixture();
    let mut translation = r.source.tracks[0].clone();
    translation.id = "offset".into();
    translation.joint_id = "wrist".into();
    translation.keys[0].value = vec![1., 0., 0.];
    translation.keys[1].value = vec![1., 0.25, 0.];
    r.source.tracks.push(translation);
    let output = transfer(r).unwrap();
    let pose = evaluate(&output.clip, 1.).unwrap();
    assert!((pose[1].translation_m[0] - 4.).abs() < 1e-10);
    assert!((pose[1].translation_m[1] - 0.5).abs() < 1e-10);
}

#[test]
fn protected_target_and_duplicate_mapping_cannot_be_overwritten() {
    let mut r = fixture();
    r.target = transfer(r.clone()).unwrap().clip;
    assert!(transfer(r).is_err());
    let mut r = fixture();
    r.links.push(r.links[0].clone());
    assert!(transfer(r).is_err());
}
