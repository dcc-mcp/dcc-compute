use dcc_compute_mesh::{
    rig::verify::{verify_skin, Request},
    Unit,
};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/rig/verify-skin.json")).unwrap()
}

#[test]
fn twist_matches_known_positions_and_uses_ids() {
    let mut q = fixture();
    let result = verify_skin(q.clone()).unwrap();
    assert!(result.within_tolerance);
    assert_eq!(result.joint_ids, ["root", "elbow"]);
    assert_eq!(result.residuals[1].vertex_id, "fold");
    assert_eq!(result.residuals[1].predicted_m, [1., 0.1, 0.1]);
    assert!(result.max_m < 1e-14 && result.max_rest_error_m < 1e-14);
    q.posed_joints.reverse();
    q.vertices.reverse();
    q.observed.reverse();
    q.vertices[1].influences.reverse();
    assert_eq!(
        serde_json::to_vec(&result).unwrap(),
        serde_json::to_vec(&verify_skin(q).unwrap()).unwrap()
    );
}

#[test]
fn readback_is_in_metres_and_the_caller_retains_the_bind() {
    let mut q = fixture();
    for p in &mut q.posed_joints {
        p.world = q.joints.iter().find(|j| j.id == p.joint_id).unwrap().bind;
    }
    for v in &mut q.observed {
        v.position = q.vertices.iter().find(|x| x.id == v.id).unwrap().position;
    }
    q.vertices[1].influences[0].weight += 1e-7;
    let report = verify_skin(q.clone()).unwrap();
    assert!(report.within_tolerance);
    assert!((report.max_weight_sum_error - 1e-7).abs() < 1e-15);
    assert!(q.vertices[1].influences[0].weight > 0.5);
    for (unit, expected) in [
        (Unit::Millimeters, 0.002),
        (Unit::Centimeters, 0.02),
        (Unit::Meters, 2.),
    ] {
        let mut edit = q.clone();
        edit.unit = unit;
        edit.observed[2].position[2] += 2.;
        let bad = verify_skin(edit).unwrap();
        assert!(!bad.within_tolerance);
        assert_eq!(bad.outside_tolerance, 1);
        assert_eq!(bad.worst_vertex_id, "fold");
        assert!((bad.p95_m - expected).abs() < 1e-12);
        assert!((bad.rms_m - expected / 3f64.sqrt()).abs() < 1e-12);
    }
}

#[test]
fn percentile_does_not_hide_a_worst_case_and_rest_also_counts() {
    let mut q = fixture();
    while q.vertices.len() < 20 {
        let mut copy = q.vertices[2].clone();
        let mut reading = q.observed[0].clone();
        copy.id = format!("copy-{}", q.vertices.len());
        reading.id = copy.id.clone();
        q.vertices.push(copy);
        q.observed.push(reading);
    }
    q.observed[0].position[0] = 5.;
    let r = verify_skin(q).unwrap();
    assert!(r.p95_m < 1e-14);
    assert_eq!(r.max_m, 0.05);
    assert_eq!(r.outside_tolerance, 1);
    let mut rest = fixture();
    rest.tolerance_m = 1e-8;
    rest.joints[1].bind[0][3] += 0.00005;
    let r = verify_skin(rest).unwrap();
    assert!(r.max_m < 1e-14);
    assert!(r.max_rest_error_m > r.tolerance_m && !r.within_tolerance);
}

#[test]
fn refuses_ambiguous_correspondence_ancestry_and_influence_rows() {
    let reject = |f: fn(&mut Request)| {
        let mut q = fixture();
        f(&mut q);
        assert!(verify_skin(q).is_err());
    };
    reject(|q| q.joints[1].parent = None);
    reject(|q| q.joints[0].parent = Some("elbow".into()));
    reject(|q| q.joints[1].parent = Some("elbow".into()));
    reject(|q| q.joints[1].id = "root".into());
    reject(|q| q.joints[1].inverse_bind[0][3] += 0.1);
    reject(|q| q.posed_joints[0].world[0][0] = -1.);
    reject(|q| q.posed_joints[0].world[0][1] = 0.01);
    reject(|q| q.posed_joints[0].world[2][3] = f64::NAN);
    reject(|q| q.posed_joints[0].joint_id = "root".into());
    reject(|q| q.posed_joints[0].joint_id = "unknown".into());
    reject(|q| q.vertices[0].id = "base".into());
    reject(|q| q.vertices[0].influences.clear());
    reject(|q| q.vertices[1].influences[0].weight = -0.1);
    reject(|q| q.vertices[1].influences[0].weight = 0.51);
    reject(|q| q.vertices[1].influences[0].weight = f64::NAN);
    reject(|q| q.vertices[1].influences[0].joint_id = "missing".into());
    reject(|q| q.vertices[1].influences[0].joint_id = "elbow".into());
    reject(|q| q.observed[0].id = "tip".into());
    reject(|q| q.observed[0].id = "missing".into());
    reject(|q| q.observed[0].position[0] = f64::INFINITY);
    reject(|q| q.observed.clear());
    reject(|q| q.time_s = -0.1);
    reject(|q| q.tolerance_m = f64::NAN);
    reject(|q| q.revision = " ".into());
}
