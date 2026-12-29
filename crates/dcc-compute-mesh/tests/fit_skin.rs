use dcc_compute_mesh::{
    rig::fit::{fit_skin, Request},
    Unit,
};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/rig/fit-skin.json")).unwrap()
}

fn translation(target: f64) -> Request {
    let mut r = fixture();
    r.unit = Unit::Meters;
    r.regularization_m = 0.5;
    r.vertices.retain(|v| v.id == "fold");
    r.vertices[0].position = [0.; 3];
    r.locked_vertex_ids.clear();
    r.joints[1].bind = r.joints[0].bind;
    r.joints[1].inverse_bind = r.joints[0].inverse_bind;
    let f = &mut r.training[0];
    f.posed_joints[0].world = r.joints[1].bind;
    f.posed_joints[0].world[0][3] = 1.;
    f.observed.retain(|v| v.id == "fold");
    f.observed[0].position = [target, 0., 0.];
    r
}

#[test]
fn analytic_solution_reaches_interior_and_both_simplex_faces() {
    for (target, expected) in [(0.2, 0.3), (-0.5, 0.), (2., 1.)] {
        let fit = fit_skin(translation(target)).unwrap();
        assert_eq!(fit.unresolved, 0);
        let row = &fit.rows[0];
        let proposal = row.proposal.as_ref().unwrap();
        assert!((proposal[1].weight - expected).abs() < 1e-13);
        assert!((proposal[0].weight + proposal[1].weight - 1.).abs() < 1e-13);
        assert!(row.gap_m2.unwrap() < 1e-13);
        assert!(fit.fitted.rms_m < fit.original.rms_m);
    }
}

#[test]
fn frame_order_locks_and_duplicate_observations() {
    let mut q = fixture();
    let mut extra = q.training[0].clone();
    extra.pose_id = "second".into();
    extra.time_s = 0.75;
    q.training.push(extra);
    let fit = fit_skin(q.clone()).unwrap();
    assert_eq!(fit.locked, 1);
    assert!(fit.rows[0].proposal.is_none());
    assert_eq!(fit.rows[0].status, "locked");
    assert!(fit.fitted.max_m < fit.original.max_m);
    q.vertices.reverse();
    q.training.reverse();
    for p in &mut q.training {
        p.observed.reverse();
        p.posed_joints.reverse();
    }
    assert_eq!(
        serde_json::to_vec(&fit).unwrap(),
        serde_json::to_vec(&fit_skin(q.clone()).unwrap()).unwrap()
    );
    q.training[0].observed[1].id = q.training[0].observed[0].id.clone();
    assert!(fit_skin(q).is_err());
}

#[test]
fn rigidly_equivalent_joints_keep_the_prior() {
    let mut q = translation(2.);
    q.training[0].posed_joints[0].world[0][3] = 0.;
    let r = fit_skin(q).unwrap();
    assert_eq!(r.fitted.rms_m, r.original.rms_m);
    assert_eq!(r.rows[0].proposal.as_ref().unwrap()[0].weight, 0.5);
}

#[test]
fn invalid_or_unbounded_optimization_requests_are_refused() {
    #[track_caller]
    fn reject(f: fn(&mut Request)) {
        let mut q = fixture();
        f(&mut q);
        assert!(fit_skin(q).is_err());
    }
    reject(|q| q.regularization_m = 0.);
    reject(|q| q.regularization_m = f64::INFINITY);
    reject(|q| q.gap_tolerance_m2 = f64::NAN);
    reject(|q| q.training.clear());
    reject(|q| q.training.push(q.training[0].clone()));
    reject(|q| {
        q.training[0].observed.pop();
    });
    reject(|q| q.training[0].time_s = -1.);
    reject(|q| q.training[0].posed_joints[0].world[1][2] = 0.);
    reject(|q| q.joints[1].parent = None);
    reject(|q| q.locked_vertex_ids.push("typo".into()));
    reject(|q| q.locked_vertex_ids.push("base".into()));
    reject(|q| q.vertices[0].influences.clear());
    reject(|q| q.vertices[0].influences[0].weight = -0.2);
    reject(|q| q.vertices[0].influences[0].joint_id = "unknown".into());
    reject(|q| q.vertices[0].id = "base".into());
    reject(|q| q.vertices = vec![q.vertices[0].clone(); 8193]);
}

#[test]
fn all_eight_named_influences_can_participate_without_adding_joints() {
    let mut q = translation(0.6);
    for i in 2..8 {
        let mut joint = q.joints[1].clone();
        joint.id = format!("joint-{i}");
        let mut new_pose = q.training[0].posed_joints[0].clone();
        new_pose.joint_id = joint.id.clone();
        new_pose.world[0][3] = (i % 2) as f64;
        q.joints.push(joint);
        q.training[0].posed_joints.push(new_pose);
    }
    q.vertices[0].influences = q
        .joints
        .iter()
        .map(|j| dcc_compute_mesh::skinning::Influence {
            joint_id: j.id.clone(),
            weight: 0.125,
        })
        .collect();
    let report = fit_skin(q.clone()).unwrap();
    let row = report.rows[0].proposal.as_ref().unwrap();
    assert_eq!(row.len(), 8);
    assert!((row.iter().map(|v| v.weight).sum::<f64>() - 1.).abs() < 1e-12);
    // Equal joint transforms and priors in each group imply equal optima.
    for (i, w) in row.iter().enumerate() {
        assert!(w.weight > 0.);
        assert!((row[i % 2].weight - w.weight).abs() < 1e-12);
    }
    assert!(report.fitted.rms_m < report.original.rms_m);
    q.vertices = vec![q.vertices[0].clone(); 500];
    assert!(fit_skin(q).unwrap_err().contains("work budget"));
}

#[test]
fn withheld_proposal_keeps_input_errors_when_roundoff_exceeds_budget() {
    let mut q = translation(0.2);
    q.gap_tolerance_m2 = 1e-20;
    // At least one of these non-binary optima has a measurable numerical gap.
    let mut unresolved = 0;
    for n in 1..=97 {
        q.training[0].observed[0].position[0] = n as f64 / 101.;
        let report = fit_skin(q.clone()).unwrap();
        let row = &report.rows[0];
        if row.gap_m2.unwrap() > q.gap_tolerance_m2 {
            unresolved += 1;
            assert_eq!(report.unresolved, 1);
            assert_eq!(row.status, "unresolved");
            assert!(row.proposal.is_none());
            assert_eq!(report.original.rms_m, report.fitted.rms_m);
        } else {
            assert!(row.proposal.is_some());
        }
    }
    assert!(unresolved > 0);
}
