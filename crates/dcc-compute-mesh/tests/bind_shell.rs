use dcc_compute_mesh::{
    rig::{bind, shell::bind_shell, Request},
    Unit,
};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/rig/bind-shell.json")).unwrap()
}

#[test]
fn elbow_shell_needs_two_interior_segments() {
    let mut q = fixture();
    assert_eq!(
        bind(q.clone()).unwrap().status,
        "unsupported_nonconvex_or_flat"
    );
    let good = bind_shell(q.clone()).unwrap();
    assert_eq!(
        good.status, "inside_closed_shell",
        "{:?}",
        good.blocking_faces
    );
    assert!(good
        .endpoints
        .iter()
        .all(|j| (j.clearance_m - 0.5).abs() < 1e-12
            && (j.winding.unwrap().abs() - 1.).abs() < 1e-12));
    assert_eq!(good.weights.len(), 12);
    for row in &good.weights {
        for weights in [&row.distance, &row.diffused] {
            assert!(weights.iter().all(|w| w.is_finite() && *w >= 0.));
            assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
    assert_eq!(good.weights[1].diffused, [0., 1., 0.]);
    let repeated = bind_shell(q.clone()).unwrap();
    assert_eq!(
        serde_json::to_vec(&good).unwrap(),
        serde_json::to_vec(&repeated).unwrap()
    );
    // Same three points. The diagonal leaves the material from t=1/6 to 5/6.
    q.joints[2].parent = Some("east".into());
    let bad = bind_shell(q).unwrap();
    assert!(bad.endpoints.iter().all(|v| v.status == "inside"));
    assert!(bad.weights.is_empty());
    assert_eq!(bad.bones[1].status, "surface_contact_or_uncertainty");
    let span = bad.bones[1].interval.unwrap();
    assert!([1. / 6., 5. / 6.]
        .iter()
        .any(|&v| span.t_enter <= v && v <= span.t_exit));
}

#[test]
fn rejects_surface_joints_outside_points_and_grazing() {
    for (x, expected) in [(1., "boundary"), (1.0000005, "boundary"), (1.1, "outside")] {
        let mut q = fixture();
        q.joints[2].position[0] = x;
        let r = bind_shell(q).unwrap();
        assert_eq!(r.endpoints[2].status, expected);
        assert!(r.weights.is_empty());
    }
    let mut q = fixture();
    q.joints[1].position = [1.5, 0.5, 0.];
    q.joints[2].position = [0.5, 1.5, 0.];
    q.joints[2].parent = Some("east".into());
    let r = bind_shell(q).unwrap();
    assert!(r.weights.is_empty() && r.endpoints.iter().all(|j| j.status == "inside"));
}

#[test]
fn closed_convex_weights_match_the_existing_reference() {
    let q: Request = serde_json::from_str(include_str!("../../../examples/rig/bind.json")).unwrap();
    let a = bind(q.clone()).unwrap();
    let b = bind_shell(q).unwrap();
    assert!(!a.weights.is_empty());
    assert_eq!(
        serde_json::to_vec(&a.weights).unwrap(),
        serde_json::to_vec(&b.weights).unwrap()
    );
}

#[test]
fn same_units_winding_and_face_order_retain_eligibility() {
    let mut q = fixture();
    q.object.faces.reverse();
    for f in &mut q.object.faces {
        f.vertices.reverse();
    }
    q.unit = Unit::Centimeters;
    for v in &mut q.object.vertices {
        v.position = v.position.map(|x| x * 100.);
    }
    for j in &mut q.joints {
        j.position = j.position.map(|x| x * 100.);
    }
    let result = bind_shell(q).unwrap();
    assert_eq!(result.status, "inside_closed_shell");
    assert!(result
        .endpoints
        .iter()
        .all(|v| (v.winding.unwrap() + 1.).abs() < 1e-12));
}

#[test]
fn open_intersecting_and_underresolved_inputs_cannot_bind() {
    let mut open = fixture();
    open.object.faces.pop();
    let unsupported = bind_shell(open).unwrap();
    assert_eq!(unsupported.status, "unsupported_open_shell");
    assert!(unsupported.weights.is_empty());
    let mut invalid = fixture();
    invalid.object.vertices[7].position[2] = -1.;
    let unsupported = bind_shell(invalid).unwrap();
    assert!(unsupported.weights.is_empty() && unsupported.blocking_faces.is_some());
    let mut far = fixture();
    for v in &mut far.object.vertices {
        v.position[0] += 1e11;
    }
    let result = bind_shell(far).unwrap();
    assert_eq!(result.status, "unsupported_precision");
    assert!(result.weights.is_empty());
    let mut bad = fixture();
    bad.joints[1].parent = Some("north".into());
    bad.joints[2].parent = Some("east".into());
    assert!(bind_shell(bad).is_err());
}

#[test]
fn direct_segments_match_an_integer_slab_oracle() {
    // (0.5 + i/4, 0.5) to (0.5, 0.5 + j/4) enters the excluded
    // upper-right quadrant iff 2/j <= t <= 1 - 2/i, including touches.
    let mut inside = 0;
    let mut blocked = 0;
    for i in 1..=13 {
        for j in 1..=13 {
            let mut q = fixture();
            q.joints[1].position[0] = 0.5 + 0.25 * f64::from(i);
            q.joints[2].position[1] = 0.5 + 0.25 * f64::from(j);
            q.joints[2].parent = Some("east".into());
            let result = bind_shell(q).unwrap();
            let safe = 2 * i + 2 * j > i * j;
            assert!(result.endpoints.iter().all(|v| v.status == "inside"));
            assert_eq!(result.status == "inside_closed_shell", safe, "{i} {j}");
            assert_eq!(result.weights.len(), if safe { 12 } else { 0 });
            if safe {
                inside += 1;
            } else {
                blocked += 1;
            }
        }
    }
    assert_eq!(inside + blocked, 169);
    assert!(inside > 0 && blocked > 0);
}
