#![cfg(feature = "soft-body")]
use dcc_compute_mesh::{
    continuum::{Attachment, Plane},
    soft_body::{simulate, Request},
};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/soft-body/deform.json")).unwrap()
}
fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} versus {b}");
}
fn rest() -> Request {
    let mut q = fixture();
    for p in &mut q.state.vertices {
        p.position_m = q.rest_m[&p.id]
    }
    q
}

#[test]
fn analytic_stretch_and_barycentric_skin() {
    let r = simulate(fixture()).unwrap();
    let fields = &r.evaluation.elements;
    near(r.total_mass_kg, 40., 1e-12);
    near(fields.rest_volume_m3, 1. / 6., 1e-15);
    near(fields.relative_volume_change, 0.1, 1e-12);
    near(fields.tetrahedra[0].jacobian, 1.1, 1e-12);
    assert_eq!(
        fields.tetrahedra[0].deformation_columns,
        [[1.1, 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    );
    near(r.evaluation.energy_j, 12., 1e-10);
    near(r.evaluation.gradient_n[1][0], 240., 1e-10);
    near(r.evaluation.gradient_n[2][1], 80., 1e-10);
    assert_eq!(fields.skin[0].position_m, [0.275, 0.25, 0.25]);
}

#[test]
fn simple_shear_has_known_polar_stretches_and_unit_determinant() {
    let mut q = rest();
    let shear = 0.35_f64;
    q.state.vertices[2].position_m[0] = shear;
    let r = simulate(q).unwrap();
    let trace = (4. + shear * shear).sqrt();
    let exact = (4800. * (4. + shear * shear - 2. * trace) + 2400. * (trace - 2.).powi(2)) / 6.;
    near(r.evaluation.energy_j, exact, 1e-10);
    near(r.evaluation.elements.volume_m3, 1. / 6., 1e-14);
}

#[test]
fn rotations_and_orientation_of_reference_order() {
    let mut q = rest();
    q.tetrahedra[0].vertices.swap(1, 2);
    for point in &mut q.state.vertices {
        let [x, y, z] = point.position_m;
        point.position_m = [z + 3., x + 2., y - 1.];
    }
    let r = simulate(q).unwrap();
    near(r.evaluation.energy_j, 0., 1e-24);
    near(
        r.evaluation.elements.tetrahedra[0].signed_rest_m3,
        -1. / 6.,
        1e-14,
    );
    near(r.evaluation.elements.tetrahedra[0].jacobian, 1., 1e-12);
    near(r.total_mass_kg, 40., 1e-12);
}

#[test]
fn nonorthogonal_tetrahedra_have_consistent_energy_gradients() {
    let mut q = fixture();
    q.rest_m.insert("v1".into(), [1.1, 0.08, -0.15]);
    q.rest_m.insert("v2".into(), [0.2, 1.2, 0.03]);
    q.rest_m.insert("v3".into(), [-0.1, 0.35, 1.12]);
    let mut max_error = 0_f64;
    for trial in 0..8 {
        q.state.vertices[1].position_m = [1. + 0.012 * trial as f64, 0.05, 0.01];
        let r = simulate(q.clone()).unwrap();
        for i in 0..4 {
            for axis in 0..3 {
                let orig = q.state.vertices[i].position_m[axis];
                let h = 1e-6;
                q.state.vertices[i].position_m[axis] = orig + h;
                let plus = simulate(q.clone()).unwrap().evaluation.energy_j;
                q.state.vertices[i].position_m[axis] = orig - h;
                let minus = simulate(q.clone()).unwrap().evaluation.energy_j;
                q.state.vertices[i].position_m[axis] = orig;
                let error = (r.evaluation.gradient_n[i][axis] - (plus - minus) / (2. * h)).abs();
                max_error = max_error.max(error);
            }
        }
        for axis in 0..3 {
            let net = r.evaluation.gradient_n.iter().map(|g| g[axis]).sum::<f64>();
            near(net, 0., 1e-9)
        }
    }
    println!("96 independent derivatives, max force error {max_error:e} N");
    assert!(max_error < 1e-5)
}

#[test]
fn inversion_degeneracy_bad_skin_and_duplicate_elements_refuse() {
    let mut q = fixture();
    q.state.vertices[3].position_m[2] = -0.25;
    assert!(simulate(q).unwrap_err().contains("inverted"));
    let mut q = fixture();
    q.rest_m.insert("v2".into(), [1., 0., 0.]);
    assert!(simulate(q).unwrap_err().contains("degenerate rest"));
    let mut q = fixture();
    q.skin[0].barycentric = [-1., 1., 1., 0.];
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.materials[0].poisson = 0.5;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    let mut tet = q.tetrahedra[0].clone();
    tet.id = "duplicate".into();
    q.tetrahedra.push(tet);
    assert!(simulate(q).unwrap_err().contains("overlapping"));
    let mut q = rest();
    q.state.revision = "obsolete".into();
    assert!(simulate(q).is_err());
}

#[test]
fn load_removal_recovers_and_json_restart_is_exact() {
    let mut peak = vec![];
    for dt in [0.002, 0.001] {
        let mut q = rest();
        q.motion.gravity_m_s2 = [0.; 3];
        q.motion.damping_per_s = 12.;
        q.motion.dt_s = dt;
        q.motion.steps = (0.1 / dt).round() as usize;
        q.motion.attachments = q
            .state
            .vertices
            .iter()
            .take(3)
            .map(|v| Attachment {
                id: format!("pin-{}", v.id),
                vertex_id: v.id.clone(),
                target_m: v.position_m,
                velocity_m_s: [0.; 3],
                spring_n_m: None,
            })
            .collect();
        q.motion.loads_n.insert("v3".into(), [0., 0., -120.]);
        let full = simulate(q.clone()).unwrap();
        q.motion.steps /= 2;
        let half = simulate(q.clone()).unwrap();
        q.state = serde_json::from_slice(&serde_json::to_vec(&half.state).unwrap()).unwrap();
        let split = simulate(q.clone()).unwrap();
        assert_eq!(full.state, split.state);
        q.state = full.state;
        let loaded = 1. - q.state.vertices[3].position_m[2];
        peak.push(loaded);
        assert!(loaded > 0.01);
        q.motion.loads_n.clear();
        q.motion.steps *= 2;
        for _ in 0..10 {
            let r = simulate(q.clone()).unwrap();
            assert!(r.evaluation.elements.min_jacobian > 0.85);
            assert!(r.samples.iter().all(|s| s.max_pin_drift_m < 1e-12));
            q.state = r.state;
        }
        let residual = (q.state.vertices[3].position_m[2] - 1.).abs();
        println!("dt={dt} compression_m={loaded} recovered_error_m={residual}");
        assert!(residual < 0.0005);
    }
    assert!((peak[0] - peak[1]).abs() < 0.001);
}

#[test]
fn fast_plane_cannot_cross_a_stationary_unconstrained_volume() {
    let mut q = rest();
    q.motion.steps = 1;
    q.motion.gravity_m_s2 = [0.; 3];
    q.motion.max_kinetic_j = 100000.;
    q.motion.plane = Some(Plane {
        id: "base".into(),
        point_m: [0., 0., -0.009],
        normal: [0., 0., 1.],
        velocity_m_s: [0., 0., 12.],
        thickness_m: 0.003,
    });
    let r = simulate(q).unwrap();
    near(r.samples[0].first_crossing_s.unwrap(), 0.0005, 1e-12);
    assert_eq!(r.samples[0].contact_starts, 3);
    near(r.samples[0].max_penetration_m, 0., 1e-12);
    near(r.evaluation.elements.min_jacobian, 0.994, 1e-12);
}

#[test]
fn exact_plane_contact_reports_positive_zero_and_preserves_tiny_depths() {
    for speed in [0., 1e-15] {
        let mut q = rest();
        q.motion.steps = 1;
        q.motion.gravity_m_s2 = [0.; 3];
        q.motion.plane = Some(Plane {
            id: "support".into(),
            point_m: [0.; 3],
            normal: [0., 1., 0.],
            velocity_m_s: [0., speed, 0.],
            thickness_m: 0.,
        });
        let expected = speed * q.motion.dt_s;
        let r = simulate(q).unwrap();
        let depth = r.samples[0].predicted_penetration_m;
        assert_eq!(depth.to_bits(), expected.to_bits());
        assert_eq!(r.samples[0].contact_count, 3);
    }
}
