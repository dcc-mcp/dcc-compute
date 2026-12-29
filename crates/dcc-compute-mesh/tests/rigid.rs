#![cfg(feature = "rigid")]
use dcc_compute_mesh::rigid::{simulate, Bond, Joint, Piece, Request};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/rigid/step.json")).unwrap()
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}")
}
fn piece(name: &str, x: f64, y: f64, pin: bool) -> Piece {
    let mut p = fixture().state.pieces.remove(0);
    p.id = name.into();
    p.face_ids = vec![format!("{name}-face")];
    p.pinned = pin;
    p.center_m = [x, y, 0.];
    p.velocity_m_s = [0.; 3];
    p
}
#[test]
fn fast_crossing_has_correct_impact_time_impulse_and_endpoints() {
    for count in [1, 2, 10] {
        let mut q = fixture();
        q.dt_s = 0.1 / count as f64;
        q.steps = count;
        for (p, sign) in q.state.pieces.iter_mut().zip([-1., 1.]) {
            p.center_m[0] = sign * 0.4;
            p.velocity_m_s[0] = -sign * 10.;
        }
        let r = simulate(q).unwrap();
        let impacts = r
            .samples
            .iter()
            .flat_map(|s| &s.impulses)
            .collect::<Vec<_>>();
        assert_eq!(impacts.len(), 1);
        near(impacts[0].time_s, 0.03);
        near(impacts[0].normal_kg_m_s, 20.);
        near(r.state.pieces[0].center_m[0], -0.8);
        near(r.state.pieces[1].velocity_m_s[0], 10.);
        let final_state = r.samples.last().unwrap();
        near(final_state.kinetic_j, r.initial.kinetic_j);
        for k in 0..3 {
            near(final_state.momentum_kg_m_s[k], r.initial.momentum_kg_m_s[k]);
        }
    }
}
#[test]
fn glancing_near_miss_never_impulses() {
    let mut q = fixture();
    q.state.pieces[1].center_m[1] += 0.2001;
    let r = simulate(q).unwrap();
    assert!(r.samples.iter().all(|s| s.impulses.is_empty()));
    near(r.state.pieces[0].center_m[0], 0.1);
}
#[test]
fn friction_changes_spin_but_internal_impulses_conserve_momentum() {
    let mut q = fixture();
    q.steps = 1;
    q.state.pieces[0].center_m[0] = -0.1;
    q.state.pieces[1].center_m[0] = 0.1;
    q.state.pieces[0].velocity_m_s = [1., 1., 0.];
    q.state.pieces[1].velocity_m_s = [-1., 0., 0.];
    let r = simulate(q).unwrap();
    let s = &r.samples[0];
    assert!(s.kinetic_j < r.initial.kinetic_j);
    near(s.impulses[0].friction_kg_m_s[1], 1. / 7.);
    assert!(r.state.pieces[0].angular_velocity_rad_s[2].abs() > 1.);
    for i in 0..3 {
        near(
            s.angular_momentum_kg_m2_s[i],
            r.initial.angular_momentum_kg_m2_s[i],
        );
        near(s.momentum_kg_m_s[i], r.initial.momentum_kg_m_s[i]);
    }
}
#[test]
fn pinned_rod_and_three_body_stack() {
    let mut q = fixture();
    q.state.pieces = (0..3)
        .map(|i| piece(&format!("s{i}"), 0., 0.1 + 0.2 * i as f64, false))
        .collect();
    q.floor_y_m = Some(0.);
    q.gravity_m_s2 = [0., -9.81, 0.];
    q.restitution = 0.;
    q.dt_s = 0.002;
    q.steps = 200;
    q.iterations = 80;
    let r = simulate(q.clone()).unwrap();
    for (i, p) in r.state.pieces.iter().enumerate() {
        near(p.center_m[1], 0.1 + 0.2 * i as f64);
        near(p.velocity_m_s[1], 0.);
    }
    q.state.pieces = vec![piece("pin", 0., 1.3, true), piece("ball", 0.5, 1.3, false)];
    q.state.joints = vec![Joint {
        id: "rod".into(),
        a: "pin".into(),
        b: "ball".into(),
        distance_m: 0.5,
    }];
    let r = simulate(q).unwrap();
    assert!(r.samples.iter().all(|s| s.max_joint_error_m < 1e-10));
    assert_eq!(r.state.pieces[0].center_m, [0., 1.3, 0.]);
    assert!(r.state.pieces[1].center_m[1] < 1.);
}

fn pair_bond(name: &str, a: &str, b: &str, threshold: f64) -> Bond {
    Bond {
        id: name.into(),
        a: a.into(),
        b: b.into(),
        stiffness_n_m: 100.,
        rest_m: 0.5,
        fracture_j: threshold,
        broken_at_step: None,
    }
}
#[test]
fn tensile_energy_break_order_and_restart_are_exact() {
    let mut q = fixture();
    q.state.pieces = vec![
        piece("a", 0., 1., true),
        piece("b", 0.5, 1., false),
        piece("c", 0., 2., true),
        piece("d", 0.5, 2., false),
    ];
    q.state.bonds = vec![
        pair_bond("strong", "c", "d", 0.2),
        pair_bond("weak", "a", "b", 0.02),
    ];
    for id in ["b", "d"] {
        q.forces_n.insert(id.into(), [10., 0., 0.]);
    }
    q.steps = 4;
    q.dt_s = 0.05;
    let full = simulate(q.clone()).unwrap();
    near(full.total_mass_kg, 4.);
    assert_eq!(
        full.events
            .iter()
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>(),
        ["weak@1", "strong@2"]
    );
    near(full.events[0].dissipated_j, 0.03125);
    near(
        full.events[1].dissipated_j,
        0.5 * 100. * 0.06875_f64.powi(2),
    );
    near(full.samples[1].fracture_loss_j, full.events[1].dissipated_j);
    assert_eq!(full.state.pieces[1].face_ids, q.state.pieces[1].face_ids);
    assert_eq!(
        full.state.pieces[1].material_id,
        q.state.pieces[1].material_id
    );
    q.steps = 1;
    let first = simulate(q.clone()).unwrap();
    q.state = serde_json::from_slice(&serde_json::to_vec(&first.state).unwrap()).unwrap();
    q.steps = 3;
    let rest = simulate(q.clone()).unwrap();
    assert_eq!(rest.state, full.state);
    assert_eq!(rest.events, full.events[1..]);
    q.state = rest.state;
    assert!(simulate(q).unwrap().events.is_empty());
}
#[test]
fn invalid_inertia_provenance_constraints_and_limits_refuse() {
    let mut q = fixture();
    q.state.pieces[0].inertia_kg_m2 = 0.;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.pieces[0].face_ids = q.state.pieces[1].face_ids.clone();
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.pieces[1].center_m = q.state.pieces[0].center_m;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.max_kinetic_j = 0.001;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.pieces[1].rotation_xyzw = [0.; 4];
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.bonds.push(pair_bond("bond", "left", "unknown", 1.));
    assert!(simulate(q).is_err());
}

#[test]
fn unequal_mass_impact_obeys_restitution_and_energy_loss() {
    let mut q = fixture();
    q.steps = 1;
    q.dt_s = 0.1;
    q.restitution = 0.5;
    q.state.pieces[0].center_m[0] = -0.15;
    q.state.pieces[1].center_m[0] = 0.15;
    q.state.pieces[0].velocity_m_s = [2., 0., 0.];
    q.state.pieces[1].velocity_m_s = [0.; 3];
    q.state.pieces[1].mass_kg = 3.;
    let r = simulate(q).unwrap();
    near(r.state.pieces[0].velocity_m_s[0], -0.25);
    near(r.state.pieces[1].velocity_m_s[0], 0.75);
    near(r.samples[0].momentum_kg_m_s[0], 2.);
    near(r.initial.kinetic_j - r.samples[0].kinetic_j, 1.125);
}

#[test]
fn constant_world_spin_and_ground_friction_have_the_expected_sign() {
    let mut q = fixture();
    q.steps = 1;
    q.dt_s = 0.1;
    q.state.pieces = vec![piece("one", 0., 0.1, false)];
    q.state.pieces[0].angular_velocity_rad_s = [0., 0., 2.];
    let r = simulate(q.clone()).unwrap();
    near(r.state.pieces[0].rotation_xyzw[2], 0.1_f64.sin());
    near(r.state.pieces[0].rotation_xyzw[3], 0.1_f64.cos());
    q.state.pieces[0].angular_velocity_rad_s = [0.; 3];
    q.state.pieces[0].velocity_m_s = [2., -1., 0.];
    q.floor_y_m = Some(0.);
    q.restitution = 0.;
    q.friction = 0.1;
    let r = simulate(q).unwrap();
    near(r.state.pieces[0].velocity_m_s[0], 1.9);
    near(r.state.pieces[0].angular_velocity_rad_s[2], -2.5);
    near(r.samples[0].impulses[0].normal_kg_m_s, 1.);
}
