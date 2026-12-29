use dcc_compute_mesh::ribbon::{simulate, Request};

fn example() -> Request {
    serde_json::from_str(include_str!("../../../examples/hair/ribbon.json")).unwrap()
}

const REST: [[f64; 4]; 3] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];

#[test]
fn rigid_owner_frame_and_original_rows_survive_the_solve() {
    let q = example();
    let report = simulate(q.clone()).unwrap();
    let baseline = simulate(q.clone()).unwrap();
    assert_eq!(
        serde_json::to_vec(&report).unwrap(),
        serde_json::to_vec(&baseline).unwrap()
    );
    assert_eq!(report.triangles.len(), 16);
    assert_eq!(report.triangles[0], ["left-0", "right-0", "left-1"]);
    for (sample, frame) in report.samples.iter().zip(q.root_frames) {
        assert_eq!(sample.root_drift_m, 0.);
        assert!(sample.max_penetration_m <= q.tolerance_m);
        for (p, old) in sample.particles.iter().zip(q.rows.iter().flatten()).take(4) {
            let [x, y, z] = old.position;
            let mapped = frame.map(|[a, b, c, d]| a * x + b * y + c * z + d);
            assert_eq!(p.id, old.id);
            for (u, v) in p.position.into_iter().zip(mapped) {
                assert!((u - v).abs() < 1e-12);
            }
        }
    }
    assert!(report.samples.iter().any(|s| s.tip_displacement_m > 1e-3));
}

#[test]
fn rest_card_is_stationary_and_free_tip_can_leave_and_reenter() {
    let mut q = example();
    q.gravity_m_s2 = [0.; 3];
    q.root_frames = vec![REST; 8];
    let stationary = simulate(q.clone()).unwrap();
    assert_eq!(stationary.initial_contact, ["left-8", "right-8"]);
    assert!(stationary
        .samples
        .iter()
        .all(|s| s.events.is_empty() && s.tip_displacement_m < 1e-12));
    q.gravity_m_s2 = [0., -9.81, 0.];
    q.root_frames = (1..=100)
        .map(|i| {
            let mut t = REST;
            t[1][3] = 0.045 * (std::f64::consts::TAU * i as f64 / 100.).sin();
            t
        })
        .collect();
    let sample = simulate(q).unwrap();
    let events: Vec<_> = sample.samples.iter().flat_map(|s| &s.events).collect();
    assert!(events.iter().any(|e| e.entering));
    assert!(events.iter().any(|e| !e.entering));
    assert!(events
        .windows(2)
        .all(|pair| pair[0].time_s <= pair[1].time_s));
    assert!(events
        .iter()
        .all(|e| !e.particle_id.ends_with("-0") && !e.particle_id.ends_with("-1")));
}

#[test]
fn friction_dissipates_velocity_only_when_the_floor_applies_an_impulse() {
    let mut q = example();
    q.root_frames = vec![REST];
    q.friction = 0.;
    for p in &mut q.rows[8] {
        p.velocity = [0., -0.6, 0.45];
    }
    let no_friction = simulate(q.clone()).unwrap();
    q.friction = 0.4;
    let damped = simulate(q.clone()).unwrap();
    assert!(damped.samples[0].kinetic_energy_j < no_friction.samples[0].kinetic_energy_j);
    q.floor_y_m = -1.;
    let free = simulate(q.clone()).unwrap();
    q.friction = 0.;
    assert_eq!(
        free.samples[0].kinetic_energy_j,
        simulate(q).unwrap().samples[0].kinetic_energy_j
    );
}

#[test]
fn invalid_frames_collapse_work_and_overlaps_fail_before_delivery() {
    #[track_caller]
    fn reject(f: fn(&mut Request)) {
        let mut q = example();
        f(&mut q);
        assert!(simulate(q).is_err());
    }
    reject(|q| q.rows[8][0].position[1] = 0.);
    reject(|q| q.rows[1][0].inverse_mass = 1.);
    reject(|q| q.rows[3][0].inverse_mass = 0.);
    reject(|q| q.rows[4][1].position = q.rows[4][0].position);
    reject(|q| q.rows[2][1].id = "left-1".into());
    reject(|q| q.root_frames[0][1][3] = -1.);
    reject(|q| q.root_frames[0][1][1] = -1.);
    reject(|q| q.root_frames[0][0][2] += 0.1);
    reject(|q| q.twist_compliance = Some(-0.1));
    reject(|q| q.friction = -0.1);
    reject(|q| q.start_s = 1e200);
    reject(|q| q.max_energy_j = 1e-14);
    reject(|q| q.iterations = 0);
    reject(|q| q.root_frames = vec![REST; 513]);
}
