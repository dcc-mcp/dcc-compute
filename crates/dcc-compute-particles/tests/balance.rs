use dcc_compute_particles::{
    checkpoint::SphCheckpoint,
    dynamics::{dynamics, Request, Source},
    sph::{DensityEstimationMode, DomainBounds, NeighborStorageMode, SphParams, SphState},
    Particle,
};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/particles/dynamics.json")).unwrap()
}
fn parameters() -> SphParams {
    let Source::Initial { params, .. } = fixture().source else {
        unreachable!()
    };
    params
}

#[test]
fn isolated_particle_wall_impulse_energy_and_volume_are_in_si() {
    let mut p = parameters();
    p.gravity_m_s2 = [0.; 3];
    p.wall_restitution = 0.25;
    let bounds = DomainBounds {
        min_m: [0.; 3],
        max_m: [1.; 3],
    };
    let mut s = SphState::new(
        vec![Particle {
            id: 7,
            position_m: [0.001, 0.5, 0.5],
        }],
        vec![[-2., 0., 0.]],
        &p,
    )
    .unwrap()
    .with_density_mode(DensityEstimationMode::Continuity);
    let sample = s
        .step(&p, Some(bounds), NeighborStorageMode::Stream)
        .unwrap();
    assert_eq!(sample.closest_neighbor_m, None);
    assert_eq!(sample.volume_m3, p.particle_mass_kg / p.rest_density_kg_m3);
    assert_eq!(sample.relative_volume_change, 0.);
    assert_eq!(
        sample.wall_impulse_kg_m_s,
        [p.particle_mass_kg * 2.5, 0., 0.]
    );
    assert_eq!(
        sample.wall_energy_loss_j,
        0.5 * p.particle_mass_kg * (4. - 0.25)
    );
    assert_eq!(sample.momentum_residual_kg_m_s, [0.; 3]);
    assert!((sample.max_boundary_penetration_m - 0.001).abs() < 1e-12);
}

#[test]
fn signed_pressure_is_explicit_and_checkpoints_preserve_it() {
    let mut req = fixture();
    let Source::Initial {
        density_mode,
        velocities_m_s,
        ..
    } = &mut req.source
    else {
        unreachable!()
    };
    *density_mode = DensityEstimationMode::ContinuitySignedTait;
    velocities_m_s[0] = [-0.05, -0.05, -0.05];
    req.steps = 1;
    let r = dynamics(req.clone()).unwrap();
    assert!(r.pressures_pa.iter().any(|&p| p < 0.));
    let initial = SphCheckpoint::from_text(&r.checkpoint).unwrap();
    assert_eq!(
        initial.density_mode,
        DensityEstimationMode::ContinuitySignedTait
    );
    let s = &r.samples[0];
    let expected = r.densities_kg_m3.iter().map(|v| 0.125 / v).sum::<f64>();
    assert!((s.volume_m3 - expected).abs() < 1e-14);
    assert!(s.momentum_residual_kg_m_s.iter().all(|v| v.abs() < 1e-12));
    assert!((s.closest_neighbor_m.unwrap() - 0.05).abs() < 1e-12);
    req.steps = 2;
    let complete = dynamics(req.clone()).unwrap();
    req.steps = 1;
    req.storage = NeighborStorageMode::Csr;
    req.source = Source::Resume {
        revision: req.revision.clone(),
        checkpoint: r.checkpoint,
    };
    assert_eq!(complete.checkpoint, dynamics(req).unwrap().checkpoint);
}

#[test]
fn bad_shapes_overflow_and_nonfinite_updates_never_partially_mutate_state() {
    let mut p = parameters();
    let mut state = SphState::new(
        vec![Particle {
            id: 7,
            position_m: [0.; 3],
        }],
        vec![[0.; 3]],
        &p,
    )
    .unwrap();
    state.step_index = u64::MAX;
    assert!(state.step(&p, None, NeighborStorageMode::Stream).is_err());
    state.step_index = 0;
    let before = state.clone();
    p.gravity_m_s2 = [f64::MAX, 0., 0.];
    assert!(state.step(&p, None, NeighborStorageMode::Stream).is_err());
    assert_eq!(before.particles, state.particles);
    assert_eq!(before.densities_kg_m3, state.densities_kg_m3);
    assert_eq!(before.velocities_m_s, state.velocities_m_s);
    assert_eq!(before.accelerations_m_s2, state.accelerations_m_s2);
    assert_eq!(before.step_index, state.step_index);
    state.velocities_m_s.clear();
    assert!(state
        .evaluate(&parameters(), None, NeighborStorageMode::Stream)
        .is_err());
}
