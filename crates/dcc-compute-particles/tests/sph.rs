use dcc_compute_particles::{
    sph::{
        cubic_spline_grad_w, cubic_spline_w, tait_pressure, DensityEstimationMode, DomainBounds,
        NeighborStorageMode, SphParams, SphState,
    },
    Particle,
};

fn lattice_fixture(side: usize, spacing: f64) -> (Vec<Particle>, Vec<[f64; 3]>) {
    let mut particles = Vec::with_capacity(side * side * side);
    let mut velocities = Vec::with_capacity(side * side * side);
    for x in 0..side {
        for y in 0..side {
            for z in 0..side {
                let idx = particles.len() as u32;
                // Deliberately non-sequential original IDs.
                particles.push(Particle {
                    id: 1000 + idx * 7,
                    position_m: [
                        (x as f64 + 0.5) * spacing,
                        (y as f64 + 0.5) * spacing,
                        (z as f64 + 0.5) * spacing,
                    ],
                });
                velocities.push([0.0, 0.0, 0.0]);
            }
        }
    }
    (particles, velocities)
}

fn default_params(spacing: f64) -> SphParams {
    let rho0 = 1000.0;
    let h = 1.2 * spacing;
    let mass = rho0 * spacing * spacing * spacing;
    SphParams {
        smoothing_length_m: h,
        rest_density_kg_m3: rho0,
        particle_mass_kg: mass,
        eos_stiffness_pa: 1000.0,
        eos_gamma: 7.0,
        speed_of_sound_m_s: 20.0,
        viscosity_alpha: 0.1,
        gravity_m_s2: [0.0, -9.81, 0.0],
        dt_s: 0.001,
        wall_restitution: 0.2,
        max_directed_pairs: 100_000,
    }
}

fn brute_force_evaluate(
    particles: &[Particle],
    velocities: &[[f64; 3]],
    params: &SphParams,
) -> (Vec<f64>, Vec<f64>, Vec<[f64; 3]>) {
    let n = particles.len();
    let h = params.smoothing_length_m;
    let support = params.support_radius_m();
    let m = params.particle_mass_kg;

    let mut densities = vec![0.0; n];
    let mut pressures = vec![0.0; n];
    for i in 0..n {
        let mut rho = m * cubic_spline_w(0.0, h);
        for j in 0..n {
            if i == j {
                continue;
            }
            let r_ij = [
                particles[i].position_m[0] - particles[j].position_m[0],
                particles[i].position_m[1] - particles[j].position_m[1],
                particles[i].position_m[2] - particles[j].position_m[2],
            ];
            let r = (r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2]).sqrt();
            if r <= support {
                rho += m * cubic_spline_w(r, h);
            }
        }
        densities[i] = rho;
        pressures[i] = tait_pressure(rho, params);
    }

    let eps_r2 = 0.01 * h * h;
    let mut accs = vec![params.gravity_m_s2; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let r_ij = [
                particles[i].position_m[0] - particles[j].position_m[0],
                particles[i].position_m[1] - particles[j].position_m[1],
                particles[i].position_m[2] - particles[j].position_m[2],
            ];
            let r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
            if r2.sqrt() <= support {
                let grad_w = cubic_spline_grad_w(r_ij, h);
                let press_term = pressures[i] / (densities[i] * densities[i])
                    + pressures[j] / (densities[j] * densities[j]);
                let v_ij = [
                    velocities[i][0] - velocities[j][0],
                    velocities[i][1] - velocities[j][1],
                    velocities[i][2] - velocities[j][2],
                ];
                let vr = v_ij[0] * r_ij[0] + v_ij[1] * r_ij[1] + v_ij[2] * r_ij[2];
                let visc_term = if vr < 0.0 && params.viscosity_alpha > 0.0 {
                    let mu = h * vr / (r2 + eps_r2);
                    let rho_avg = 0.5 * (densities[i] + densities[j]);
                    (-params.viscosity_alpha * params.speed_of_sound_m_s * mu) / rho_avg
                } else {
                    0.0
                };
                let factor = -m * (press_term + visc_term);
                for axis in 0..3 {
                    accs[i][axis] += factor * grad_w[axis];
                }
            }
        }
    }
    (densities, pressures, accs)
}

#[test]
fn matches_independent_brute_force_and_stream_equals_csr() {
    let spacing = 0.05;
    let (particles, mut velocities) = lattice_fixture(4, spacing);
    for (i, v) in velocities.iter_mut().enumerate() {
        v[0] = ((i % 5) as f64 - 2.0) * 0.1;
        v[1] = (((i * 3) % 7) as f64 - 3.0) * 0.05;
        v[2] = (((i * 11) % 5) as f64 - 2.0) * 0.08;
    }
    let params = default_params(spacing);
    let (exp_rho, exp_p, exp_acc) = brute_force_evaluate(&particles, &velocities, &params);

    let mut s_stream = SphState::new(particles.clone(), velocities.clone(), &params).unwrap();
    let mut s_csr = SphState::new(particles, velocities, &params).unwrap();
    let r_stream = s_stream
        .evaluate(&params, None, NeighborStorageMode::Stream)
        .unwrap();
    let r_csr = s_csr
        .evaluate(&params, None, NeighborStorageMode::Csr)
        .unwrap();

    assert!(r_stream.all_finite && r_csr.all_finite);
    assert_eq!(r_stream.directed_neighbors, r_csr.directed_neighbors);
    assert_eq!(r_stream.csr_capacity_bytes, 0);
    assert!(r_csr.csr_capacity_bytes > 0);
    assert_eq!(s_stream.densities_kg_m3, s_csr.densities_kg_m3);
    assert_eq!(s_stream.pressures_pa, s_csr.pressures_pa);
    assert_eq!(s_stream.accelerations_m_s2, s_csr.accelerations_m_s2);

    for i in 0..s_stream.particles.len() {
        assert!((s_stream.densities_kg_m3[i] - exp_rho[i]).abs() < 1e-10);
        assert!((s_stream.pressures_pa[i] - exp_p[i]).abs() < 1e-10);
        for (axis, &expected) in exp_acc[i].iter().enumerate() {
            assert!((s_stream.accelerations_m_s2[i][axis] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn rest_state_exposes_boundary_density_deficit_explicitly() {
    let spacing = 0.05;
    let (particles, velocities) = lattice_fixture(7, spacing);
    let params = default_params(spacing);
    let mut state = SphState::new(particles, velocities, &params).unwrap();
    let report = state
        .evaluate(&params, None, NeighborStorageMode::Stream)
        .unwrap();

    assert!(report.all_finite);
    assert!(report.boundary_particle_count > 0);
    assert!(report.boundary_particle_count < report.active_particles);
    // Free-surface particles lack outer neighbors, so their rest density is strictly below rho_0.
    // This test documents the deficit explicitly instead of tuning it away.
    assert!(
        report.boundary_density_rel_error_max > 0.1,
        "expected visible free-surface rest density deficit, got {}",
        report.boundary_density_rel_error_max
    );
    assert!(report.density_min_kg_m3 < params.rest_density_kg_m3);
}

#[test]
fn linear_momentum_conserved_without_gravity_or_walls() {
    let spacing = 0.05;
    let (particles, mut velocities) = lattice_fixture(4, spacing);
    for (i, v) in velocities.iter_mut().enumerate() {
        v[0] = ((i % 3) as f64 - 1.0) * 0.25;
        v[1] = (((i / 3) % 3) as f64 - 1.0) * 0.15;
    }
    let mut params = default_params(spacing);
    params.gravity_m_s2 = [0.0, 0.0, 0.0];

    let mut state = SphState::new(particles, velocities, &params).unwrap();
    let p0 = state
        .evaluate(&params, None, NeighborStorageMode::Stream)
        .unwrap()
        .total_momentum_kg_m_s;
    let after = state
        .step(&params, None, NeighborStorageMode::Stream)
        .unwrap();
    assert!(after.all_finite);
    assert_eq!(after.step_index, 1);
    for (axis, &expected) in p0.iter().enumerate() {
        assert!(
            (after.total_momentum_kg_m_s[axis] - expected).abs() < 1e-12,
            "axis {axis} momentum drifted: before={expected}, after={}",
            after.total_momentum_kg_m_s[axis]
        );
    }
}

#[test]
fn domain_wall_clamping_reports_penetration_and_validation() {
    let spacing = 0.05;
    let (particles, velocities) = lattice_fixture(3, spacing);
    let mut params = default_params(spacing);
    params.gravity_m_s2 = [0.0, -50.0, 0.0];
    params.dt_s = 0.05;
    let bounds = DomainBounds {
        min_m: [0.0, 0.02, 0.0],
        max_m: [0.5, 0.5, 0.5],
    };

    let mut state = SphState::new(particles, velocities, &params).unwrap();
    let report = state
        .step(&params, Some(bounds), NeighborStorageMode::Csr)
        .unwrap();
    assert!(report.all_finite);
    assert!(report.max_boundary_penetration_m > 0.0);
    for p in &state.particles {
        for axis in 0..3 {
            assert!(p.position_m[axis] >= bounds.min_m[axis]);
            assert!(p.position_m[axis] <= bounds.max_m[axis]);
        }
    }

    // Invalid parameters must be rejected explicitly.
    let mut bad = params;
    bad.smoothing_length_m = -1.0;
    assert!(bad.validate().is_err());
    assert!(DomainBounds {
        min_m: [1.0, 0.0, 0.0],
        max_m: [0.0, 1.0, 1.0],
    }
    .validate()
    .is_err());
}

#[test]
fn continuity_handles_rest_state_compression_and_invariants() {
    let spacing = 0.05;
    let (particles, velocities) = lattice_fixture(7, spacing);
    let params = default_params(spacing);

    let mut baseline = SphState::new(particles.clone(), velocities.clone(), &params).unwrap();
    let r_base = baseline
        .evaluate(&params, None, NeighborStorageMode::Stream)
        .unwrap();
    assert_eq!(r_base.density_mode, DensityEstimationMode::Baseline);
    assert!(r_base.boundary_density_rel_error_max > 0.1);

    let mut cont_stream = SphState::new(particles.clone(), velocities.clone(), &params)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    let mut cont_csr = SphState::new(particles, velocities, &params)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);

    let r_stream = cont_stream
        .evaluate(&params, None, NeighborStorageMode::Stream)
        .unwrap();
    let r_csr = cont_csr
        .evaluate(&params, None, NeighborStorageMode::Csr)
        .unwrap();

    assert!(r_stream.all_finite && r_csr.all_finite);
    assert_eq!(r_stream.density_mode, DensityEstimationMode::Continuity);
    assert_eq!(r_stream.directed_neighbors, r_csr.directed_neighbors);
    assert_eq!(cont_stream.densities_kg_m3, cont_csr.densities_kg_m3);
    assert_eq!(cont_stream.pressures_pa, cont_csr.pressures_pa);
    assert_eq!(cont_stream.accelerations_m_s2, cont_csr.accelerations_m_s2);
    assert!(
        r_stream.boundary_density_rel_error_max < 1e-12,
        "expected Continuity rest-state boundary density error ~0, got {}",
        r_stream.boundary_density_rel_error_max
    );

    // Compression response: two particles moving toward each other must increase density above
    // rho_0, generate positive Tait pressure, and produce repulsive acceleration.
    let pair = vec![
        Particle {
            id: 1,
            position_m: [0.0, 0.0, 0.0],
        },
        Particle {
            id: 2,
            position_m: [spacing, 0.0, 0.0],
        },
    ];
    let pair_vel = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    let mut no_grav = params;
    no_grav.gravity_m_s2 = [0.0, 0.0, 0.0];
    let mut comp = SphState::new(pair.clone(), pair_vel.clone(), &no_grav)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    // evaluate() must be read-only and idempotent in Continuity mode.
    let rho_initial = comp.densities_kg_m3.clone();
    let r_eval1 = comp
        .evaluate(&no_grav, None, NeighborStorageMode::Stream)
        .unwrap();
    let r_eval2 = comp
        .evaluate(&no_grav, None, NeighborStorageMode::Stream)
        .unwrap();
    assert_eq!(comp.densities_kg_m3, rho_initial);
    assert_eq!(
        r_eval1.density_rel_error_mean,
        r_eval2.density_rel_error_mean
    );

    // evaluate() + step() must match calling step() directly (no double dt integration).
    let mut comp_direct = SphState::new(pair, pair_vel, &no_grav)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    let r_comp = comp
        .step(&no_grav, None, NeighborStorageMode::Stream)
        .unwrap();
    let _r_direct = comp_direct
        .step(&no_grav, None, NeighborStorageMode::Stream)
        .unwrap();
    assert!(r_comp.all_finite);
    assert_eq!(comp.densities_kg_m3, comp_direct.densities_kg_m3);
    assert_eq!(comp.pressures_pa, comp_direct.pressures_pa);
    assert_eq!(comp.accelerations_m_s2, comp_direct.accelerations_m_s2);

    assert!(comp.densities_kg_m3[0] > no_grav.rest_density_kg_m3);
    assert!(comp.densities_kg_m3[1] > no_grav.rest_density_kg_m3);
    assert!(comp.pressures_pa[0] > 0.0);
    assert!(comp.pressures_pa[1] > 0.0);
    // Repulsive acceleration pushes particle 0 left (-x) and particle 1 right (+x).
    assert!(comp.accelerations_m_s2[0][0] < 0.0);
    assert!(comp.accelerations_m_s2[1][0] > 0.0);

    // Linear momentum conservation without gravity or walls.
    let (mp, mut mv) = lattice_fixture(4, spacing);
    for (i, v) in mv.iter_mut().enumerate() {
        v[0] = ((i % 3) as f64 - 1.0) * 0.25;
        v[1] = (((i / 3) % 3) as f64 - 1.0) * 0.15;
    }
    let mut ms = SphState::new(mp, mv, &no_grav)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    let p0 = ms
        .evaluate(&no_grav, None, NeighborStorageMode::Stream)
        .unwrap()
        .total_momentum_kg_m_s;
    let after = ms
        .step(&no_grav, None, NeighborStorageMode::Stream)
        .unwrap();
    assert!(after.all_finite);
    for (axis, &expected) in p0.iter().enumerate() {
        assert!(
            (after.total_momentum_kg_m_s[axis] - expected).abs() < 1e-12,
            "axis {axis} momentum drifted under Continuity: before={expected}, after={}",
            after.total_momentum_kg_m_s[axis]
        );
    }
}
