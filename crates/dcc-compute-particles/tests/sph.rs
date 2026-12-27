use dcc_compute_particles::{
    checkpoint::{evaluate_hydrostatic_profile, SphCheckpoint, CHECKPOINT_UNITS_SI},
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

fn water_column_fixture(
    nx: usize,
    ny: usize,
    nz: usize,
    spacing: f64,
) -> (Vec<Particle>, Vec<[f64; 3]>, SphParams, DomainBounds) {
    let mut particles = Vec::with_capacity(nx * ny * nz);
    let mut velocities = Vec::with_capacity(nx * ny * nz);
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let idx = particles.len() as u32;
                particles.push(Particle {
                    id: 5000 + idx * 13,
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
    let params = SphParams {
        smoothing_length_m: 1.2 * spacing,
        rest_density_kg_m3: 1000.0,
        particle_mass_kg: 1000.0 * spacing * spacing * spacing,
        eos_stiffness_pa: 2000.0,
        eos_gamma: 7.0,
        speed_of_sound_m_s: 20.0,
        viscosity_alpha: 0.1,
        gravity_m_s2: [0.0, -9.81, 0.0],
        dt_s: 0.001,
        wall_restitution: 0.1,
        max_directed_pairs: 100_000,
    };
    // DomainBounds is a 6-sided closed AABB. Represent an open top by placing max_m[1]
    // far above the column (10.0 m vs ~0.3 m column height) and asserting no top-wall contact.
    let bounds = DomainBounds {
        min_m: [0.0, 0.0, 0.0],
        max_m: [nx as f64 * spacing, 10.0, nz as f64 * spacing],
    };
    (particles, velocities, params, bounds)
}

#[test]
fn water_column_gravity_wall_and_fresh_process_resume() {
    // Child process entry point for fresh-process resume verification.
    if let (Ok(in_path), Ok(out_path), Ok(rem_str)) = (
        std::env::var("DCC_COMPUTE_RESUME_IN"),
        std::env::var("DCC_COMPUTE_RESUME_OUT"),
        std::env::var("DCC_COMPUTE_RESUME_STEPS"),
    ) {
        let rem: u64 = rem_str.parse().expect("valid remaining step count");
        let mut cp =
            SphCheckpoint::read_from_path(std::path::Path::new(&in_path)).expect("read checkpoint");
        for _ in 0..rem {
            let report = cp
                .state
                .step(&cp.params, Some(cp.bounds), NeighborStorageMode::Stream)
                .expect("child resume step");
            assert!(report.all_finite);
            cp.step_index = report.step_index;
            cp.time_s += cp.params.dt_s;
        }
        cp.write_to_path(std::path::Path::new(&out_path))
            .expect("write checkpoint");
        return;
    }

    let spacing = 0.05;
    let total_steps: u64 = 120;
    let split_step: u64 = 80;
    let (particles, velocities, params, bounds) = water_column_fixture(3, 6, 3, spacing);

    let initial_top_y = particles
        .iter()
        .map(|p| p.position_m[1])
        .fold(f64::NEG_INFINITY, f64::max);

    // Continuous N-step run in Stream and CSR modes to verify equivalence.
    let mut continuous_stream = SphState::new(particles.clone(), velocities.clone(), &params)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    let mut continuous_csr = SphState::new(particles.clone(), velocities.clone(), &params)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);

    let mut max_penetration_seen = 0.0f64;
    let mut max_y_seen = f64::NEG_INFINITY;
    for step in 0..total_steps {
        let r_s = continuous_stream
            .step(&params, Some(bounds), NeighborStorageMode::Stream)
            .unwrap();
        let r_c = continuous_csr
            .step(&params, Some(bounds), NeighborStorageMode::Csr)
            .unwrap();
        assert!(r_s.all_finite && r_c.all_finite);
        assert_eq!(r_s.directed_neighbors, r_c.directed_neighbors);
        max_penetration_seen = max_penetration_seen.max(r_s.max_boundary_penetration_m);
        for p in &continuous_stream.particles {
            for axis in 0..3 {
                assert!(
                    p.position_m[axis] >= bounds.min_m[axis]
                        && p.position_m[axis] <= bounds.max_m[axis],
                    "particle {} out of bounds at step {step} axis {axis}: {} not in [{}, {}]",
                    p.id,
                    p.position_m[axis],
                    bounds.min_m[axis],
                    bounds.max_m[axis]
                );
            }
            max_y_seen = max_y_seen.max(p.position_m[1]);
        }
    }

    // Verify Stream == CSR bit-for-bit after N steps under gravity and walls.
    assert_eq!(continuous_stream.particles, continuous_csr.particles);
    assert_eq!(
        continuous_stream.velocities_m_s,
        continuous_csr.velocities_m_s
    );
    assert_eq!(
        continuous_stream.densities_kg_m3,
        continuous_csr.densities_kg_m3
    );
    assert_eq!(continuous_stream.pressures_pa, continuous_csr.pressures_pa);

    // Open-top invariant: no particle ever reaches the far ceiling max_m[1] on any step.
    assert!(
        max_y_seen < bounds.max_m[1],
        "open top violated: max_y_seen={max_y_seen} reached ceiling={}",
        bounds.max_m[1]
    );
    let final_top_y = continuous_stream
        .particles
        .iter()
        .map(|p| p.position_m[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let free_surface_drift_m = final_top_y - initial_top_y;
    assert!(
        free_surface_drift_m.is_finite() && free_surface_drift_m.abs() < 0.15,
        "free surface drift out of bounds: {free_surface_drift_m}"
    );
    assert!(
        max_penetration_seen.is_finite() && max_penetration_seen < 0.001,
        "boundary penetration exceeded tight bound: {max_penetration_seen}"
    );

    // Analytical hydrostatic profile comparison: p_exact(y) = rho_0 * |g_y| * (final_top_y - y).
    let mid_y = 0.5 * (initial_top_y + 0.5 * spacing);
    let hydro = evaluate_hydrostatic_profile(&continuous_stream, &params, final_top_y, mid_y)
        .expect("hydrostatic profile evaluation");
    assert!(hydro.bottom_half_count > 0 && hydro.top_half_count > 0);
    let bot_mean_p = hydro.bottom_mean_pressure_pa;
    let top_mean_p = hydro.top_mean_pressure_pa;
    println!(
        "water_column metrics: steps={total_steps} initial_top_y={initial_top_y:.6} final_top_y={final_top_y:.6} max_y_seen={max_y_seen:.6} free_surface_drift_m={free_surface_drift_m:.6} max_penetration_m={max_penetration_seen:.6} bot_mean_p_pa={bot_mean_p:.6} top_mean_p_pa={top_mean_p:.6} stream_csr_bit_exact=true"
    );
    println!(
        "water_column hydrostatic_vs_analytical: surface_y_m={:.6} mae_pa={:.6} max_abs_err_pa={:.6} rmse_pa={:.6} mean_rel_err={:.6}",
        hydro.surface_y_m,
        hydro.mean_abs_error_pa,
        hydro.max_abs_error_pa,
        hydro.rmse_pa,
        hydro.mean_rel_error
    );
    assert!(
        hydro.mean_abs_error_pa.is_finite()
            && hydro.max_abs_error_pa.is_finite()
            && hydro.rmse_pa.is_finite()
            && hydro.mean_rel_error.is_finite(),
        "hydrostatic error metrics must be finite"
    );
    // Regression bounds against measured baseline (not physical accuracy certification).
    assert!(
        hydro.rmse_pa < 1500.0 && hydro.max_abs_error_pa < 2500.0 && hydro.mean_rel_error < 15.0,
        "hydrostatic error regressed beyond baseline envelope: rmse={} max_abs={} mean_rel={}",
        hydro.rmse_pa,
        hydro.max_abs_error_pa,
        hydro.mean_rel_error
    );
    assert!(
        bot_mean_p > 0.0 && bot_mean_p > top_mean_p,
        "expected positive hydrostatic gradient (bottom mean pressure {bot_mean_p} > top {top_mean_p})"
    );

    // Run K steps, export checkpoint, and resume remaining N-K steps in a fresh child process.
    let mut first_half = SphState::new(particles, velocities, &params)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    for _ in 0..split_step {
        let r = first_half
            .step(&params, Some(bounds), NeighborStorageMode::Stream)
            .unwrap();
        assert!(r.all_finite);
    }

    struct TempFileGuard(Vec<std::path::PathBuf>);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let cp_in = tmp.join(format!("dcc_compute_sph_resume_in_{pid}.txt"));
    let cp_out = tmp.join(format!("dcc_compute_sph_resume_out_{pid}.txt"));
    let _guard = TempFileGuard(vec![cp_in.clone(), cp_out.clone()]);
    let checkpoint = SphCheckpoint::new(
        split_step as f64 * params.dt_s,
        params,
        bounds,
        first_half.clone(),
    )
    .expect("build valid checkpoint");
    checkpoint.write_to_path(&cp_in).expect("write checkpoint");

    let exe = std::env::current_exe().expect("current test executable");
    let status = std::process::Command::new(exe)
        .arg("--exact")
        .arg("water_column_gravity_wall_and_fresh_process_resume")
        .arg("--nocapture")
        .env("DCC_COMPUTE_RESUME_IN", &cp_in)
        .env("DCC_COMPUTE_RESUME_OUT", &cp_out)
        .env(
            "DCC_COMPUTE_RESUME_STEPS",
            (total_steps - split_step).to_string(),
        )
        .status()
        .expect("spawn fresh resume process");
    assert!(status.success(), "fresh resume process failed: {status}");

    let resumed = SphCheckpoint::read_from_path(&cp_out).expect("read resumed checkpoint");
    let mut expected_time_s = split_step as f64 * params.dt_s;
    for _ in 0..(total_steps - split_step) {
        expected_time_s += params.dt_s;
    }
    assert_eq!(resumed.units, CHECKPOINT_UNITS_SI);
    assert_eq!(resumed.time_s.to_bits(), expected_time_s.to_bits());
    assert_eq!(resumed.density_mode, DensityEstimationMode::Continuity);
    assert_eq!(resumed.step_index, total_steps);
    assert_eq!(
        resumed.state.density_mode,
        DensityEstimationMode::Continuity
    );
    assert_eq!(resumed.state.step_index, total_steps);
    assert_eq!(resumed.state.particles, continuous_stream.particles);
    assert_eq!(
        resumed.state.velocities_m_s,
        continuous_stream.velocities_m_s
    );
    assert_eq!(
        resumed.state.densities_kg_m3,
        continuous_stream.densities_kg_m3
    );
    assert_eq!(resumed.state.pressures_pa, continuous_stream.pressures_pa);
    assert_eq!(
        resumed.state.accelerations_m_s2,
        continuous_stream.accelerations_m_s2
    );
    assert_eq!(
        resumed.state.is_boundary_layer,
        continuous_stream.is_boundary_layer
    );

    // Negative control: resetting evolved density back to static rho_0 at step K
    // must strictly diverge from the continuous N-step evolution.
    let mut reset_state = first_half;
    reset_state.densities_kg_m3.fill(params.rest_density_kg_m3);
    for _ in 0..(total_steps - split_step) {
        let r = reset_state
            .step(&params, Some(bounds), NeighborStorageMode::Stream)
            .unwrap();
        assert!(r.all_finite);
    }
    let max_rho_diff = reset_state
        .densities_kg_m3
        .iter()
        .zip(continuous_stream.densities_kg_m3.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_rho_diff > 1e-6,
        "negative control failed: resetting density to rho_0 should diverge, max_rho_diff={max_rho_diff}"
    );
    println!("water_column negative_control: max_rho_diff={max_rho_diff:.6e}");
}

fn sample_checkpoint() -> SphCheckpoint {
    let (particles, velocities, params, bounds) = water_column_fixture(2, 2, 2, 0.05);
    let state = SphState::new(particles, velocities, &params)
        .unwrap()
        .with_density_mode(DensityEstimationMode::Continuity);
    SphCheckpoint::new(0.01, params, bounds, state).expect("valid sample checkpoint")
}

#[test]
fn checkpoint_rejects_invalid_units() {
    let mut cp = sample_checkpoint();
    cp.units = "cm_g_s".to_string();
    assert!(cp.validate().is_err());

    let valid_text = sample_checkpoint().to_text().unwrap();
    let bad_text = valid_text.replacen("units=SI_m_kg_s", "units=imperial", 1);
    assert!(SphCheckpoint::from_text(&bad_text).is_err());
}

#[test]
fn checkpoint_rejects_truncated_and_misaligned_columns() {
    let text = sample_checkpoint().to_text().unwrap();

    // Truncated particle row (missing trailing index column).
    let truncated_row: String = text
        .lines()
        .map(|line| {
            if line.starts_with("p=") {
                line.rsplit_once(' ').unwrap().0.to_string()
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(SphCheckpoint::from_text(&truncated_row).is_err());

    // Misaligned row index (first row says index 99 instead of 0).
    let mut replaced = false;
    let misaligned_idx: String = text
        .lines()
        .map(|line| {
            if !replaced && line.starts_with("p=") {
                replaced = true;
                let (head, _) = line.rsplit_once(' ').unwrap();
                format!("{head} 99")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(SphCheckpoint::from_text(&misaligned_idx).is_err());

    // Truncated params line.
    let bad_params: String = text
        .lines()
        .map(|line| {
            if line.starts_with("params=") {
                line.rsplit_once(' ').unwrap().0.to_string()
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(SphCheckpoint::from_text(&bad_params).is_err());
}

#[test]
fn checkpoint_rejects_nan_and_inf() {
    let mut nan_cp = sample_checkpoint();
    nan_cp.state.densities_kg_m3[0] = f64::NAN;
    assert!(nan_cp.validate().is_err());

    let mut inf_cp = sample_checkpoint();
    inf_cp.state.pressures_pa[0] = f64::INFINITY;
    assert!(inf_cp.validate().is_err());

    let valid_text = sample_checkpoint().to_text().unwrap();
    let nan_hex = format!("{:016x}", f64::NAN.to_bits());
    let inf_hex = format!("{:016x}", f64::INFINITY.to_bits());
    let time_hex = format!("{:016x}", 0.01f64.to_bits());
    assert!(SphCheckpoint::from_text(&valid_text.replace(&time_hex, &nan_hex)).is_err());
    assert!(SphCheckpoint::from_text(&valid_text.replace(&time_hex, &inf_hex)).is_err());
}

#[test]
fn checkpoint_rejects_density_mode_mismatch() {
    let mut cp = sample_checkpoint();
    cp.density_mode = DensityEstimationMode::Baseline;
    // state.density_mode is still Continuity
    assert!(cp.validate().is_err());
    assert!(cp.to_text().is_err());
}

#[test]
fn checkpoint_hardening_rejects_invalid_inputs() {
    let valid_text = sample_checkpoint().to_text().unwrap();

    // Particle row cap before allocation.
    let huge_count = valid_text.replacen("count=8", "count=999999999", 1);
    assert!(SphCheckpoint::from_text(&huge_count).is_err());

    // Zero particle count.
    let zero_count = valid_text.replacen("count=8", "count=0", 1);
    assert!(SphCheckpoint::from_text(&zero_count).is_err());

    // Trailing unexpected line.
    let trailing = format!("{valid_text}extra=unexpected\n");
    assert!(SphCheckpoint::from_text(&trailing).is_err());

    // Non-positive density rejected.
    let mut zero_rho = sample_checkpoint();
    zero_rho.state.densities_kg_m3[0] = 0.0;
    assert!(zero_rho.validate().is_err());
    let mut neg_rho = sample_checkpoint();
    neg_rho.state.densities_kg_m3[0] = -10.0;
    assert!(neg_rho.validate().is_err());

    // Leading '+' rejected in hex f64 fields.
    let time_hex = format!("{:016x}", 0.01f64.to_bits());
    let plus_hex = format!("+{}", &time_hex[1..]);
    assert!(SphCheckpoint::from_text(&valid_text.replace(&time_hex, &plus_hex)).is_err());

    // evaluate_hydrostatic_profile validates params.
    let cp = sample_checkpoint();
    let mut bad_params = cp.params;
    bad_params.rest_density_kg_m3 = -1.0;
    assert!(evaluate_hydrostatic_profile(&cp.state, &bad_params, 0.2, 0.1).is_err());
}
