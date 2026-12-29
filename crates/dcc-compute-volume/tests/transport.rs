use dcc_compute_volume::{simulate, GridState, Request, Storage, Tile, Voxel};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/volume/step.json")).unwrap()
}
fn cell(s: &GridState, [x, y, z]: [usize; 3]) -> Option<&Voxel> {
    let origin = [x / 4 * 4, y / 4 * 4, z / 4 * 4];
    let local = (x % 4 + 4 * (y % 4) + 16 * (z % 4)) as u8;
    s.tiles
        .iter()
        .find(|t| t.origin == origin)?
        .cells
        .iter()
        .find(|v| v.index == local)
}
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-11, "{x} versus {y}")
}

#[test]
fn analytic_translation_conserves_density_and_crosses_the_tile_edge() {
    let r = simulate(fixture()).unwrap();
    assert_eq!(r.state.tiles.len(), 2);
    for (i, f) in [0.25, 0.5, 0.25].into_iter().enumerate() {
        let a = cell(&r.state, [3 + i, 5, 5]).unwrap();
        let b = cell(&r.state, [3 + i, 5, 6]).unwrap();
        near(a.density_kg_m3, f * 0.8);
        near(b.temperature_delta_k, f * 5.);
    }
    near(r.initial.mass_kg, 0.0012);
    for step in r.samples {
        near(step.metrics.mass_kg, r.initial.mass_kg);
        near(
            step.metrics.excess_temperature_k_m3,
            r.initial.excess_temperature_k_m3,
        );
        near(step.metrics.kinetic_j, r.initial.kinetic_j);
        assert_eq!(step.metrics.divergence_max_s_inv, 0.);
    }
}

#[test]
fn periodic_wrap_has_explicit_signed_flux_and_no_loss() {
    for sign in [-1., 1.] {
        let mut q = fixture();
        q.steps = 1;
        q.dt_s = 0.1;
        q.state.background_m_s[0] = sign;
        let tile = &mut q.state.tiles[0];
        tile.origin[0] = if sign > 0. { 20 } else { 0 };
        if sign < 0. {
            for c in &mut tile.cells {
                c.index -= 3
            }
        }
        let r = simulate(q).unwrap();
        near(r.samples[0].periodic_transfer_kg[0], sign * 0.0012);
        near(r.samples[0].mass_change_kg, 0.);
        assert!(cell(&r.state, [if sign > 0. { 0 } else { 23 }, 5, 5]).is_some());
    }
}

#[test]
fn advected_mac_shear_has_nonzero_curl_and_no_divergence() {
    let mut q = fixture();
    q.steps = 1;
    q.state.resolution = [8, 4, 4];
    q.state.tiles = vec![Tile {
        origin: [0; 3],
        cells: (0..4)
            .map(|z| Voxel {
                index: 3 + 16 * z,
                density_kg_m3: 0.,
                temperature_delta_k: 0.,
                velocity_delta_m_s: [0., 0., 0.1],
            })
            .collect(),
    }];
    let r = simulate(q).unwrap();
    for z in 0..4 {
        for x in [3, 4] {
            near(
                cell(&r.state, [x, 0, z]).unwrap().velocity_delta_m_s[2],
                0.05,
            )
        }
    }
    let m = &r.samples[0].metrics;
    assert!(m.curl_rms_s_inv > 0.);
    near(m.divergence_max_s_inv, 0.);
}

#[test]
fn projected_impulse_uses_global_support_and_matches_dense_reference() {
    let mut q = fixture();
    q.steps = 1;
    q.dt_s = 0.01;
    q.state.background_m_s = [0.; 3];
    q.state.tiles[0].cells[0].velocity_delta_m_s = [0.4, -0.25, 0.3];
    let mut raw = q.clone();
    raw.project = false;
    let unprojected = simulate(raw).unwrap();
    let sparse = simulate(q.clone()).unwrap();
    let step = &sparse.samples[0];
    let projection = step.projection.as_ref().unwrap();
    assert!(projection.before_max_s_inv > 1. && projection.after_max_s_inv < 1e-8);
    assert!(step.metrics.kinetic_j <= unprojected.samples[0].metrics.kinetic_j);
    assert!(projection.iterations > 1 && projection.scratch_values == 5 * 24 * 16 * 16);
    assert!(projection.residual_max_pa < 1e-7);
    near(step.mass_change_kg, 0.);
    q.storage = Storage::Dense;
    let dense = simulate(q.clone()).unwrap();
    assert_eq!(dense.state, sparse.state);
    q.max_pressure_iterations = 1;
    assert!(simulate(q).unwrap_err().contains("iteration"));
}

#[test]
fn empty_grid_and_json_resume_are_exact_over_different_storage() {
    let mut q = fixture();
    let full = simulate(q.clone()).unwrap();
    q.steps = 1;
    let half = simulate(q.clone()).unwrap();
    q.state = serde_json::from_slice(&serde_json::to_vec(&half.state).unwrap()).unwrap();
    q.storage = Storage::Dense;
    let second = simulate(q.clone()).unwrap();
    assert_eq!(second.state, full.state);
    q.state.tiles.clear();
    q.storage = Storage::Sparse;
    let empty = simulate(q).unwrap();
    assert!(empty.state.tiles.is_empty());
    assert_eq!(empty.initial.active_cells, 0);
    assert_eq!(empty.samples[0].metrics.allocated_cells, 0);
}

fn uniform_grid(storage: Storage, background: [f64; 3], delta: [f64; 3]) -> Request {
    let mut q = fixture();
    q.storage = storage;
    q.steps = 1;
    q.project = false;
    q.state.resolution = [4; 3];
    q.state.background_m_s = background;
    q.state.tiles = vec![Tile {
        origin: [0; 3],
        cells: (0..64)
            .map(|index| Voxel {
                index,
                density_kg_m3: 1e8,
                temperature_delta_k: 1e6,
                velocity_delta_m_s: delta,
            })
            .collect(),
    }];
    q
}

#[test]
fn filled_grid_reports_actual_flux_when_velocity_cancels_the_background() {
    for storage in [Storage::Dense, Storage::Sparse] {
        let q = uniform_grid(storage, [1., 0., 0.], [-1., 0., 0.]);
        let r = simulate(q).unwrap();
        assert_eq!(r.samples[0].maximum_outgoing_fraction, 0.);
        assert_eq!(r.samples[0].metrics.kinetic_j, 0.);
    }
}

#[test]
fn uniform_tracers_at_the_limits_are_preserved_but_invalid_inputs_are_refused() {
    for storage in [Storage::Dense, Storage::Sparse] {
        for t in [-1e6, 1e6] {
            let mut q = uniform_grid(storage, [0.6; 3], [0.; 3]);
            for c in &mut q.state.tiles[0].cells {
                c.temperature_delta_k = t;
            }
            let r = simulate(q.clone()).unwrap();
            assert_eq!(r.state.tiles, q.state.tiles);
            let mut bad = q.clone();
            bad.state.tiles[0].cells[0].density_kg_m3 = 1e8_f64.next_up();
            assert!(simulate(bad).is_err());
            q.state.tiles[0].cells[0].temperature_delta_k = t * (1. + f64::EPSILON);
            assert!(simulate(q).is_err());
        }
    }
}

#[test]
fn compressive_transport_cannot_hide_a_real_tracer_overflow() {
    for storage in [Storage::Dense, Storage::Sparse] {
        let mut q = uniform_grid(storage, [0.; 3], [0.; 3]);
        q.state.tiles[0].cells[0].velocity_delta_m_s[0] = 0.1;
        assert!(simulate(q).unwrap_err().contains("voxel value"));
    }
}

#[test]
fn uniform_flux_limit_does_not_depend_on_visiting_empty_tiles() {
    for storage in [Storage::Dense, Storage::Sparse] {
        let mut q = fixture();
        q.storage = storage;
        q.state.tiles.clear();
        q.state.resolution = [4; 3];
        q.state.voxel_m = 0.03;
        q.dt_s = 0.01;
        q.steps = 1;
        q.project = false;

        // Two exact half-cell fluxes are allowed, even with opposing signs.
        q.state.background_m_s = [0., -1.5, 1.5];
        let r = simulate(q.clone()).unwrap();
        assert_eq!(r.samples[0].maximum_outgoing_fraction, 1.);
        assert!(r.state.tiles.is_empty());

        // Summing speeds first hides a one-ulp overshoot in the face fluxes.
        q.state.background_m_s = [0., -0.3, 2.7];
        assert!(simulate(q).is_err());
    }
}

#[test]
fn invalid_tiling_units_values_and_unstable_steps_refuse() {
    let mut q = fixture();
    q.state.tiles.push(q.state.tiles[0].clone());
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.tiles[0].cells[0].index = 64;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.tiles[0].origin[0] = 1;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.tiles[0].cells[0].density_kg_m3 = -1.;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.revision = "old".into();
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.state.resolution = [128; 3];
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.dt_s = 0.2;
    assert!(simulate(q).is_err());
    let mut q = fixture();
    q.buoyancy_m_s2_k = 1000.;
    assert!(simulate(q).is_err());
}

#[test]
fn projection_removes_a_periodic_gradient_in_one_iteration() {
    // An alternating x-face field is a single eigenmode. Backtracing
    // 0.02 cells leaves +/-0.192 m/s and a divergence of +/-3.84 /s.
    let mut q = fixture();
    q.state.resolution = [4; 3];
    q.state.background_m_s = [0.; 3];
    q.state.tiles = vec![Tile {
        origin: [0; 3],
        cells: (0..64)
            .map(|index| Voxel {
                index,
                velocity_delta_m_s: [if index % 2 == 0 { 0.2 } else { -0.2 }, 0., 0.],
                density_kg_m3: 1.,
                temperature_delta_k: 0.,
            })
            .collect(),
    }];
    q.steps = 1;
    q.dt_s = 0.01;
    let result = simulate(q).unwrap();
    let projection = result.samples[0].projection.as_ref().unwrap();
    assert_eq!(projection.iterations, 1);
    near(projection.before_max_s_inv, 3.84);
    near(projection.after_max_s_inv, 0.);
    near(result.samples[0].metrics.kinetic_j, 0.);
    near(result.samples[0].metrics.mass_kg, 0.064);
}

#[test]
fn canonical_order_does_not_omit_small_positive_cells() {
    let mut q = fixture();
    q.steps = 0;
    let mut another = q.state.tiles[0].clone();
    another.origin[0] = 4;
    another.cells[0].density_kg_m3 = 1e-40;
    q.state.tiles.insert(0, another);
    let a = simulate(q.clone()).unwrap();
    q.state.tiles.reverse();
    for tile in &mut q.state.tiles {
        tile.cells.reverse();
    }
    let b = simulate(q).unwrap();
    assert_eq!(a.state, b.state);
    assert_eq!(cell(&a.state, [7, 5, 5]).unwrap().density_kg_m3, 1e-40);
}
