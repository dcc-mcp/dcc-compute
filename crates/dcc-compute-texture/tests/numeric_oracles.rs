use dcc_compute_texture::{
    bake_material, box_filter_gain, derive_wrapped_normals, evaluate_field, evaluate_field_world,
    evaluate_sine_derivatives_uv, preset_brushed_finish, preset_stone_joint, BakeRequest,
    ChannelRole, ColorSpace, ExportTarget, FieldEvalRequest, FieldSpec, FilterMode,
    NormalConvention, SCHEMA_VERSION,
};
use std::f64::consts::PI;

fn assert_approx(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected:.10}, got {actual:.10} (diff {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

#[test]
fn analytic_footprint_oracle_10_cycles_at_8_texels() {
    // Reference oracle from dcc-compute#44 comment 8136562662:
    // Unit sine with 10 cycles/domain sampled at 8 texel centers:
    //   Point sampling RMS  = 0.70710678 (aliased 2-cycle content)
    //   Exact box avg RMS   = 0.12732395 (sinc(pi * 10 / 8) * sqrt(0.5))
    //   2-cycle box gain    = 0.90031632 (sinc(pi * 2 / 8))
    let domain = [1.0, 1.0];
    let n = 8usize;
    let footprint = [1.0 / n as f64, 1.0 / n as f64];
    let centers: Vec<[f64; 2]> = (0..n).map(|i| [(i as f64 + 0.5) / n as f64, 0.5]).collect();

    let field_10 = FieldSpec::PeriodicSine {
        cycles_x: 10.0,
        cycles_y: 0.0,
        phase_rad: 0.0,
    };

    let point = evaluate_field(FieldEvalRequest {
        schema_version: SCHEMA_VERSION,
        seed: 0,
        physical_size_m: domain,
        footprint_m: footprint,
        filter_mode: FilterMode::Point,
        field: field_10.clone(),
        sample_points_m: centers.clone(),
    })
    .unwrap();

    assert_approx(
        point.rms,
        std::f64::consts::FRAC_1_SQRT_2,
        1e-7,
        "10-cycle point RMS",
    );
    assert!(
        point.diagnostics.iter().any(|d| d.contains("Nyquist")),
        "expected Nyquist diagnostic for point-sampled 10-cycle wave"
    );

    let boxed = evaluate_field(FieldEvalRequest {
        schema_version: SCHEMA_VERSION,
        seed: 0,
        physical_size_m: domain,
        footprint_m: footprint,
        filter_mode: FilterMode::ExactBox,
        field: field_10,
        sample_points_m: centers,
    })
    .unwrap();

    assert_approx(boxed.rms, 0.12732395, 1e-7, "10-cycle exact box RMS");
    assert!(
        boxed.rms < point.rms,
        "box average must attenuate above-Nyquist energy relative to point sample"
    );

    let gain_2 = box_filter_gain(2.0, footprint[0]);
    assert_approx(gain_2, 0.90031632, 1e-7, "2-cycle in-band box gain");
}

#[test]
fn filtered_wave_matches_the_analytic_centers_and_portable_payload() {
    let request: FieldEvalRequest = serde_json::from_str(include_str!(
        "../../../examples/texture/evaluate-field.json"
    ))
    .unwrap();
    // The first two box averages are both 2/(5*pi). Their slopes have
    // opposite signs. Test the actual payload too, since a one-bit change
    // can invalidate an otherwise equivalent client's cache.
    let report = evaluate_field(request).unwrap();
    assert_eq!(report.values.len(), 2);
    for (i, value) in report.values.iter().enumerate() {
        assert_approx(*value, 2. / (5. * PI), 1e-15, "box average");
        let u = (i as f64 + 0.5) / 8.;
        let (dx, dy) =
            evaluate_sine_derivatives_uv(10., 0., 0., u, 0.5, 0.125, 0.125, FilterMode::ExactBox);
        assert_approx(dx, [8., -8.][i], 1e-13, "filtered slope");
        assert_eq!(dy, 0.);
    }
    assert_eq!(
        report.payload_digest,
        "99235a8da8d8586861c4115d4520dd69ca2e17258c4de7ced66917e659355cae"
    );
}

#[test]
fn wrapped_8x8_stencil_and_mip_dependency_oracle() {
    // Reference oracle from dcc-compute#44 comment 8136562662:
    // Periodic unit-spacing 8x8 height grid initially zero, edit (0, 3) to 1.0.
    // Wrapped centered derivatives with normalized (-dx, -dy, 1):
    //   Exactly 4 normals change: (0,2), (1,3), (7,3), (0,4); center (0,3) does NOT change.
    //   Reference mip rule (normalized mean of 2x2 decoded unit normals):
    //     4, 3, 3, 1 differences at 8^2, 4^2, 2^2, 1^2.
    let w = 8u32;
    let h = 8u32;
    let spacing = [1.0, 1.0];
    let zero_grid = vec![0.0f32; (w * h) as usize];
    let mut edited_grid = zero_grid.clone();
    edited_grid[3 * w as usize] = 1.0;

    let (n0, _) = derive_wrapped_normals(&zero_grid, w, h, spacing, NormalConvention::OpenGlPlusY);
    let (n1, _) =
        derive_wrapped_normals(&edited_grid, w, h, spacing, NormalConvention::OpenGlPlusY);

    let mut changed: Vec<(u32, u32)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let diff = ((n0[idx][0] - n1[idx][0]).powi(2)
                + (n0[idx][1] - n1[idx][1]).powi(2)
                + (n0[idx][2] - n1[idx][2]).powi(2))
            .sqrt();
            if diff > 1e-6 {
                changed.push((x, y));
            }
        }
    }
    changed.sort();
    assert_eq!(changed, vec![(0, 2), (0, 4), (1, 3), (7, 3)]);

    // Downsample mip chain using normalized mean of 2x2 unit normals.
    fn mip_diff_counts(a: &[[f32; 3]], b: &[[f32; 3]], mut size: usize) -> Vec<usize> {
        let mut ma = a.to_vec();
        let mut mb = b.to_vec();
        let mut counts = Vec::new();
        loop {
            let d = ma
                .iter()
                .zip(mb.iter())
                .filter(|(p, q)| {
                    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
                        > 1e-6
                })
                .count();
            counts.push(d);
            if size == 1 {
                break;
            }
            let next = size / 2;
            let downsample = |src: &[[f32; 3]]| -> Vec<[f32; 3]> {
                let mut dst = Vec::with_capacity(next * next);
                for y in 0..next {
                    for x in 0..next {
                        let mut sum = [0.0f64; 3];
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let p = src[(y * 2 + dy) * size + (x * 2 + dx)];
                                sum[0] += p[0] as f64;
                                sum[1] += p[1] as f64;
                                sum[2] += p[2] as f64;
                            }
                        }
                        let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
                        dst.push([
                            (sum[0] / len) as f32,
                            (sum[1] / len) as f32,
                            (sum[2] / len) as f32,
                        ]);
                    }
                }
                dst
            };
            ma = downsample(&ma);
            mb = downsample(&mb);
            size = next;
        }
        counts
    }

    assert_eq!(mip_diff_counts(&n0, &n1, 8), vec![4, 3, 3, 1]);
}

#[test]
fn periodic_boundary_equivalence_all_field_types() {
    let domain = [2.5, 1.5];
    let fp = [0.02, 0.02];
    let fields = [
        FieldSpec::PeriodicSine {
            cycles_x: 3.0,
            cycles_y: 2.0,
            phase_rad: 0.4,
        },
        FieldSpec::PeriodicFbm {
            base_period_x: 4,
            base_period_y: 4,
            octaves: 3,
            lacunarity: 2,
            persistence: 0.5,
            seed_offset: 7,
        },
        FieldSpec::Cellular {
            cells_x: 5,
            cells_y: 3,
            jitter: 0.4,
            output: dcc_compute_texture::CellularOutput::Edge,
            bevel_width: 0.1,
            seed_offset: 9,
        },
    ];

    for (idx, field) in fields.iter().enumerate() {
        for &(x, y) in &[(0.0, 0.3), (0.37, 0.0), (1.13, 0.89)] {
            let a = evaluate_field_world(field, 12345, x, y, domain, fp, FilterMode::ExactBox);
            let b = evaluate_field_world(
                field,
                12345,
                x + domain[0],
                y,
                domain,
                fp,
                FilterMode::ExactBox,
            );
            let c = evaluate_field_world(
                field,
                12345,
                x,
                y + domain[1],
                domain,
                fp,
                FilterMode::ExactBox,
            );
            let d = evaluate_field_world(
                field,
                12345,
                x - 2.0 * domain[0],
                y + 3.0 * domain[1],
                domain,
                fp,
                FilterMode::ExactBox,
            );
            assert_approx(b, a, 1e-12, &format!("field[{idx}] +X wrap"));
            assert_approx(c, a, 1e-12, &format!("field[{idx}] +Y wrap"));
            assert_approx(d, a, 1e-12, &format!("field[{idx}] multi wrap"));
        }
    }
}

#[test]
fn analytic_sine_derivatives_match_wrapped_normals() {
    let u = 0.23;
    let v = 0.41;
    let (du_d, dv_d) =
        evaluate_sine_derivatives_uv(2.0, 3.0, 0.25, u, v, 0.0, 0.0, FilterMode::Point);
    let eps = 1e-6;
    let f_xp = (2.0 * PI * (2.0 * (u + eps) + 3.0 * v) + 0.25).sin();
    let f_xm = (2.0 * PI * (2.0 * (u - eps) + 3.0 * v) + 0.25).sin();
    let f_yp = (2.0 * PI * (2.0 * u + 3.0 * (v + eps)) + 0.25).sin();
    let f_ym = (2.0 * PI * (2.0 * u + 3.0 * (v - eps)) + 0.25).sin();
    assert_approx((f_xp - f_xm) / (2.0 * eps), du_d, 1e-6, "df/du");
    assert_approx((f_yp - f_ym) / (2.0 * eps), dv_d, 1e-6, "df/dv");
}

#[test]
fn tile_partition_and_reverse_order_equivalence() {
    let recipe = preset_stone_joint();
    let full = bake_material(BakeRequest {
        recipe: recipe.clone(),
        width: 64,
        height: 48,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    let tiled = bake_material(BakeRequest {
        recipe: recipe.clone(),
        width: 64,
        height: 48,
        tile_size: Some(13),
        reverse_tile_order: false,
    })
    .unwrap();
    let reversed = bake_material(BakeRequest {
        recipe,
        width: 64,
        height: 48,
        tile_size: Some(13),
        reverse_tile_order: true,
    })
    .unwrap();

    assert_eq!(full.report.recipe_digest, tiled.report.recipe_digest);
    assert_eq!(full.report.payload_digest, tiled.report.payload_digest);
    assert_eq!(full.report.payload_digest, reversed.report.payload_digest);
    assert_eq!(full.height, tiled.height);
    assert_eq!(full.normals, reversed.normals);
    assert_eq!(full.base_color, reversed.base_color);
    assert_eq!(full.roughness, reversed.roughness);
}

#[test]
fn normal_unit_length_plus_minus_y_sign_and_physical_scale() {
    let mut recipe = preset_brushed_finish();
    recipe.normal_convention = NormalConvention::OpenGlPlusY;
    let gl = bake_material(BakeRequest {
        recipe: recipe.clone(),
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    assert!(gl.report.normal_max_unit_error < 1e-5);

    recipe.normal_convention = NormalConvention::DirectXMinusY;
    let dx = bake_material(BakeRequest {
        recipe: recipe.clone(),
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();

    for (a, b) in gl.normals.iter().zip(dx.normals.iter()) {
        assert_approx(a[0] as f64, b[0] as f64, 1e-7, "normal X unchanged");
        assert_approx(a[1] as f64, -(b[1] as f64), 1e-7, "normal Y negated");
        assert_approx(a[2] as f64, b[2] as f64, 1e-7, "normal Z unchanged");
    }

    // Doubling height amplitude doubles tangent slope (nx/nz, ny/nz).
    let mut doubled = preset_stone_joint();
    doubled.height_amplitude_m *= 2.0;
    let base = bake_material(BakeRequest {
        recipe: preset_stone_joint(),
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    let amp2 = bake_material(BakeRequest {
        recipe: doubled,
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();

    for (a, b) in base.normals.iter().zip(amp2.normals.iter()) {
        let sx_a = a[0] as f64 / a[2] as f64;
        let sx_b = b[0] as f64 / b[2] as f64;
        assert_approx(
            sx_b,
            sx_a * 2.0,
            1e-4,
            "slope scales with height_amplitude_m",
        );
    }
}

#[test]
fn determinism_distinct_seed_recipe_vs_payload_digest_and_presets() {
    let r1 = preset_stone_joint();
    let a = bake_material(BakeRequest {
        recipe: r1.clone(),
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    let b = bake_material(BakeRequest {
        recipe: r1.clone(),
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    let bigger = bake_material(BakeRequest {
        recipe: r1.clone(),
        width: 64,
        height: 64,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();

    assert_eq!(a.report.payload_digest, b.report.payload_digest);
    // Same recipe at different resolutions preserves recipe_digest but changes payload_digest.
    assert_eq!(a.report.recipe_digest, bigger.report.recipe_digest);
    assert_eq!(a.report.recipe_revision, bigger.report.recipe_revision);
    assert_ne!(a.report.payload_digest, bigger.report.payload_digest);

    // Distinct seed changes both recipe_digest and payload_digest.
    let mut r2 = r1;
    r2.seed += 1;
    let other_seed = bake_material(BakeRequest {
        recipe: r2,
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    assert_ne!(a.report.recipe_digest, other_seed.report.recipe_digest);
    assert_ne!(a.report.payload_digest, other_seed.report.payload_digest);

    // stone_joint omits metallic and AO; brushed_finish includes explicit metallic.
    assert!(a.metallic.is_none());
    assert!(a.ambient_occlusion.is_none());
    assert!(a
        .report
        .channels
        .iter()
        .any(|c| c.role == ChannelRole::BaseColor && c.color_space == ColorSpace::Srgb));
    assert!(a
        .report
        .channels
        .iter()
        .any(|c| c.role == ChannelRole::Normal && c.color_space == ColorSpace::Linear));
    let compat = a.report.export_compatibility.as_ref().unwrap();
    assert_eq!(compat.target, ExportTarget::GltfCore2_0);
    assert_eq!(compat.unsupported_channels, vec![ChannelRole::Height]);

    let brushed = bake_material(BakeRequest {
        recipe: preset_brushed_finish(),
        width: 32,
        height: 32,
        tile_size: None,
        reverse_tile_order: false,
    })
    .unwrap();
    assert!(brushed.metallic.is_some());
    assert!(brushed.ambient_occlusion.is_none());
}

#[test]
fn invalid_inputs_are_rejected() {
    let mut bad = preset_stone_joint();
    bad.physical_size_m = [0.0, 1.0];
    assert!(bake_material(BakeRequest {
        recipe: bad,
        width: 16,
        height: 16,
        tile_size: None,
        reverse_tile_order: false,
    })
    .is_err());

    let mut bad_amp = preset_stone_joint();
    bad_amp.height_amplitude_m = f64::NAN;
    assert!(bake_material(BakeRequest {
        recipe: bad_amp,
        width: 16,
        height: 16,
        tile_size: None,
        reverse_tile_order: false,
    })
    .is_err());

    let mut bad_dim = preset_stone_joint();
    bad_dim.seed = 1;
    assert!(bake_material(BakeRequest {
        recipe: bad_dim,
        width: 0,
        height: 16,
        tile_size: None,
        reverse_tile_order: false,
    })
    .is_err());
}
