#![cfg(feature = "cloth")]
use dcc_compute_mesh::{
    cloth::{simulate, Bend, Face, Request},
    continuum::{Attachment, Link, Plane, Vertex},
};
use std::f64::consts::FRAC_PI_2;

fn one() -> Request {
    serde_json::from_str(include_str!("../../../examples/cloth/membrane.json")).unwrap()
}

fn near(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() <= eps, "{x} versus {y}")
}

fn patch(n: usize) -> Request {
    let mut q = one();
    q.state.vertices.clear();
    q.faces.clear();
    let side = n + 1;
    for y in 0..=n {
        for x in 0..=n {
            let i = y * side + x;
            q.state.vertices.push(Vertex {
                id: format!("v{i}"),
                position_m: [x as f64 / n as f64, y as f64 / n as f64, 0.],
                velocity_m_s: [0.; 3],
            });
            if x > 0 && y > 0 {
                let a = i - side - 1;
                for tri in [[a, a + 1, i], [a, i, i - 1]] {
                    q.faces.push(Face {
                        id: format!("f{}", q.faces.len()),
                        material_id: "canvas".into(),
                        vertices: tri.map(|j| format!("v{j}")),
                        uv_ids: tri.map(|j| format!("uv{j}")),
                        chart_m: tri
                            .map(|j| [(j % side) as f64 / n as f64, (j / side) as f64 / n as f64]),
                    })
                }
            }
        }
    }
    q
}

#[test]
fn directional_extension_shear_and_rotated_grain() {
    let mut q = one();
    let a = simulate(q.clone()).unwrap();
    near(a.total_mass_kg, 0.12, 1e-14);
    near(a.evaluation.energy_j, 4.41, 1e-12);
    q.materials[0].grain_rad = FRAC_PI_2;
    let b = simulate(q.clone()).unwrap();
    near(b.evaluation.energy_j, 1.1025, 1e-12);
    near(a.evaluation.energy_j / b.evaluation.energy_j, 4., 1e-12);
    q.materials[0].grain_rad = 0.;
    q.state.vertices[1].position_m = [1., 0., 0.];
    q.state.vertices[2].position_m = [0.2, 0.96_f64.sqrt(), 0.];
    let r = simulate(q).unwrap();
    near(r.evaluation.energy_j, 3., 1e-12);
    near(r.evaluation.elements.faces[0].shear, 0.2, 1e-12)
}

#[test]
fn refinement_preserves_total_mass_and_uniform_strain_energy() {
    let expected = 0.5
        * (1600. * (0.5_f64 * (1.1 * 1.1 - 1.)).powi(2)
            + 400. * (0.5_f64 * (0.1 * 0.1 + 0.95 * 0.95 - 1.)).powi(2)
            + 300. * 0.11_f64.powi(2));
    for n in [1, 2, 8, 64] {
        let mut q = patch(n);
        for v in &mut q.state.vertices {
            let [x, y, _] = v.position_m;
            v.position_m = [1.1 * x + 0.1 * y, 0.95 * y, 0.];
        }
        let r = simulate(q).unwrap();
        near(r.total_mass_kg, 0.24, 1e-11);
        near(r.evaluation.energy_j, expected, 1e-9);
        assert_eq!(r.evaluation.elements.faces.len(), n * n * 2)
    }
}

#[test]
fn finite_differences_include_bending_and_world_covariance() {
    let mut q = patch(1);
    q.bends = vec![Bend {
        id: "fold".into(),
        faces: ["f0".into(), "f1".into()],
        stiffness_j: 0.14,
    }];
    q.materials[0].grain_rad = 0.32;
    let mut max_error = 0_f64;
    for j in 0..9 {
        q.state.vertices[3].position_m = [1. + 0.007 * j as f64, 0.97, 0.04 + 0.02 * j as f64];
        let e = simulate(q.clone()).unwrap().evaluation;
        for i in 0..4 {
            for k in 0..3 {
                let original = q.state.vertices[i].position_m[k];
                let h = 1e-6;
                q.state.vertices[i].position_m[k] = original + h;
                let plus = simulate(q.clone()).unwrap().evaluation.energy_j;
                q.state.vertices[i].position_m[k] = original - h;
                let minus = simulate(q.clone()).unwrap().evaluation.energy_j;
                q.state.vertices[i].position_m[k] = original;
                let measured = (plus - minus) / (2. * h);
                max_error = max_error.max((measured - e.gradient_n[i][k]).abs());
            }
        }
        let mut rotated = q.clone();
        for v in &mut rotated.state.vertices {
            let [x, y, z] = v.position_m;
            v.position_m = [4. + z, -2. + x, 3. + y];
        }
        let r = simulate(rotated).unwrap().evaluation;
        near(e.energy_j, r.energy_j, 1e-10);
        let mut torque = [0.; 3];
        for (i, ([x, y, z], [u, v, w])) in e.gradient_n.iter().zip(&r.gradient_n).enumerate() {
            near(*x, *v, 1e-9);
            near(*y, *w, 1e-9);
            near(*z, *u, 1e-9);
            let [a, b, c] = q.state.vertices[i].position_m;
            torque[0] += b * z - c * y;
            torque[1] += c * x - a * z;
            torque[2] += a * y - b * x;
        }
        for (k, moment) in torque.iter().enumerate() {
            near(e.gradient_n.iter().map(|v| v[k]).sum(), 0., 1e-10);
            near(*moment, 0., 1e-9);
        }
    }
    println!("108 differences, max force error {max_error:e} N");
    assert!(max_error < 2e-7)
}

#[test]
fn moving_plane_predictor_and_nonpenetration_are_separate() {
    let mut q = one();
    q.state.vertices[1].position_m = [1., 0., 0.];
    q.motion.gravity_m_s2 = [0.; 3];
    q.motion.max_kinetic_j = 10000.;
    q.motion.steps = 1;
    q.motion.plane = Some(Plane {
        id: "floor".into(),
        point_m: [0., 0., -0.11],
        normal: [0., 0., 1.],
        velocity_m_s: [0., 0., 200.],
        thickness_m: 0.01,
    });
    let r = simulate(q).unwrap();
    let s = &r.samples[0];
    near(s.predicted_penetration_m, 0.1, 1e-12);
    near(s.first_crossing_s.unwrap(), 0.0005, 1e-12);
    assert_eq!(s.contact_starts, 3);
    assert_eq!(s.contact_count, 3);
    assert!(s.max_penetration_m < 1e-10);
    for p in &r.state.vertices {
        near(p.position_m[2], 0.1, 1e-12)
    }
}

fn moving_patch() -> Request {
    let mut q = patch(1);
    q.motion.dt_s = 0.0005;
    q.motion.steps = 60;
    q.motion.gravity_m_s2 = [0., 0., -9.81];
    q.motion.attachments = (0..2)
        .map(|i| Attachment {
            id: format!("pin{i}"),
            vertex_id: format!("v{i}"),
            target_m: q.state.vertices[i].position_m,
            velocity_m_s: [0.; 3],
            spring_n_m: None,
        })
        .collect();
    q.motion.attachments.push(Attachment {
        id: "tether".into(),
        vertex_id: "v2".into(),
        target_m: [0., 1., 0.01],
        velocity_m_s: [0.; 3],
        spring_n_m: Some(12.),
    });
    q.motion.links.push(Link {
        id: "hem".into(),
        a: "v2".into(),
        b: "v3".into(),
        rest_length_m: 1.,
        compliance_m_n: 0.,
    });
    q
}

#[test]
fn json_resume_preserves_motion_ids_pins_and_links() {
    let mut q = moving_patch();
    let full = simulate(q.clone()).unwrap();
    q.motion.steps = 30;
    let half = simulate(q.clone()).unwrap();
    q.state = serde_json::from_slice(&serde_json::to_vec(&half.state).unwrap()).unwrap();
    let resumed = simulate(q.clone()).unwrap();
    assert_eq!(full.state, resumed.state);
    assert!(full.state.vertices[2].position_m[2] < 0.);
    assert_eq!(full.evaluation.elements.faces[0].uv_ids, q.faces[0].uv_ids);
    assert_eq!(full.motion.links[0].id, "hem");
    assert!(full
        .samples
        .iter()
        .all(|s| s.max_pin_drift_m == 0. && s.max_link_residual_m < 1e-10));
    q.revision = "stale".into();
    assert!(simulate(q).is_err());
}

#[test]
fn invalid_charts_topology_materials_and_work_refuse() {
    let mut q = patch(1);
    q.faces[0].chart_m[1] = q.faces[0].chart_m[2];
    assert!(simulate(q).is_err());
    let mut q = patch(1);
    q.faces[1].uv_ids[1] = "uv0".into();
    assert!(simulate(q).is_err());
    let mut q = one();
    q.state.vertices[1].position_m = [0., 0., 0.];
    assert!(simulate(q).is_err());
    let mut q = one();
    q.materials[0].warp_n_m = -1.;
    assert!(simulate(q).is_err());
    let mut q = one();
    q.motion.steps = 257;
    assert!(simulate(q).is_err());
    let mut q = one();
    q.motion.loads_n.insert("missing".into(), [0.; 3]);
    assert!(simulate(q).is_err());
    let mut q = moving_patch();
    q.motion.attachments[0].target_m[0] = 0.1;
    assert!(simulate(q).is_err());
}

#[test]
fn stitched_duplicate_boundaries_allow_zero_rest_gap_and_stay_distinct() {
    let mut q = patch(1);
    let original = q.state.vertices.clone();
    for mut v in original {
        v.id = format!("right-{}", v.id);
        v.position_m[0] += 1.;
        v.velocity_m_s[0] = 0.2;
        q.state.vertices.push(v);
    }
    let original = q.faces.clone();
    for mut f in original {
        f.id = format!("right-{}", f.id);
        f.vertices = f.vertices.map(|v| format!("right-{v}"));
        f.uv_ids = f.uv_ids.map(|u| format!("right-{u}"));
        q.faces.push(f);
    }
    q.motion.gravity_m_s2 = [0.; 3];
    q.motion.steps = 8;
    q.motion.dt_s = 0.000125;
    for (left, right) in [("v1", "right-v0"), ("v3", "right-v2")] {
        q.motion.links.push(Link {
            id: format!("seam-{left}"),
            a: left.into(),
            b: right.into(),
            rest_length_m: 0.,
            compliance_m_n: 0.,
        });
    }
    let r = simulate(q).unwrap();
    assert_eq!(r.state.vertices.len(), 8);
    assert_eq!(r.evaluation.elements.faces.len(), 4);
    assert!(r
        .samples
        .iter()
        .all(|step| step.max_link_residual_m < 1e-10));
}

#[test]
fn rigid_rest_and_an_equivalent_rotated_material_chart() {
    let mut q = patch(2);
    for v in &mut q.state.vertices {
        let [x, y, _] = v.position_m;
        v.position_m = [1., y - 1., -x + 3.];
    }
    let r = simulate(q).unwrap();
    assert!(r.evaluation.energy_j < 1e-24);
    let mut q = one();
    let a = simulate(q.clone()).unwrap().evaluation;
    let angle = 0.713_f64;
    let (s, c) = angle.sin_cos();
    q.materials[0].grain_rad += angle;
    q.faces[0].chart_m = q.faces[0]
        .chart_m
        .map(|[x, y]| [x * c - y * s, x * s + y * c]);
    let b = simulate(q).unwrap().evaluation;
    near(a.energy_j, b.energy_j, 1e-11);
    for (x, y) in a
        .gradient_n
        .iter()
        .flatten()
        .zip(b.gradient_n.iter().flatten())
    {
        near(*x, *y, 1e-10)
    }
}

#[test]
fn stepping_uses_same_degeneracy_threshold_as_topology() {
    let mut q = one();
    q.state.vertices[0].position_m = [0., 0., 0.];
    q.state.vertices[1].position_m = [1., 0., 0.];
    q.state.vertices[2].position_m = [-1., 5e-12, 0.];
    q.state.vertices[2].velocity_m_s = [0., -1.5e-9, 0.];
    q.motion.dt_s = 0.001;
    q.motion.steps = 1;
    q.motion.gravity_m_s2 = [0.; 3];
    q.motion.attachments = q
        .state
        .vertices
        .iter()
        .map(|v| Attachment {
            id: format!("pin-{}", v.id),
            vertex_id: v.id.clone(),
            target_m: v.position_m,
            velocity_m_s: v.velocity_m_s,
            spring_n_m: None,
        })
        .collect();
    // Third edge length is 2 m, so doubled area threshold is 4e-12.
    // Stepping from height 5e-12 to ~3.5e-12 must be rejected just like Topology::new.
    assert!(simulate(q).is_err());
}

#[test]
fn plane_gap_normalizes_near_unit_normal_like_xpbd() {
    let mut q = one();
    q.state.vertices[0].position_m = [0., 0., 10.001];
    q.state.vertices[1].position_m = [1., 0., 10.001];
    q.state.vertices[2].position_m = [0., 1., 10.001];
    q.faces[0].chart_m = [[0., 0.], [1., 0.], [0., 1.]];
    q.motion.dt_s = 0.001;
    q.motion.steps = 1;
    q.motion.damping_per_s = 0.;
    q.motion.gravity_m_s2 = [0., 0., -2000.];
    q.motion.max_kinetic_j = 1000.;
    q.motion.max_penetration_m = 1e-10;
    q.motion.plane = Some(Plane {
        id: "thick-floor".into(),
        point_m: [0., 0., 0.],
        normal: [0., 0., 0.999_999_999_5],
        velocity_m_s: [0.; 3],
        thickness_m: 10.,
    });
    let first = simulate(q.clone()).unwrap();
    assert_eq!(first.samples[0].contact_count, 3);
    q.state = first.state;
    // Resuming with the normalized-plane contact state must pass overlap validation.
    let second = simulate(q).unwrap();
    assert_eq!(second.samples[0].contact_count, 3);

    // Also verify the opposite side (>1 normal length) still counts contacts.
    let mut q_over = one();
    q_over.state.vertices[0].position_m = [0., 0., 10.001];
    q_over.state.vertices[1].position_m = [1., 0., 10.001];
    q_over.state.vertices[2].position_m = [0., 1., 10.001];
    q_over.faces[0].chart_m = [[0., 0.], [1., 0.], [0., 1.]];
    q_over.motion.dt_s = 0.001;
    q_over.motion.steps = 1;
    q_over.motion.damping_per_s = 0.;
    q_over.motion.gravity_m_s2 = [0., 0., -2000.];
    q_over.motion.max_kinetic_j = 1000.;
    q_over.motion.max_penetration_m = 1e-10;
    q_over.motion.plane = Some(Plane {
        id: "thick-floor".into(),
        point_m: [0., 0., 0.],
        normal: [0., 0., 1.000_000_000_5],
        velocity_m_s: [0.; 3],
        thickness_m: 10.,
    });
    let over = simulate(q_over).unwrap();
    assert_eq!(over.samples[0].contact_count, 3);
}
