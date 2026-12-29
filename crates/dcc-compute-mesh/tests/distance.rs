use dcc_compute_mesh::distance::{distances, Request};
use dcc_compute_mesh::{Face, Unit, Vertex};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/mesh/distance.json")).unwrap()
}
#[test]
fn folded_nearby_sheet_is_outside_radius_and_named_barriers_disconnect() {
    let mut q = fixture();
    let report = distances(q.clone()).unwrap();
    let tip = report.vertices.iter().find(|v| v.id == "e0").unwrap();
    assert!(!tip.selected);
    assert!((tip.distance_m.unwrap() - 4.01).abs() < 1e-12);
    q.blocked_vertices = vec!["c0".into(), "c1".into()];
    assert_eq!(distances(q.clone()).unwrap().reachable, 4);
    q.sources.push("c0".into());
    assert!(distances(q).is_err())
}
#[test]
fn component_filter_units_sources_and_topology() {
    let mut q = fixture();
    q.unit = Unit::Centimeters;
    q.component_id = Some("front".into());
    q.sources.push("c0".into());
    q.sources.reverse();
    let r = distances(q.clone()).unwrap();
    assert_eq!(r.vertices[2].source_id.as_deref(), Some("a0"));
    assert_eq!(r.vertices[2].distance_m, Some(0.01));
    assert!(r.vertices[6].distance_m.is_none());
    q.object.faces[0].vertices = [0, 0, 0];
    assert!(distances(q).is_err());
}
fn strip(count: usize, bent: bool) -> Request {
    let mut q = fixture();
    q.compare_heat = true;
    q.sources = vec!["0-0".into(), "0-1".into()];
    q.object.vertices.clear();
    q.object.faces.clear();
    for i in 0..=count {
        let u = i as f64 / count as f64;
        for j in 0..2 {
            let y = j as f64 / count as f64;
            let position = if bent {
                [u.cos(), y, u.sin()]
            } else {
                [u, y, 0.]
            };
            q.object.vertices.push(Vertex {
                id: format!("{i}-{j}"),
                position,
            })
        }
        if i > 0 {
            let a = 2 * i - 2;
            for t in [[a, a + 2, a + 1], [a + 1, a + 2, a + 3]] {
                q.object.faces.push(Face {
                    id: q.object.faces.len().to_string(),
                    component_id: None,
                    corner_normals: None,
                    vertices: t,
                })
            }
        }
    }
    q
}
#[test]
fn analytic_patch_and_unwrapped_unit_cylinder() {
    for bent in [false, true] {
        let mut previous = 1.;
        for n in [4, 8, 16] {
            let r = distances(strip(n, bent)).unwrap();
            let max = r
                .vertices
                .iter()
                .enumerate()
                .map(|(i, v)| (v.distance_m.unwrap() - (i / 2) as f64 / n as f64).abs())
                .fold(0., f64::max);
            let heat_max = r
                .vertices
                .iter()
                .enumerate()
                .map(|(i, v)| (v.heat_m.unwrap() - (i / 2) as f64 / n as f64).abs())
                .fold(0., f64::max);
            for heat in [false, true] {
                let mut abs = vec![];
                let mut rel = vec![];
                for (i, v) in r.vertices.iter().enumerate().skip(2) {
                    let exact = (i / 2) as f64 / n as f64;
                    let observed = if heat { v.heat_m } else { v.distance_m }.unwrap();
                    abs.push((exact - observed).abs());
                    rel.push((exact - observed).abs() / exact);
                }
                print_metrics(
                    &format!("cylinder={bent} divisions={n} heat={heat}"),
                    &mut abs,
                    &mut rel,
                );
            }
            assert!(heat_max < 0.1, "{heat_max}");
            if bent {
                assert!(max < previous);
                previous = max
            } else {
                assert!(max < 1e-10)
            }
            assert!(r.heat.unwrap().poisson_relative_residual < 1e-9);
            println!("cylinder={bent} divisions={n} max_m={max} heat_max_m={heat_max}")
        }
    }
}
#[test]
fn unknown_edge_and_cut_heat_refuse() {
    let mut q = fixture();
    q.blocked_edges = vec![["a0".into(), "e0".into()]];
    assert!(distances(q.clone()).is_err());
    q.blocked_edges = vec![["a0".into(), "a1".into()]];
    q.compare_heat = true;
    assert!(distances(q).is_err())
}

// Unit hemisphere with one north-pole seed. Meridians are great circles.
#[test]
fn spherical_distance_errors_against_polar_angle() {
    let mut previous = 1.;
    for levels in [4, 8, 16] {
        let mut q = fixture();
        q.object.vertices = vec![Vertex {
            id: "N".into(),
            position: [0., 0., 1.],
        }];
        q.object.faces.clear();
        q.sources = vec!["N".into()];
        q.compare_heat = true;
        let width = levels * 4;
        let mut exact = vec![0.];
        for k in 0..levels {
            let angle = std::f64::consts::FRAC_PI_2 * (k + 1) as f64 / levels as f64;
            for j in 0..width {
                let phi = std::f64::consts::TAU * j as f64 / width as f64;
                q.object.vertices.push(Vertex {
                    id: format!("{k}-{j}"),
                    position: [
                        angle.sin() * phi.cos(),
                        angle.sin() * phi.sin(),
                        angle.cos(),
                    ],
                });
                exact.push(angle);
                let a = 1 + k * width + j;
                let b = 1 + k * width + (j + 1) % width;
                let tris = if k == 0 {
                    vec![[0, a, b]]
                } else {
                    vec![[a - width, a, b], [a - width, b, b - width]]
                };
                for vertices in tris {
                    q.object.faces.push(Face {
                        id: q.object.faces.len().to_string(),
                        component_id: None,
                        vertices,
                        corner_normals: None,
                    })
                }
            }
        }
        let r = distances(q).unwrap();
        for heat in [false, true] {
            let mut errors = vec![];
            let mut relative = vec![];
            for (v, &target) in r.vertices.iter().zip(&exact).skip(1) {
                let d = if heat {
                    v.heat_m.unwrap()
                } else {
                    v.distance_m.unwrap()
                };
                errors.push((target - d).abs());
                relative.push((target - d).abs() / target);
            }
            print_metrics(
                &format!("levels={levels} heat={heat}"),
                &mut errors,
                &mut relative,
            );
            let max = *errors.last().unwrap();
            assert!(max < 0.12);
            if !heat {
                assert!(max < previous);
                previous = max
            }
        }
    }
}

#[test]
fn extremely_thin_triangle_cannot_claim_spurious_convergence() {
    let mut q = fixture();
    q.compare_heat = true;
    q.object.vertices.truncate(3);
    q.object.vertices[1].position = [1., 0., 0.];
    q.object.vertices[2].position = [1., 1e-8, 0.];
    q.object.faces.truncate(1);
    q.object.faces[0].vertices = [0, 1, 2];
    let failure = distances(q.clone()).unwrap_err();
    assert!(failure.contains("residual"), "{failure}");
    q.compare_heat = false;
    assert_eq!(distances(q).unwrap().reachable, 3);
}

fn square(width: usize) -> Request {
    let mut q = fixture();
    q.compare_heat = true;
    q.sources = vec!["0".into()];
    q.object.vertices.clear();
    q.object.faces.clear();
    for y in 0..width {
        for x in 0..width {
            let v = y * width + x;
            q.object.vertices.push(Vertex {
                id: v.to_string(),
                position: [x as f64, y as f64, 0.],
            });
            if y != 0 && x != 0 {
                let a = v - width - 1;
                for triangle in [[a, a + 1, a + width], [a + 1, v, a + width]] {
                    q.object.faces.push(Face {
                        id: q.object.faces.len().to_string(),
                        component_id: None,
                        corner_normals: None,
                        vertices: triangle,
                    })
                }
            }
        }
    }
    q
}

#[test]
fn diffusion_reaches_the_far_side_of_a_patch_before_normalization() {
    for n in [20, 24, 30] {
        let report = distances(square(n)).unwrap();
        let d = report.heat.unwrap();
        assert!(d.diffusion_relative_residual <= 1e-10);
        assert!(d.poisson_relative_residual <= 1e-10);
        let corner = &report.vertices[n * n - 1];
        let exact = (n - 1) as f64 * 2_f64.sqrt();
        let heat = corner.heat_m.unwrap();
        println!("square={n} heat={heat:.6} exact={exact:.6} diagnostics={d:?}");
        assert!((heat / exact - 1.).abs() < 0.05);
        assert_eq!(corner.distance_m.unwrap(), 2. * (n - 1) as f64);
    }
}

fn print_metrics(label: &str, absolute: &mut [f64], relative: &mut [f64]) {
    for (kind, values) in [("absolute_m", absolute), ("relative", relative)] {
        values.sort_by(f64::total_cmp);
        let n = values.len();
        println!(
            "{label} {kind} p50={} p95={} max={}",
            values[n.div_ceil(2) - 1],
            values[(95 * n).div_ceil(100) - 1],
            values[n - 1]
        );
    }
}

fn profile_source_updates(heat: bool) {
    use std::time::Instant;
    let mut grid = square(30);
    grid.compare_heat = heat;
    let mut samples = Vec::new();
    for i in 0..=30 {
        let mut request = grid.clone();
        request.sources = vec![((i * 7 % 30) * 30).to_string()];
        let now = Instant::now();
        let report = distances(request).unwrap();
        let elapsed = now.elapsed().as_secs_f64() * 1000.;
        assert_eq!(report.reachable, 900);
        assert_eq!(report.heat.is_some(), heat);
        if i == 0 {
            println!("heat={heat} first_ms={elapsed:.4}");
        } else {
            samples.push(elapsed);
        }
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "heat={heat} p50_ms={:.4} p95_ms={:.4}",
        samples[14], samples[28]
    );
}

#[test]
#[ignore = "release profile in a separate process"]
fn edge_update_profile() {
    profile_source_updates(false);
}

#[test]
#[ignore = "release profile in a separate process"]
fn heat_update_profile() {
    profile_source_updates(true);
}
