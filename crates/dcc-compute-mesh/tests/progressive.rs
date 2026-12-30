use dcc_compute_mesh::{
    decimate::{decimate, Request},
    Face, Vertex,
};
use std::f64::consts::TAU;

fn ring(u: usize, v: usize) -> Request {
    let mut q: Request =
        serde_json::from_str(include_str!("../../../examples/mesh/decimate.json")).unwrap();
    q.object.vertices.clear();
    q.object.faces.clear();
    q.protected_edges.clear();
    q.feature_angle_deg = 180.;
    q.max_collapses = u * v;
    q.target_faces = Some(u * v);
    q.max_deviation_m = None;
    for i in 0..u {
        for j in 0..v {
            let a = TAU * i as f64 / u as f64;
            let b = TAU * j as f64 / v as f64;
            let r = 0.1 + 0.032 * b.cos();
            let id = |x: usize, y: usize| (x % u) * v + y % v;
            q.object.vertices.push(Vertex {
                id: format!("v{}", id(i, j)),
                position: [r * a.cos(), r * a.sin(), 0.032 * b.sin()],
            });
            let [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            for vertices in [[a, b, c], [a, c, d]] {
                q.object.faces.push(Face {
                    id: format!("f{}", q.object.faces.len()),
                    vertices,
                    component_id: None,
                    corner_normals: None,
                });
            }
        }
    }
    q
}

#[test]
fn bounded_large_ring_keeps_ids_and_meets_sample_limit() {
    let mut q = ring(36, 32);
    q.max_deviation_m = Some(0.01);
    q.protected_edges.push(["v1".into(), "v2".into()]);
    let out = decimate(q.clone()).unwrap();
    assert_eq!(out.stop_reason, "target_reached");
    assert_eq!(out.after.faces, 1152);
    assert!(out.sampled_deviation.max_m <= 0.01);
    assert_eq!(out.collapses.len(), 576);
    assert_eq!(out.vertex_map["v1"], "v1");
    assert_eq!(out.face_map.values().flatten().count(), 1152);
    let survivors: std::collections::BTreeSet<_> =
        out.object.vertices.iter().map(|v| &v.id).collect();
    assert!(out.vertex_map.values().all(|v| survivors.contains(v)));
    q.max_deviation_m = Some(0.);
    let out = decimate(q).unwrap();
    assert_eq!(out.stop_reason, "sampled_error_limit");
    assert_eq!(out.after.faces, out.before.faces);
}

#[test]
fn contour_is_optional_deterministic_and_validated() {
    let mut r = ring(16, 12);
    // Independent orthographic support error, with no raster or view reuse.
    let support = |o: &dcc_compute_mesh::Object, i: usize| {
        let (s, c) = (TAU * i as f64 / 128.).sin_cos();
        o.vertices
            .iter()
            .map(|v| v.position[0] * c + v.position[1] * s)
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let base = decimate(r.clone()).unwrap();
    r.silhouette_weight = 8.;
    let first = decimate(r.clone()).unwrap();
    let second = decimate(r.clone()).unwrap();
    assert_eq!(first.after.faces, 192);
    let loss = |o: &dcc_compute_mesh::Object| {
        (0..128)
            .map(|i| (support(&r.object, i) - support(o, i)).abs())
            .sum::<f64>()
    };
    assert!(loss(&first.object) < loss(&base.object));
    assert!(first
        .collapses
        .iter()
        .any(|c| c.silhouette_cost_m2.unwrap() > 0.));
    assert_ne!(
        serde_json::to_value(base.object).unwrap(),
        serde_json::to_value(&first.object).unwrap()
    );
    assert_eq!(
        serde_json::to_value(first).unwrap(),
        serde_json::to_value(second).unwrap()
    );
    for invalid in [-1., f64::NAN, f64::INFINITY, 1e10] {
        r.silhouette_weight = invalid;
        assert!(decimate(r.clone()).is_err());
    }
}

#[test]
fn anchored_targets_preserve_locked_weights_and_positions() {
    let mut q: Request = serde_json::from_str(include_str!(
        "../../../examples/mesh/decimate-attributes.json"
    ))
    .unwrap();
    let skin = q.attributes.as_mut().unwrap().skin.as_mut().unwrap();
    skin.locked_vertices = vec!["v5".into(), "v9".into(), "v10".into()];
    skin.max_deviation_m = 0.2;
    let weights = skin.weights.clone();
    let first = decimate(q.clone()).unwrap();
    assert_eq!(first.after.faces, 18);
    q.allow_locked_targets = true;
    let out = decimate(q.clone()).unwrap();
    assert_eq!(out.stop_reason, "target_reached");
    assert_eq!(out.collapses[0].segment_parameter, 0.);
    assert_eq!(out.collapses[0].removed, "v6");
    let result = out.attributes.unwrap().fields;
    for (k, v) in &result.skin.unwrap().weights {
        assert_eq!(*v, weights[k]);
    }
    for v in &out.object.vertices {
        assert_eq!(
            v.position,
            q.object
                .vertices
                .iter()
                .find(|x| x.id == v.id)
                .unwrap()
                .position
        );
    }
    let surface = result.surface.unwrap();
    for f in &out.object.faces {
        for (&v, c) in f.vertices.iter().zip(&surface.faces[&f.id].corners) {
            let p = out.object.vertices[v].position;
            for (x, u) in p[..2].iter().zip(c.uv[0]) {
                assert!((x / 0.75 + 0.5 - u).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn boundary_is_opt_in_and_cannot_remove_an_island() {
    let mut q: Request =
        serde_json::from_str(include_str!("../../../examples/mesh/decimate.json")).unwrap();
    q.target_faces = Some(31);
    q.protected_edges = vec![["v0".into(), "v1".into()]];
    assert_eq!(decimate(q.clone()).unwrap().after.faces, 32);
    q.simplify_boundary = true;
    let out = decimate(q.clone()).unwrap();
    assert_eq!(out.after.faces, 31);
    assert_eq!(out.vertex_map["v0"], "v0");
    assert_eq!(out.vertex_map["v1"], "v1");
    q.object.faces.truncate(1);
    q.object.faces[0].vertices = [0, 1, 2];
    q.object.vertices.truncate(3);
    q.object.vertices[2].position[1] += 1.;
    q.protected_edges.clear();
    let mut tri = q.object.faces[0].clone();
    tri.id = "detached".into();
    tri.vertices = [3, 4, 5];
    q.object.faces.push(tri);
    for mut v in q.object.vertices.clone() {
        v.position[2] += 1.;
        v.id.push('b');
        q.object.vertices.push(v);
    }
    q.target_faces = Some(1);
    let out = decimate(q).unwrap();
    assert_eq!(out.stop_reason, "topology_or_protection");
    assert_eq!(out.after.faces, 2);
}

#[test]
fn large_skinned_grid_transfers_every_surviving_record() {
    let mut q: Request = serde_json::from_str(include_str!(
        "../../../examples/mesh/decimate-attributes.json"
    ))
    .unwrap();
    let original = q.clone();
    let fields = q.attributes.as_mut().unwrap();
    let skin = fields.skin.as_mut().unwrap();
    let surface = fields.surface.as_mut().unwrap();
    let source = original.attributes.as_ref().unwrap();
    for copy in 1..33 {
        let offset = q.object.vertices.len();
        for mut v in original.object.vertices.clone() {
            let id = format!("{}-{copy}", v.id);
            skin.weights.insert(
                id.clone(),
                source.skin.as_ref().unwrap().weights[&v.id].clone(),
            );
            v.id = id;
            v.position[1] += copy as f64;
            q.object.vertices.push(v);
        }
        for mut f in original.object.faces.clone() {
            let id = format!("{}-{copy}", f.id);
            surface.faces.insert(
                id.clone(),
                source.surface.as_ref().unwrap().faces[&f.id].clone(),
            );
            q.face_materials.insert(id.clone(), "plate".into());
            f.id = id;
            f.vertices = f.vertices.map(|j| j + offset);
            q.object.faces.push(f);
        }
    }
    // Use bind poses here so widely separated copies undergo the same transform.
    for p in &mut skin.poses {
        p.joint_world = skin.joints.iter().map(|j| j.bind).collect();
    }
    q.max_collapses = 33;
    q.target_faces = Some(528);
    let out = decimate(q).unwrap();
    assert_eq!(out.before.faces, 594);
    assert_eq!(out.stop_reason, "target_reached");
    assert_eq!(out.after.faces, 528);
    let report = out.attributes.unwrap();
    assert_eq!(report.fields.surface.unwrap().faces.len(), 528);
    assert_eq!(
        report.fields.skin.unwrap().weights.len(),
        out.after.vertices
    );
    assert!(report
        .quality
        .poses
        .iter()
        .all(|p| p.deviation.max_m < 1e-8));
}

#[test]
fn levels_match_independent_solves_and_reject_invalid_targets() {
    use dcc_compute_mesh::decimate::decimate_levels;
    let mut q = ring(12, 8);
    q.target_faces = None;
    q.target_ratio = Some(0.5);
    let budgets = [112, 152, 96];
    let levels = decimate_levels(&q, &budgets).unwrap();
    for (&budget, out) in budgets.iter().zip(levels) {
        let mut single = q.clone();
        single.target_faces = Some(budget);
        single.target_ratio = None;
        let expected = decimate(single).unwrap();
        assert_eq!(
            serde_json::to_vec(&out).unwrap(),
            serde_json::to_vec(&expected).unwrap()
        );
    }
    assert_eq!(q.target_ratio, Some(0.5));
    for invalid in [
        &[][..],
        &[0],
        &[112, 112],
        &[193],
        &[5, 6, 7, 8, 9, 10, 11, 12, 13],
    ] {
        assert!(decimate_levels(&q, invalid).is_err());
    }
}
#[test]
fn shape_preference_preserves_limits_and_remains_opt_in() {
    let mut q = ring(16, 12);
    let plain = decimate(q.clone()).unwrap();
    assert!(plain.collapses.iter().all(|x| x.shape_cost_m2.is_none()));
    q.shape_weight = 30.;
    let out = decimate(q.clone()).unwrap();
    assert_eq!(out.after.faces, 192);
    assert!(out.collapses.iter().any(|c| c.shape_cost_m2.unwrap() > 0.));
    assert_eq!(
        serde_json::to_vec(&out).unwrap(),
        serde_json::to_vec(&decimate(q.clone()).unwrap()).unwrap()
    );
    for value in [-1., 101., f64::NAN] {
        q.shape_weight = value;
        assert!(decimate(q.clone()).is_err());
    }
}
