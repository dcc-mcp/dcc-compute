use dcc_compute_mesh::{
    decimate::{decimate, Request},
    Face, Object, Vertex,
};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/mesh/decimate.json")).unwrap()
}
#[test]
fn planar_reduction_preserves_locked_ids_surface_and_source() {
    let q = fixture();
    let before = serde_json::to_value(&q).unwrap();
    let r = decimate(q.clone()).unwrap();
    assert_eq!(r.after.faces, 24);
    assert_eq!(r.stop_reason, "target_reached");
    assert_eq!(r.vertex_map.len(), 25);
    assert_eq!(r.face_map.values().flatten().count(), 24);
    assert!(r.sampled_deviation.max_m < 1e-10);
    assert!(r.after.min_angle_deg > 0.0);
    for v in &q.object.vertices {
        if r.locked_vertices.contains(&v.id) {
            let result = r.object.vertices.iter().find(|p| p.id == v.id).unwrap();
            assert_eq!(result.position, v.position)
        }
    }
    assert!(r.locked_vertices.contains("v6") && r.locked_vertices.contains("v7"));
    assert_eq!(before, serde_json::to_value(&q).unwrap());
    assert_eq!(
        serde_json::to_value(r).unwrap(),
        serde_json::to_value(decimate(q).unwrap()).unwrap()
    )
}
fn octa() -> Request {
    let mut r = fixture();
    r.object = Object {
        id: "round".into(),
        transform_determinant: 1.,
        vertices: [
            [1., 0., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ]
        .into_iter()
        .enumerate()
        .map(|(i, position)| Vertex {
            id: i.to_string(),
            position,
        })
        .collect(),
        faces: (0..4)
            .flat_map(|i| [[i, (i + 1) % 4, 4], [(i + 1) % 4, i, 5]])
            .enumerate()
            .map(|(i, vertices)| Face {
                id: i.to_string(),
                vertices,
                component_id: None,
                corner_normals: None,
            })
            .collect(),
    };
    r.protected_edges.clear();
    r.feature_angle_deg = 180.;
    r.target_faces = None;
    r.target_ratio = Some(0.5);
    r
}
#[test]
fn measured_surface_error_is_independent_of_qem_cost() {
    let mut r = octa();
    assert_eq!(
        decimate(r.clone()).unwrap().stop_reason,
        "sampled_error_limit"
    );
    r.max_deviation_m = None;
    let out = decimate(r).unwrap();
    assert_eq!(out.after.faces, 4);
    assert!(out.after.signed_volume_m3.unwrap() > 0. && out.sampled_deviation.max_m > 0.)
}
#[test]
fn invalid_topology_and_unsupported_attributes_are_rejected() {
    let mut r = fixture();
    r.object.faces[0].corner_normals = Some([[0., 0., 1.]; 3]);
    assert!(decimate(r).is_err());
    let mut r = fixture();
    r.object.faces[0].vertices = [0, 0, 0];
    assert!(decimate(r).is_err());
    let mut r = fixture();
    r.object.faces.push(Face {
        id: "unique".into(),
        vertices: [6, 7, 15],
        component_id: None,
        corner_normals: None,
    });
    assert!(decimate(r).is_err());
    let mut r = fixture();
    r.face_materials.insert("f0".into(), "metal".into());
    assert!(decimate(r).is_err());
}
#[test]
fn material_edges_and_disconnected_islands_remain_separate() {
    let mut q = fixture();
    for v in q.object.vertices.clone() {
        q.object.vertices.push(Vertex {
            id: format!("copy-{}", v.id),
            position: [v.position[0] + 10., v.position[1], 0.],
        });
    }
    for f in q.object.faces.clone() {
        q.object.faces.push(Face {
            id: format!("copy-{}", f.id),
            vertices: f.vertices.map(|i| i + 25),
            ..f
        })
    }
    for f in &q.object.faces {
        q.face_materials.insert(
            f.id.clone(),
            if f.vertices.contains(&12) {
                "trim"
            } else {
                "panel"
            }
            .into(),
        );
    }
    q.target_faces = Some(42);
    let r = decimate(q).unwrap();
    assert_eq!(r.after.faces, r.face_materials.len());
    assert!(r.after.faces < 64);
    assert!(r.locked_vertices.contains("v11"));
    for (src, dst) in r.vertex_map {
        assert_eq!(src.starts_with("copy-"), dst.starts_with("copy-"))
    }
}

#[test]
fn serialized_request_contains_only_the_selected_target() {
    let mut q = fixture();
    let count = serde_json::to_value(&q).unwrap();
    assert_eq!(count["target_faces"], q.target_faces.unwrap());
    assert!(count.get("target_ratio").is_none());

    q.target_faces = None;
    q.target_ratio = Some(0.5);
    let ratio = serde_json::to_value(&q).unwrap();
    assert!(ratio.get("target_faces").is_none());
    assert_eq!(ratio["target_ratio"], 0.5);
    let decoded: Request = serde_json::from_value(ratio).unwrap();
    assert_eq!(decoded.target_faces, None);
    assert_eq!(decoded.target_ratio, Some(0.5));
}
