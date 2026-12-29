use dcc_compute_mesh::remesh::{remesh, Request};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/mesh/remesh.json")).unwrap()
}

#[test]
fn protected_vertices_deviation_and_minimum_angle() {
    let q = fixture();
    let r = remesh(q.clone()).unwrap();
    assert!(!r.operations.is_empty());
    assert!(r.after.min_angle_deg > r.before.min_angle_deg);
    assert!(r.sampled_deviation.max_m < 1e-10);
    assert!((r.before.area_m2 - r.after.area_m2).abs() < 1e-12);
    for id in &r.locked_vertices {
        let point = |o: &dcc_compute_mesh::Object| {
            o.vertices.iter().find(|v| v.id == *id).unwrap().position
        };
        assert_eq!(point(&q.object), point(&r.object))
    }
    assert_eq!(r.source_faces.len(), r.object.faces.len());
    assert_eq!(
        serde_json::to_value(&r).unwrap(),
        serde_json::to_value(remesh(q).unwrap()).unwrap()
    )
}

#[test]
fn narrow_selection_keeps_outside_geometry_and_attributes() {
    let mut q = fixture();
    q.selected_faces = vec!["f2".into()];
    let r = remesh(q.clone()).unwrap();
    assert!(r.operations.is_empty());
    assert_eq!(
        serde_json::to_value(&q.object).unwrap(),
        serde_json::to_value(r.object).unwrap()
    );
    q.selected_faces.push("oops".into());
    assert!(remesh(q).is_err());
    let mut q = fixture();
    q.object.faces[4].corner_normals = Some([[1., 0., 0.]; 3]);
    assert!(remesh(q).is_err());
    let mut q = fixture();
    q.object.faces[4].vertices = [0; 3];
    assert!(remesh(q).is_err());
}
#[test]
fn curved_patch_respects_tight_error_and_material_binding() {
    let mut q = fixture();
    q.object.vertices[12].position[2] = 0.4;
    for f in &q.object.faces {
        q.face_materials.insert(
            f.id.clone(),
            if f.vertices.contains(&0) {
                "trim"
            } else {
                "paint"
            }
            .into(),
        );
    }
    let r = remesh(q.clone()).unwrap();
    assert!(r.sampled_deviation.max_m <= q.max_deviation_m);
    for (id, sources) in &r.source_faces {
        for src in sources {
            assert_eq!(r.face_materials[id], q.face_materials[src])
        }
    }
}

#[test]
fn generated_ids_remain_editable_across_passes() {
    let mut q = fixture();
    q.protected_edges.clear();
    q.object.vertices[12].position = [2., 2., 0.];
    q.target_edge_m = 0.008;
    q.max_operations = 1;
    let pass = remesh(q.clone()).unwrap();
    assert!(pass.after.vertices > pass.before.vertices);
    q.revision = "second".into();
    q.object = pass.object;
    q.selected_faces = q.object.faces.iter().map(|f| f.id.clone()).collect();
    let next = remesh(q).unwrap();
    assert!(next.after.vertices > next.before.vertices);
    assert!(next
        .object
        .vertices
        .iter()
        .any(|v| v.id.starts_with("remesh-1-")));
}
