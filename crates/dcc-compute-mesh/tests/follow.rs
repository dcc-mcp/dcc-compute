use dcc_compute_mesh::{
    follow::{follow, Request},
    Unit,
};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/mesh/follow.json")).unwrap()
}

#[test]
fn stable_corner_ids_survive_reindexing_and_keep_metric_offsets() {
    let mut r = fixture();
    let result = follow(r.clone()).unwrap();
    assert!(result.complete);
    assert_eq!(result.attached, 2);
    assert_eq!(result.rows[0].position_m.unwrap(), [0.3, 0.5, 0.2]);
    assert!((result.rows[1].position_m.unwrap()[2] - 0.205).abs() < 1e-14);
    assert_eq!(result.rows[0].normal, Some([0., 0., 1.]));
    r.object.vertices.rotate_left(1);
    r.object.faces[0].vertices = [0, 1, 2];
    assert_eq!(
        serde_json::to_vec(&result).unwrap(),
        serde_json::to_vec(&follow(r.clone()).unwrap()).unwrap()
    );
    r.unit = Unit::Millimeters;
    let root = follow(r).unwrap().rows[1].position_m.unwrap();
    assert!((root[2] - 0.025).abs() < 1e-14);
}

#[test]
fn bending_moves_the_anchor_and_the_signed_normal() {
    let mut r = fixture();
    r.object.vertices[0].position = [0., 0., 120.];
    let r = follow(r).unwrap();
    let a = r.rows[0].position_m.unwrap();
    assert!((a[2] - 0.7).abs() < 1e-14);
    assert_eq!(r.rows[1].normal.unwrap(), [0., -1., 0.]);
    assert!((r.rows[1].position_m.unwrap()[1] + 0.005).abs() < 1e-14);
}

#[test]
fn no_reprojection_on_unresolved_faces() {
    let mut r = fixture();
    let mut lost = r.binding.anchors[0].clone();
    lost.id = "removed".into();
    lost.face_id = "gone".into();
    r.binding.anchors.push(lost);
    r.binding.anchors[1].vertex_ids[2] = "replacement".into();
    let partial = follow(r.clone()).unwrap();
    assert!(!partial.complete);
    assert_eq!(partial.attached, 1);
    assert_eq!(partial.rows[1].status, "changed_corners");
    assert_eq!(partial.rows[2].status, "missing_face");
    assert!(partial.rows[1].position_m.is_none() && partial.rows[2].normal.is_none());
    r.object.faces[0].vertices.reverse();
    let reversed = follow(r).unwrap();
    assert_eq!(reversed.rows[0].status, "reversed_winding");
    assert_eq!(reversed.attached, 0);
}

#[test]
fn invalid_coordinates_stale_revisions_and_duplicate_ids_fail() {
    #[track_caller]
    fn reject(f: fn(&mut Request)) {
        let mut q = fixture();
        f(&mut q);
        assert!(follow(q).is_err());
    }
    reject(|q| q.binding.topology_revision = "old".into());
    reject(|q| q.binding.bind_revision.clear());
    reject(|q| q.object.id = "another".into());
    reject(|q| q.time_s = f64::NAN);
    reject(|q| q.binding.anchors[1].id = "sticker".into());
    reject(|q| q.binding.anchors[0].face_id.clear());
    reject(|q| q.binding.anchors[1].barycentric = [-0.2, 0.7, 0.5]);
    reject(|q| q.binding.anchors[0].barycentric = [0.2, 0.5, 0.4]);
    reject(|q| q.binding.anchors[0].normal_offset_m = f64::NAN);
    reject(|q| q.binding.anchors[0].vertex_ids[2] = "B".into());
    reject(|q| q.object.vertices[1].position = q.object.vertices[2].position);
    reject(|q| q.object.faces[0].vertices[2] = 3);
}

fn adjacent_triangles() -> Request {
    let mut q = fixture();
    q.object.vertices.push(dcc_compute_mesh::Vertex {
        id: "D".into(),
        position: [100., 100., 20.],
    });
    let mut adjacent = q.object.faces[0].clone();
    adjacent.id = "neighbor".into();
    adjacent.vertices = [2, 3, 0];
    q.binding.anchors[1].face_id = adjacent.id.clone();
    q.binding.anchors[1].vertex_ids = ["D", "C", "B"].map(String::from);
    q.object.faces.push(adjacent);
    q
}

#[test]
fn reversing_either_connected_face_only_invalidates_its_own_anchor() {
    let q = adjacent_triangles();
    let reference = follow(q.clone()).unwrap();
    assert!(reference.complete);
    for flipped in 0..2 {
        let mut frame = q.clone();
        frame.object.faces[flipped].vertices.reverse();
        let report = follow(frame).unwrap();
        assert!(!report.complete);
        assert_eq!(report.attached, 1);
        let blocked = &report.rows[flipped];
        assert_eq!(blocked.status, "reversed_winding");
        assert!(blocked.position_m.is_none() && blocked.normal.is_none());
        let other = 1 - flipped;
        assert_eq!(report.rows[other].status, "attached");
        assert_eq!(
            report.rows[other].position_m,
            reference.rows[other].position_m
        );
        assert_eq!(report.rows[other].normal, reference.rows[other].normal);
    }
}

#[test]
fn strict_edit_winding_and_nonmanifold_guards_remain_in_force() {
    use dcc_compute_mesh::remesh;
    let mut q = adjacent_triangles();
    let mut edit: remesh::Request =
        serde_json::from_str(include_str!("../../../examples/mesh/remesh.json")).unwrap();
    edit.object = q.object.clone();
    edit.unit = q.unit;
    edit.revision.clone_from(&q.revision);
    edit.selected_faces = q.object.faces.iter().map(|f| f.id.clone()).collect();
    edit.protected_edges.clear();
    edit.face_materials.clear();
    remesh::remesh(edit.clone()).unwrap();
    q.object.faces[1].vertices.reverse();
    edit.object = q.object.clone();
    assert_eq!(remesh::remesh(edit).unwrap_err(), "inconsistent winding");

    q.object.vertices.push(dcc_compute_mesh::Vertex {
        id: "E".into(),
        position: [50., 50., 50.],
    });
    let mut extra = q.object.faces[0].clone();
    extra.id = "third".into();
    extra.vertices = [0, 2, 4];
    q.object.faces.push(extra);
    assert_eq!(follow(q).unwrap_err(), "nonmanifold edge");
}
