use dcc_compute_mesh::reference_projection::{
    project_contours, MaskSpec, ReferenceProjectionInput,
};
fn fixture() -> ReferenceProjectionInput {
    serde_json::from_str(include_str!(
        "../../../examples/mesh/reference-contour.json"
    ))
    .unwrap()
}
#[test]
fn extra_two_columns_are_observed_with_stable_ownership() {
    let mut q = fixture();
    let r = project_contours(q.clone()).unwrap();
    assert_eq!((r.extra.pixel_count, r.missing.pixel_count), (16, 0));
    let c = r.contour.unwrap();
    assert_eq!(c.candidate_to_reference.max_px, Some(2.));
    assert_eq!(c.reference_to_candidate.max_px, Some(2.));
    let i = 8 * 16 + 13;
    assert_eq!(c.discrepancy[i], Some(1));
    assert!((c.depth[i].unwrap() - 100.).abs() < 1e-9);
    assert_eq!(c.visible[c.visible_face_index[i].unwrap()].face_id, "A");
    q.reference_mask = MaskSpec::Bboxes {
        boxes: vec![[4, 4, 14, 12]],
    };
    assert_eq!(
        project_contours(q)
            .unwrap()
            .contour
            .unwrap()
            .candidate_to_reference
            .max_px,
        Some(0.)
    );
}
#[test]
fn uncertain_and_masked_samples_are_not_zero_error() {
    let mut q = fixture();
    q.occluded_mask = Some(MaskSpec::Bboxes {
        boxes: vec![[11, 0, 16, 16]],
    });
    let r = project_contours(q.clone()).unwrap();
    assert_eq!(r.extra.pixel_count, 0);
    let c = r.contour.unwrap();
    assert_eq!(c.discrepancy[8 * 16 + 13], None);
    assert_eq!(c.candidate_to_reference.pixels[8 * 16 + 10], None);
    q.camera_calibrated = false;
    assert!(project_contours(q.clone()).unwrap().contour.is_none());
    q.camera = None;
    assert!(project_contours(q).unwrap().contour.is_none());
}
#[test]
fn empty_candidate_does_not_invent_a_surface() {
    let mut q = fixture();
    q.candidate_faces.clear();
    let r = project_contours(q).unwrap();
    assert_eq!(r.missing.pixel_count, 64);
    let c = r.contour.unwrap();
    assert_eq!(c.reference_to_candidate.mean_px, None);
    assert!(c.visible.is_empty())
}
