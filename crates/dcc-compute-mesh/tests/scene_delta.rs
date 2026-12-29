use dcc_compute_mesh::scene::{evaluate_scene_bounds, OccurrenceId, SceneBoundsRequest};
fn fixture() -> SceneBoundsRequest {
    serde_json::from_str(include_str!("../../../examples/mesh/scene-bounds.json")).unwrap()
}
#[test]
fn membership_uses_both_sides_of_the_refit() {
    let r = evaluate_scene_bounds(fixture()).unwrap();
    let region = &r.region_results[0];
    assert_eq!(r.refit_matches_rebuild, Some(true));
    assert_eq!(region.occurrence_ids, [OccurrenceId("i0".into())]);
    let delta = region.changes.as_ref().unwrap();
    assert_eq!(delta.entered, [OccurrenceId("i0".into())]);
    assert_eq!(delta.exited, [OccurrenceId("i1".into())]);
    let delta = r.frustum_results[0].changes.as_ref().unwrap();
    assert_eq!(delta.entered, [OccurrenceId("i0".into())]);
    assert!(delta.exited.is_empty())
}
#[test]
fn refuse_missing_before_and_unbounded_batches() {
    let mut q = fixture();
    q.refit = None;
    assert!(evaluate_scene_bounds(q.clone()).is_err());
    q.include_changes = false;
    assert!(evaluate_scene_bounds(q.clone()).is_err());
    q.compare_refit_with_rebuild = false;
    assert!(evaluate_scene_bounds(q.clone()).unwrap().region_results[0]
        .changes
        .is_none());
    q.region_queries = vec![q.region_queries[0].clone(); 4097];
    assert!(evaluate_scene_bounds(q)
        .unwrap_err()
        .contains("batch budget"))
}

#[test]
fn reject_empty_comparisons_and_escaped_id_amplification() {
    let mut q = fixture();
    q.refit.as_mut().unwrap().updates.clear();
    assert!(evaluate_scene_bounds(q).is_err());
    let mut q = fixture();
    q.region_queries.clear();
    q.frustum_queries.clear();
    assert!(evaluate_scene_bounds(q).is_err());
    let mut q = fixture();
    q.occurrences[2].id = OccurrenceId("\u{0001}".repeat(1024));
    q.region_queries = (0..1600)
        .map(|i| {
            let mut query = q.region_queries[0].clone();
            query.id = i.to_string();
            query
        })
        .collect();
    assert!(evaluate_scene_bounds(q)
        .unwrap_err()
        .contains("batch budget"));
}

#[test]
fn incremental_request_preserves_omitted_and_explicit_prototypes() {
    let mut q = fixture();
    let prototype = q.prototypes[0].id.clone();
    let updates = &mut q.refit.as_mut().unwrap().updates;
    updates[0].prototype_id = None;
    updates[1].prototype_id = Some(prototype.clone());
    let wire = serde_json::to_value(&q).unwrap();
    let rows = &wire["refit"]["updates"];
    assert!(rows[0].get("prototype_id").is_none());
    assert_eq!(rows[1]["prototype_id"], prototype.0);
    let decoded: SceneBoundsRequest = serde_json::from_value(wire).unwrap();
    let updates = decoded.refit.unwrap().updates;
    assert_eq!(updates[0].prototype_id, None);
    assert_eq!(updates[1].prototype_id, Some(prototype));

    q.refit = None;
    q.include_changes = false;
    q.compare_refit_with_rebuild = false;
    let wire = serde_json::to_value(&q).unwrap();
    assert!(wire.get("refit").is_none());
    let decoded: SceneBoundsRequest = serde_json::from_value(wire).unwrap();
    assert!(decoded.refit.is_none());
    evaluate_scene_bounds(decoded).unwrap();
}
