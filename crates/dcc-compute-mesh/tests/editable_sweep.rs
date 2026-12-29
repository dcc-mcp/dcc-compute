use dcc_compute_mesh::curve_sweep::{editable_sweep, ProfileSpec, SweepRequest};
fn fixture() -> SweepRequest {
    serde_json::from_str(include_str!("../../../examples/mesh/curve-sweep.json")).unwrap()
}

#[test]
fn stable_transport_preserves_unedited_section_ids() {
    let mut input = fixture();
    let r = editable_sweep(input.clone()).unwrap();
    assert!(r.is_clean);
    assert!(!r.metrics.global_self_intersection_checked);
    assert_eq!(
        serde_json::to_value(&r).unwrap(),
        serde_json::to_value(editable_sweep(input.clone()).unwrap()).unwrap()
    );
    input.sections[5].radius *= 1.1;
    let next = editable_sweep(input).unwrap();
    assert_ne!(next.geometry_digest, r.geometry_digest);
    for (i, (old, new)) in r
        .mesh
        .vertex_provenance
        .iter()
        .zip(&next.mesh.vertex_provenance)
        .enumerate()
    {
        assert_eq!(old, new);
        if old.section_id != "ring-5" && !old.is_cap_center {
            assert_eq!(r.mesh.vertices[i], next.mesh.vertices[i]);
        }
    }
}
#[test]
fn reject_unbounded_profile_before_sampling() {
    let mut input = fixture();
    input.profile = ProfileSpec::Circle {
        samples: usize::MAX,
    };
    assert!(editable_sweep(input).unwrap_err().contains("budget"))
}
