use dcc_compute_mesh::rig::{bind, Joint, Request};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/rig/bind.json")).unwrap()
}
#[test]
fn normalized_anchors_rest_and_twist() {
    let input = fixture();
    let r = bind(input.clone()).unwrap();
    assert_eq!(r.status, "inside_convex_reference");
    assert_eq!(
        serde_json::to_value(&r).unwrap(),
        serde_json::to_value(bind(input.clone()).unwrap()).unwrap()
    );
    for (v, row) in input.object.vertices.iter().zip(r.weights) {
        for weights in [row.distance, row.diffused] {
            assert!(weights.iter().all(|x| x.is_finite() && *x >= 0.));
            assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
            for x in v.position {
                let rest = weights.iter().map(|w| x * w).sum::<f64>();
                assert!((rest - x).abs() < 1e-12)
            }
            if v.id == "v6" {
                assert_eq!(weights[2], 1.);
                // 90-degree twist of the anchored upper vertex around the Y axis.
                let [x, _, z] = v.position;
                let new_x = x * (1. - weights[2]) + z * weights[2];
                assert_eq!(new_x, z);
            }
        }
    }
}
#[test]
fn no_weights_on_uncertified_segments_or_invalid_shells() {
    let mut q = fixture();
    q.object.faces.pop();
    let r = bind(q).unwrap();
    assert_eq!(r.status, "unsupported_open_shell");
    assert!(r.weights.is_empty());
    let mut q = fixture();
    q.joints[2].position[1] = 2.;
    let r = bind(q).unwrap();
    assert_eq!(r.status, "outside_or_boundary");
    assert!(r.weights.is_empty());
    let mut q = fixture();
    q.joints[1].parent = Some(q.joints[2].id.clone());
    assert!(bind(q).is_err());
    let mut q = fixture();
    q.object.vertices[0].position = [0., 0., 0.];
    assert_ne!(bind(q).unwrap().status, "inside_convex_reference");
}
#[test]
fn synthetic_biped_and_quadruped_branches() {
    for count in [2, 4] {
        let mut r = fixture();
        for i in 0..count {
            r.joints.push(Joint {
                id: format!("leg{i}"),
                parent: Some("mid".into()),
                position: [
                    if i % 2 == 0 { -0.6 } else { 0.6 },
                    -1.4,
                    if i < 2 { -0.5 } else { 0.5 },
                ],
            })
        }
        let out = bind(r).unwrap();
        assert_eq!(out.bones.len(), count + 2);
        assert!(out.bones.iter().all(|b| b.minimum_plane_clearance_m > 0.));
    }
}
