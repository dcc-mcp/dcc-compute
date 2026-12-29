use dcc_compute_motion::*;
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/motion/reduce.json")).unwrap()
}
#[test]
fn linear_hold_and_protected_keys_survive_dense_validation() {
    let source = fixture();
    let report = reduce(source.clone()).unwrap();
    assert!(report.output_keys < report.input_keys);
    let tracks = &report.clip.tracks;
    assert!(tracks[0].keys.iter().any(|k| k.id == "contact"));
    assert_eq!(
        tracks[1].keys.iter().map(|k| k.time_s).collect::<Vec<_>>(),
        vec![0., 0.5, 1.]
    );
    assert!(report.world_m_p95_max[1] <= source.limits.world_m);
    for i in 0..99 {
        let t = (i as f64 + 0.37) / 100.;
        let old = evaluate(&source.clip, t).unwrap();
        let new = evaluate(&report.clip, t).unwrap();
        for (a, b) in old.iter().zip(new) {
            let d = a
                .translation_m
                .iter()
                .zip(b.translation_m)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(d < 1e-10);
        }
    }
    assert_eq!(source.clip.tracks[0].keys.len(), 9);
}
#[test]
fn shortest_path_and_end_effector_leverage() {
    let mut q = fixture();
    let track = &mut q.clip.tracks[0];
    track.channel = Channel::RotationXyzw;
    for k in &mut track.keys {
        let sign = if k.time_s == 0.5 { -1. } else { 1. };
        let a = k.time_s * 179_f64.to_radians() * 0.5;
        k.value = vec![0., 0., sign * a.sin(), sign * a.cos()];
        k.protected = false;
    }
    let r = reduce(q.clone()).unwrap();
    assert_eq!(r.clip.tracks[0].keys.len(), 2);
    let tip = evaluate(&r.clip, 1.).unwrap()[1];
    assert!(tip.translation_m[0] < -0.99);
    q.clip.tracks[0].keys = vec![
        q.clip.tracks[0].keys[0].clone(),
        q.clip.tracks[0].keys[4].clone(),
        q.clip.tracks[0].keys[8].clone(),
    ];
    q.clip.tracks[0].keys[1].value = vec![0., 0., (0.01f64).sin(), (0.01f64).cos()];
    q.clip.tracks[0].keys[2].value = vec![0., 0., 0., 1.];
    q.limits.local_deg = 5.;
    q.limits.world_deg = 5.;
    q.limits.world_m = 0.05;
    assert_eq!(reduce(q.clone()).unwrap().clip.tracks[0].keys.len(), 2);
    q.clip.joints[1].translation_m = [20., 0., 0.];
    assert_eq!(reduce(q).unwrap().clip.tracks[0].keys.len(), 3);
}
#[test]
fn invalid_inputs_and_cubic_refuse() {
    let mut q = fixture();
    q.clip.tracks[0].keys[1].time_s = 0.;
    assert!(reduce(q).is_err());
    let mut q = fixture();
    q.clip.tracks.clear();
    assert!(reduce(q).is_err());
    let mut q = fixture();
    q.clip.joints[1].parent = Some("missing".into());
    assert!(reduce(q).is_err());
    let mut payload = serde_json::to_value(fixture()).unwrap();
    payload["clip"]["tracks"][0]["interpolation"] = serde_json::json!("cubic_spline");
    assert!(serde_json::from_value::<Request>(payload).is_err());
}
#[test]
fn retains_keys_when_between_key_rounding_fails_dense_check() {
    let mut q = fixture();
    q.clip.joints.truncate(1);
    q.clip.joints[0].translation_m = [0., 0., 0.];
    q.clip.joints[0].rotation_xyzw = [0., 0., 0., 1.];
    q.clip.duration_s = 3.;
    q.clip.tracks = vec![Track {
        id: "t".into(),
        joint_id: q.clip.joints[0].id.clone(),
        channel: Channel::TranslationM,
        interpolation: Interpolation::Linear,
        keys: (0..=3)
            .map(|i| Key {
                id: format!("k{i}"),
                time_s: i as f64,
                value: vec![(i * 10_000) as f64, 0., 0.],
                protected: false,
            })
            .collect(),
    }];
    q.limits = Limits {
        scalar: 0.,
        local_m: 0.,
        local_deg: 0.,
        world_m: 0.,
        world_deg: 0.,
    };
    q.subdivisions = 8;

    let report = reduce(q).unwrap();
    assert!(report.world_m_p95_max[1] <= 1e-12);
    assert!(report.world_deg_p95_max[1] <= 1e-10);
}

fn exact_ramp(channel: Channel, magnitude: f64) -> Request {
    let mut q = fixture();
    q.clip.duration_s = 3.;
    q.clip.tracks.truncate(1);
    let track = &mut q.clip.tracks[0];
    track.channel = channel;
    track.keys = (0..4)
        .map(|i| {
            let x = f64::from(i) * magnitude;
            Key {
                id: format!("k{i}"),
                time_s: f64::from(i),
                protected: false,
                value: if channel == Channel::Scalar {
                    vec![x]
                } else {
                    vec![x, 0., 0.]
                },
            }
        })
        .collect();
    q.subdivisions = 8;
    q.limits = Limits {
        scalar: 0.,
        local_m: 0.,
        local_deg: 0.,
        world_m: 0.,
        world_deg: 0.,
    };
    q
}

#[test]
fn zero_tolerance_preserves_exact_intermediate_samples() {
    let q = exact_ramp(Channel::TranslationM, 10000.);
    let r = reduce(q.clone()).unwrap();
    assert_eq!(r.sample_count, 25);
    assert_eq!(r.world_m_p95_max, [0., 0.]);
    assert_eq!(r.upper_bounds.local_m, 0.);
    assert_eq!(r.output_keys + r.removed_keys["move"].len(), 4);
    for i in 0..=24 {
        let t = i as f64 / 8.;
        let a = evaluate(&q.clip, t).unwrap();
        let b = evaluate(&r.clip, t).unwrap();
        assert_eq!(a[0].translation_m, b[0].translation_m);
    }
}

#[test]
fn scalar_and_local_zero_tolerance_cannot_be_relaxed_by_a_world_budget() {
    for channel in [Channel::TranslationM, Channel::Scalar] {
        let mut q = exact_ramp(channel, 10000.);
        q.limits.world_m = 1.;
        let report = reduce(q).unwrap();
        assert!(report.output_keys >= 3);
        assert_eq!(report.limits.scalar, 0.);
    }
    // A binary-exact two-segment result should still be accepted.
    let mut q = exact_ramp(Channel::Scalar, 8.);
    q.clip.tracks[0].keys.pop();
    assert_eq!(reduce(q).unwrap().output_keys, 2);
}
