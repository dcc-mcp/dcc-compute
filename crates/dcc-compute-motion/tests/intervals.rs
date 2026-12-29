use dcc_compute_motion::{evaluate, reduce, Clip, Request};

fn candidate() -> Request {
    serde_json::from_str(include_str!("../../../examples/motion/half-turn.json")).unwrap()
}

#[test]
fn half_turn_takes_the_opposite_shortest_arc_between_knots() {
    let q = candidate();
    let mut trial = q.clip.clone();
    trial.tracks[0].keys.remove(1);
    let error = |t| {
        let a = evaluate(&q.clip, t).unwrap()[1].translation_m;
        let b = evaluate(&trial, t).unwrap()[1].translation_m;
        let chord = (a[0] - b[0]).hypot(a[1] - b[1]);
        (chord, 2. * (0.5 * chord).asin().to_degrees())
    };
    assert!((error(0.001).1 - 0.3799).abs() < 1e-8);
    let (d, a) = error(0.5005);
    assert!((a - 179.81005).abs() < 1e-7 && d > 1.99999);
    let r = reduce(q).unwrap();
    assert_eq!(r.output_keys, 3);
    assert_eq!(r.rejected_removals.len(), 1);
    let witness = &r.rejected_removals[0];
    assert_eq!(
        (&*witness.track_id, &*witness.key_id, witness.unit),
        ("twist", "r1", "degrees")
    );
    assert!((witness.witness_time_s - 0.5005).abs() < 1e-12);
    assert!((witness.sampled_local_error - a).abs() < 1e-7);
    assert!(witness.trial_bounds.local_deg >= witness.sampled_local_error);
    assert_eq!(r.world_m_p95_max, [0., 0.]);
}

#[test]
fn same_arc_and_opposite_quaternion_sign_remain_reducible() {
    let mut q = candidate();
    let half = 0.1799_f64.to_radians() / 2.;
    q.clip.tracks[0].keys[1].value = vec![0., 0., -half.sin(), -half.cos()];
    let report = reduce(q.clone()).unwrap();
    assert_eq!(report.output_keys, 2);
    for i in 0..101 {
        let t = (i as f64 + 0.31) / 101.;
        let a = evaluate(&q.clip, t).unwrap()[1].translation_m;
        let angle = (179.9 * t).to_radians();
        let b = evaluate(&report.clip, t).unwrap()[1].translation_m;
        for p in [a, b] {
            assert!((p[0] - angle.cos()).abs() < 1e-12);
            assert!((p[1] - angle.sin()).abs() < 1e-12);
        }
    }
}

#[test]
fn long_chain_retains_a_key_under_a_tight_endpoint_budget() {
    let mut q = candidate();
    for i in 2..32 {
        let mut j = q.clip.joints[1].clone();
        j.parent = Some(q.clip.joints.last().unwrap().id.clone());
        j.id = format!("link-{i}");
        q.clip.joints.push(j);
    }
    let half = 0.2_f64.to_radians() / 2.;
    let keys = &mut q.clip.tracks[0].keys;
    keys[1].time_s = 0.5;
    keys[1].value = vec![0., 0., half.sin(), half.cos()];
    keys[2].value = keys[0].value.clone();
    q.limits.world_m = 0.01;
    let reduced = reduce(q.clone()).unwrap();
    assert_eq!(reduced.output_keys, 3);
    assert!(reduced.rejected_removals[0].trial_bounds.world_m > 0.1);
    for i in 0..64 {
        let t = (i as f64 + 0.25) / 64.;
        let angle = (0.2 * (1. - (2. * t - 1.).abs())).to_radians();
        let tip = evaluate(&reduced.clip, t).unwrap()[31].translation_m;
        assert!((tip[0] - 31. * angle.cos()).abs() < 1e-10);
        assert!((tip[1] - 31. * angle.sin()).abs() < 1e-10);
    }
}

fn profile(clip: Clip) {
    use std::time::Instant;
    let payload = serde_json::to_vec(&clip).unwrap();
    let mut decode = Vec::new();
    let mut evaluate_times = Vec::new();
    for i in 0..2000 {
        let now = Instant::now();
        let decoded: Clip = serde_json::from_slice(&payload).unwrap();
        decode.push(now.elapsed().as_nanos());
        let now = Instant::now();
        let pose = evaluate(&decoded, (i as f64 + 0.25) / 2000.).unwrap();
        evaluate_times.push(now.elapsed().as_nanos());
        std::hint::black_box(pose);
    }
    decode.sort_unstable();
    evaluate_times.sort_unstable();
    println!(
        "bytes={} decode_ns=p50:{} p95:{} evaluate_ns=p50:{} p95:{}",
        payload.len(),
        decode[999],
        decode[1899],
        evaluate_times[999],
        evaluate_times[1899]
    );
}

fn clip_fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/motion/reduce.json")).unwrap()
}
#[test]
#[ignore = "measure in an independent release process"]
fn source_profile() {
    profile(clip_fixture().clip)
}

#[test]
#[ignore = "measure in an independent release process"]
fn reduced_profile() {
    profile(reduce(clip_fixture()).unwrap().clip)
}
