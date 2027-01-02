use dcc_compute_motion::quality::{inspect, Request};

fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/motion/quality.json")).unwrap()
}

#[test]
fn separates_stance_from_lift_and_accounts_for_root_displacement() {
    let report = inspect(fixture()).unwrap();
    assert_eq!(report.status, "failed");
    assert_eq!(report.counts["drift_m"], 1);
    assert_eq!(report.counts["gap_m"], 1);
    assert_eq!(report.counts["seam_velocity_m_s"], 1);
    assert!(!report.counts.contains_key("seam_m"));
    assert!(!report.counts.contains_key("tracking_m"));
    let gap = report
        .findings
        .iter()
        .find(|x| x.metric == "gap_m")
        .unwrap();
    assert_eq!(gap.value, -0.015);
    assert_eq!(gap.time_s, 0.25);
    assert_eq!(gap.support_id.as_deref(), Some("floor"));
    assert_eq!(gap.joint_id, "foot");
}

#[test]
fn moving_support_and_missing_evidence_are_distinct() {
    let mut r = fixture();
    r.tracks.remove(0);
    assert_eq!(inspect(r.clone()).unwrap().status, "passed");
    r.tracks[0].contacts[0].targets_m[1] = Some([0.22, 1., 0.]);
    let bad = inspect(r.clone()).unwrap();
    assert_eq!(bad.counts["tracking_m"], 1);
    r.tracks[0].contacts[0].targets_m[1] = None;
    let missing = inspect(r.clone()).unwrap();
    assert_eq!(missing.status, "unknown");
    assert_eq!(missing.unknown, 1);
    r.tracks[0].contacts.clear();
    assert_eq!(inspect(r.clone()).unwrap().status, "unknown");
}

#[test]
fn malformed_inputs_do_not_silently_resample() {
    let mut r = fixture();
    r.times_s[1] = r.times_s[0];
    assert!(inspect(r.clone()).is_err());
    let mut r = fixture();
    r.tracks[0].contacts[0].normal = Some([0., 2., 0.]);
    assert!(inspect(r.clone()).is_err());
    let mut r = fixture();
    r.tracks[0].contacts[0].last = usize::MAX;
    assert!(inspect(r.clone()).is_err());
}

#[test]
fn drift_is_relative_to_a_mobile_support_not_world_origin() {
    let mut r = fixture();
    r.tracks.remove(0);
    r.tracks[0].contacts[0].normal = Some([0., 1., 0.]);
    assert_eq!(inspect(r.clone()).unwrap().status, "passed");
    r.tracks[0].positions_m[2] = Some([0.3, 1., 0.]);
    let report = inspect(r.clone()).unwrap();
    assert_eq!(report.counts["drift_m"], 1);
    assert_eq!(
        report
            .findings
            .iter()
            .find(|f| f.metric == "drift_m")
            .unwrap()
            .support_id
            .as_deref(),
        Some("cup")
    );
}

#[test]
fn irregular_samples_do_not_fabricate_constant_velocity_errors() {
    let mut input = fixture();
    input.tracks.remove(0);
    input.times_s = vec![0., 0.125, 0.375, 0.875, 1.];
    let t = &mut input.tracks[0];
    t.positions_m = input.times_s.iter().map(|&s| Some([s, 0., 0.])).collect();
    t.contacts[0].targets_m = t.positions_m[1..=3].to_vec();
    t.loop_delta_m = Some([1., 0., 0.]);
    let report = inspect(input).unwrap();
    assert_eq!(report.status, "passed");
    for value in report.worst_abs.values() {
        assert_eq!(*value, 0.);
    }
}

#[test]
fn incomplete_trajectory_cannot_report_success() {
    let mut input = fixture();
    input.tracks.remove(0);
    input.tracks[0].positions_m[1] = None;
    assert_eq!(inspect(input.clone()).unwrap().status, "unknown");
    input.tracks[0].confidence = 0.;
    assert_eq!(inspect(input).unwrap().measurements, 0);
}

#[test]
fn bounded_output_keeps_aggregate_counts_and_worst_value() {
    let mut input = fixture();
    input.tracks.remove(0);
    input.times_s = (0..200).map(|n| n as f64).collect();
    let t = &mut input.tracks[0];
    t.positions_m = input.times_s.iter().map(|&s| Some([s, 0., 0.])).collect();
    t.contacts[0].first = 0;
    t.contacts[0].last = 199;
    t.contacts[0].targets_m = vec![Some([0., 0., 0.]); 200];
    let before = serde_json::to_vec(&input).unwrap();
    let report = inspect(input.clone()).unwrap();
    assert_eq!(report.findings.len(), 128);
    assert!(report.truncated);
    assert_eq!(report.counts["tracking_m"], 199);
    assert_eq!(report.worst_abs["tracking_m"], 199.);
    assert_eq!(before, serde_json::to_vec(&input).unwrap());
}
