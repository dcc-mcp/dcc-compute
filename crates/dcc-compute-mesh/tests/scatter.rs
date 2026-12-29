use dcc_compute_mesh::scatter::{scatter, Request};
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/pcg/scatter.json")).unwrap()
}
fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}
#[test]
fn seeded_grid_matches_exhaustive_separation_and_halo() {
    let mut q = fixture();
    let mut first_points = vec![];
    for seed in [0, 7, 42] {
        q.seed = seed;
        let a = scatter(q.clone()).unwrap();
        assert_eq!(a.placements, scatter(q.clone()).unwrap().placements);
        assert_eq!(a.shortfall, 0);
        assert!(!first_points.contains(&a.placements[0].position));
        first_points.push(a.placements[0].position);
        for (i, x) in a.placements.iter().enumerate() {
            assert_eq!(x.normal, [0., 0., 1.]);
            assert!((x.barycentric.iter().sum::<f64>() - 1.).abs() < 1e-12);
            assert!(q.halo.iter().all(|p| dist(x.position, *p) >= q.spacing_m));
            assert!(q
                .exclusions
                .iter()
                .all(|e| dist(x.position, e.center) > e.radius_m));
            for y in &a.placements[..i] {
                assert!(dist(x.position, y.position) >= q.spacing_m)
            }
        }
    }
}
#[test]
fn saturation_slope_and_masks() {
    let mut q = fixture();
    q.spacing_m = 10.;
    q.max_attempts = 5;
    let r = scatter(q).unwrap();
    assert_eq!(r.stop_reason, "attempt_budget");
    assert_eq!(r.attempts, 5);
    let mut q = fixture();
    q.up = [0., 0., -1.];
    assert_eq!(scatter(q).unwrap().stop_reason, "no_eligible_area");
    let mut q = fixture();
    q.face_weights.insert("f0".into(), 1.);
    q.face_weights.insert("f1".into(), 0.);
    assert!(scatter(q.clone())
        .unwrap()
        .placements
        .iter()
        .all(|p| p.face_id == "f0"));
    q.object.vertices[3].position[2] = 0.2;
    q.face_weights.clear();
    assert!(scatter(q).is_err())
}
#[test]
fn weighted_area_ten_thousand() {
    let mut q = fixture();
    q.count = 10000;
    q.max_attempts = 20000;
    q.spacing_m = 0.001;
    q.exclusions.clear();
    q.halo.clear();
    q.face_weights.insert("f0".into(), 3.);
    q.face_weights.insert("f1".into(), 1.);
    let r = scatter(q).unwrap();
    let count = r.placements.iter().filter(|p| p.face_id == "f0").count();
    assert_eq!(r.shortfall, 0);
    assert!((7250..7750).contains(&count), "{count}");
    for p in r.placements.iter().take(100) {
        let nearest = r
            .placements
            .iter()
            .filter(|x| x.id != p.id)
            .map(|x| dist(x.position, p.position))
            .fold(f64::INFINITY, f64::min);
        assert!(nearest >= 0.001)
    }
}
