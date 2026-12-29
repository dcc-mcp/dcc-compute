//! Equal-workload plane queries. Run one size per process for RSS sampling.
use dcc_compute_mesh::{
    correspondence::{CorrespondenceFace, CorrespondenceIndex, CorrespondenceQuery},
    Unit,
};
use std::time::Instant;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .expect("supply face count")
        .parse()
        .unwrap();
    assert!([10_000, 100_000, 1_000_000].contains(&n));
    let faces = (0..n)
        .map(|i| {
            let x = (i % 1000) as f64;
            let y = (i / 1000) as f64;
            CorrespondenceFace {
                object_id: "sheet".into(),
                face_id: i.to_string(),
                component_id: None,
                chart_id: None,
                material_id: None,
                normal: None,
                corner_uvs: None,
                vertices: [[x, y, 0.], [x + 0.9, y, 0.], [x, y + 0.9, 0.]],
            }
        })
        .collect();
    let start = Instant::now();
    let index = CorrespondenceIndex::new("grid".into(), Unit::Meters, 1e-9, faces).unwrap();
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut timings = Vec::new();
    let mut candidates = 0;
    for i in 0..1000 {
        let f = (i * 7919) % n;
        let x = (f % 1000) as f64 + 0.2;
        let y = (f / 1000) as f64 + 0.3;
        let queries = [CorrespondenceQuery {
            id: "sample".into(),
            position: [x, y, 0.01],
            object_id: None,
            component_id: None,
            material_id: None,
            chart_id: None,
            max_distance_m: None,
        }];
        let start = Instant::now();
        let report = index.query(&queries).unwrap();
        timings.push(start.elapsed().as_secs_f64() * 1e6);
        let hit = &report.results[0];
        assert_eq!(hit.status, "matched");
        assert_eq!(hit.face_id.as_ref().unwrap(), &f.to_string());
        assert!((hit.distance_m.unwrap() - 0.01).abs() < 1e-12);
        for (a, b) in hit.closest_point.unwrap().into_iter().zip([x, y, 0.]) {
            assert!((a - b).abs() < 1e-12)
        }
        candidates += hit.candidate_faces_evaluated;
    }
    timings.sort_by(f64::total_cmp);
    println!("faces={n} build_ms={build_ms:.3} queries=1000 p50_us={:.3} p95_us={:.3} candidates={candidates} unexpected=0",timings[499],timings[949]);
}
