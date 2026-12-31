use dcc_compute_particles::{
    inspect_neighbors, ComputeBackend, NeighborIndex, NeighborRequest, Particle, PrecisionMode,
};
use serde::Deserialize;
fn p(id: u32, x: f64, y: f64, z: f64) -> Particle {
    Particle {
        id,
        position_m: [x, y, z],
    }
}
fn brute(points: &[Particle], i: usize, r: f64) -> Vec<u32> {
    let mut row = Vec::new();
    for (j, q) in points.iter().enumerate() {
        if i != j {
            let a = points[i].position_m;
            let d = [
                (a[0] - q.position_m[0]) / r,
                (a[1] - q.position_m[1]) / r,
                (a[2] - q.position_m[2]) / r,
            ];
            if d.iter().map(|v| v * v).sum::<f64>() <= 1.0 {
                row.push(q.id);
            }
        }
    }
    row.sort_unstable();
    row
}
#[test]
fn original_ids_coincident_boundary_and_sparse_world() {
    let points = [
        p(90, 0., 0., 0.),
        p(5, 1., 0., 0.),
        p(80, -1., 0., 0.),
        p(2, 0., 0., 0.),
        p(100, 10_000_000., -10_000_000., 2.),
        p(30, f64::from_bits(1.0f64.to_bits() + 1), 0., 0.),
    ];
    let idx = NeighborIndex::new(&points, 1.).unwrap();
    assert!(idx.occupied_cell_count() <= points.len());
    let mut row = Vec::new();
    idx.query_id(90, &mut row).unwrap();
    assert_eq!(row, vec![2, 5, 80]);
    idx.query_id(100, &mut row).unwrap();
    assert!(row.is_empty());
    for i in 0..points.len() {
        idx.query_row(i, &mut row).unwrap();
        assert_eq!(row, brute(&points, i, 1.));
    }
    let csr = idx.materialize_csr(100).unwrap();
    for i in 0..points.len() {
        assert_eq!(csr.row(i).unwrap(), brute(&points, i, 1.));
    }
    assert!(csr.row(usize::MAX).is_none());
    assert!(idx.query_row(99, &mut row).is_err());
    assert!(idx.query_id(777, &mut row).is_err());
    assert!(idx.materialize_csr(0).is_err());
}
#[test]
fn seeded_jittered_3d_and_permutation_exact() {
    let mut seed = 0xabcdef98u64;
    let mut jitter = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 0.2
    };
    let mut points = Vec::new();
    for x in -4..4 {
        for y in -4..4 {
            for z in -4..4 {
                points.push(p(
                    10000 - (points.len() as u32) * 11,
                    x as f64 + jitter(),
                    y as f64 + jitter(),
                    z as f64 + jitter(),
                ));
            }
        }
    }
    points.reverse();
    let idx = NeighborIndex::new(&points, 1.75).unwrap();
    let csr = idx.materialize_csr(100_000).unwrap();
    let mut row = Vec::new();
    let mut count = 0;
    for i in 0..points.len() {
        let expected = brute(&points, i, 1.75);
        idx.query_row(i, &mut row).unwrap();
        assert_eq!(row, expected);
        assert_eq!(csr.row(i).unwrap(), expected);
        idx.query_id(points[i].id, &mut row).unwrap();
        assert_eq!(row, expected);
        count += expected.len();
    }
    assert_eq!(csr.neighbor_ids().len(), count);
    assert!(idx.materialize_csr(count as u32 - 1).is_err());
    let mut second = points.clone();
    second.reverse();
    let idx2 = NeighborIndex::new(&second, 1.75).unwrap();
    let mut second_row = Vec::new();
    for id in points.iter().step_by(13).map(|p| p.id) {
        idx.query_id(id, &mut row).unwrap();
        idx2.query_id(id, &mut second_row).unwrap();
        assert_eq!(row, second_row);
    }
}
#[test]
fn validation_and_empty_neighbors() {
    let one = [p(8, 0., 0., 0.)];
    let i = NeighborIndex::new(&one, 0.02).unwrap();
    let csr = i.materialize_csr(0).unwrap();
    assert_eq!(csr.offsets(), &[0, 0]);
    assert!(csr.row(0).unwrap().is_empty());
    assert!(NeighborIndex::new(&[], 1.).is_err());
    for r in [0., -1., f64::NAN, f64::INFINITY, 1e-200, 1e200] {
        assert!(NeighborIndex::new(&one, r).is_err());
    }
    assert!(NeighborIndex::new(&[p(1, 0., 0., 0.), p(1, 0., 0., 1.)], 1.).is_err());
    assert!(NeighborIndex::new(&[p(1, f64::NAN, 0., 0.)], 1.).is_err());
    assert!(NeighborIndex::new(&[p(1, 1e15, 0., 0.)], 1.).is_err());
}
#[test]
fn cell_boundary_with_negative_coordinates() {
    let r = 0.04;
    let x = 500_000. * r;
    let points = [
        p(1, x, 0., 0.),
        p(2, x + r, 0., 0.),
        p(3, x - r, 0., 0.),
        p(4, -x, 0., 0.),
        p(5, -x + r, 0., 0.),
        p(6, -x - r, 0., 0.),
    ];
    let idx = NeighborIndex::new(&points, r).unwrap();
    let mut row = Vec::new();
    for i in 0..points.len() {
        idx.query_row(i, &mut row).unwrap();
        assert_eq!(row, brute(&points, i, r));
    }
}
fn request(unit: &str, ids: Vec<u32>, budget: u32) -> NeighborRequest {
    NeighborRequest {
        schema_version: 1,
        coordinate_space: "world".into(),
        unit: unit.into(),
        revision: "test".into(),
        radius_m: 1.,
        particles: vec![p(4, 0., 0., 0.), p(2, 0., 0., 0.)],
        query_ids: ids,
        max_output_neighbors: budget,
        backend: ComputeBackend::Cpu,
        precision: PrecisionMode::F64,
        coordinate_frame_origin_m: [0., 0., 0.],
    }
}
#[test]
fn transport_bounds_are_explicit_no_partial_rows() {
    let r = inspect_neighbors(request("meters", vec![4, 2], 2)).unwrap();
    assert_eq!(r.directed_neighbors, 2);
    assert_eq!(r.backend, ComputeBackend::Cpu);
    assert_eq!(r.precision, PrecisionMode::F64);
    assert_eq!(r.unit, "meters");
    assert_eq!(r.coordinate_frame_origin_m, [0., 0., 0.]);
    assert_eq!(r.rows[0].source_id, 4);
    assert_eq!(r.rows[0].neighbor_ids, vec![2]);
    for r in [
        request("cm", vec![4], 1),
        request("meters", vec![4, 4], 2),
        request("meters", vec![4, 2], 1),
        request("meters", vec![9], 2),
        request("meters", vec![4], 100001),
        request("meters", vec![], 2),
    ] {
        assert!(inspect_neighbors(r).is_err());
    }
}

#[derive(Deserialize)]
struct BoundaryFixture {
    schema_version: u32,
    coordinate_space: String,
    unit: String,
    radius_m: f64,
    cases: Vec<BoundaryCase>,
}

#[derive(Deserialize)]
struct BoundaryCase {
    name: String,
    coordinate_frame_origin_m: [f64; 3],
    pairs: Vec<BoundaryPair>,
}

#[derive(Deserialize)]
struct BoundaryPair {
    label: String,
    a: Particle,
    b: Particle,
    expected_norm_dist_sq: f64,
    expected_neighbor: bool,
}

#[test]
fn large_coord_boundary_fixture_matches_f64_oracle_and_exposes_raw_f32_collapse() {
    let fixture: BoundaryFixture =
        serde_json::from_str(include_str!("fixtures/large_coord_neighbor_boundary.json")).unwrap();
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.coordinate_space, "world");
    assert_eq!(fixture.unit, "meters");
    let r = fixture.radius_m;

    for case in &fixture.cases {
        let mut particles = Vec::with_capacity(case.pairs.len() * 2);
        for pair in &case.pairs {
            // Independent f64 oracle check on normalized squared distance.
            let d = [
                (pair.a.position_m[0] - pair.b.position_m[0]) / r,
                (pair.a.position_m[1] - pair.b.position_m[1]) / r,
                (pair.a.position_m[2] - pair.b.position_m[2]) / r,
            ];
            let norm_sq = d.iter().map(|v| v * v).sum::<f64>();
            assert_eq!(
                norm_sq, pair.expected_norm_dist_sq,
                "case={} pair={} exact f64 distance",
                case.name, pair.label
            );
            assert_eq!(
                norm_sq <= 1.0,
                pair.expected_neighbor,
                "case={} pair={} oracle classification",
                case.name,
                pair.label
            );
            // Rebase in f64 to the case origin before casting to f32 preserves exact separation.
            let rebased_dx = ((pair.b.position_m[0] - case.coordinate_frame_origin_m[0]) as f32)
                - ((pair.a.position_m[0] - case.coordinate_frame_origin_m[0]) as f32);
            assert_eq!(
                rebased_dx as f64,
                pair.b.position_m[0] - pair.a.position_m[0],
                "case={} pair={} f32_rebased preserves separation",
                case.name,
                pair.label
            );
            if case.name == "large_x16384" {
                // Control: raw binary32 subtraction at X = 16384 collapses all three pairs to r.
                let raw_dx = (pair.b.position_m[0] as f32) - (pair.a.position_m[0] as f32);
                assert_eq!(raw_dx, r as f32);
            }
            particles.push(pair.a);
            particles.push(pair.b);
        }

        let query_ids: Vec<u32> = particles.iter().map(|pt| pt.id).collect();
        for origin in [case.coordinate_frame_origin_m, [0., 0., 0.]] {
            let report = inspect_neighbors(NeighborRequest {
                schema_version: 1,
                coordinate_space: fixture.coordinate_space.clone(),
                unit: fixture.unit.clone(),
                revision: format!("fixture-{}", case.name),
                radius_m: r,
                particles: particles.clone(),
                query_ids: query_ids.clone(),
                max_output_neighbors: 100,
                backend: ComputeBackend::Cpu,
                precision: PrecisionMode::F64,
                coordinate_frame_origin_m: origin,
            })
            .unwrap();
            assert_eq!(report.backend, ComputeBackend::Cpu);
            assert_eq!(report.precision, PrecisionMode::F64);
            assert_eq!(report.unit, "meters");
            assert_eq!(report.coordinate_space, "world");
            assert_eq!(report.coordinate_frame_origin_m, origin);
            for (i, row) in report.rows.iter().enumerate() {
                assert_eq!(row.source_id, particles[i].id);
                assert_eq!(
                    row.neighbor_ids,
                    brute(&particles, i, r),
                    "case={} origin={origin:?} id={}",
                    case.name,
                    row.source_id
                );
            }
        }
    }
}

#[test]
fn explicit_backend_precision_receipts_and_no_silent_gpu_fallback() {
    // Legacy request omitting optional backend/precision/origin fields defaults safely to CPU f64.
    let legacy: NeighborRequest = serde_json::from_value(serde_json::json!({
        "schema_version": 1,
        "coordinate_space": "world",
        "unit": "meters",
        "revision": "legacy",
        "radius_m": 1.0,
        "particles": [{"id": 1, "position_m": [0.0, 0.0, 0.0]}],
        "query_ids": [1],
        "max_output_neighbors": 1
    }))
    .unwrap();
    let ok = inspect_neighbors(legacy).unwrap();
    let json = serde_json::to_value(&ok).unwrap();
    assert_eq!(json["backend"], "cpu");
    assert_eq!(json["precision"], "f64");
    assert_eq!(json["unit"], "meters");
    assert_eq!(
        json["coordinate_frame_origin_m"],
        serde_json::json!([0.0, 0.0, 0.0])
    );

    // Explicit GPU request must fail closed instead of silently falling back to CPU or downgrading precision.
    let mut gpu = request("meters", vec![4], 2);
    gpu.backend = ComputeBackend::GpuWgpu;
    let err = inspect_neighbors(gpu).unwrap_err();
    #[cfg(not(feature = "gpu-wgpu"))]
    assert!(err.contains("refusing silent CPU fallback"), "{err}");
    #[cfg(feature = "gpu-wgpu")]
    assert!(err.contains("refusing silent precision downgrade"), "{err}");

    // Requesting f32_rebased precision on CPU must fail closed.
    let mut f32_req = request("meters", vec![4], 2);
    f32_req.precision = PrecisionMode::F32Rebased;
    assert!(inspect_neighbors(f32_req).is_err());

    // Non-finite origin must fail closed.
    let mut bad_origin = request("meters", vec![4], 2);
    bad_origin.coordinate_frame_origin_m = [f64::NAN, 0., 0.];
    assert!(inspect_neighbors(bad_origin).is_err());

    // Overflowing rebase must fail closed.
    let mut overflow = request("meters", vec![4], 2);
    overflow.particles = vec![p(4, 1e308, 0., 0.)];
    overflow.coordinate_frame_origin_m = [-1e308, 0., 0.];
    assert!(inspect_neighbors(overflow).is_err());
}

#[test]
fn non_dyadic_origin_preserves_original_distance_boundary() {
    let radius_m = 0.015625;
    let particles = vec![p(1, 0.0, 0.0, 0.0), p(2, 0.015625000000000003, 0.0, 0.0)];

    // Verify the test case truly exhibits the rebase rounding trap if distances used rebased coords.
    let origin = [0.1, 0.0, 0.0];
    let rebased_d = ((particles[0].position_m[0] - origin[0])
        - (particles[1].position_m[0] - origin[0]))
        / radius_m;
    assert_eq!(rebased_d * rebased_d, 1.0);

    let orig_d = (particles[0].position_m[0] - particles[1].position_m[0]) / radius_m;
    assert!(orig_d * orig_d > 1.0);

    for test_origin in [[0.0, 0.0, 0.0], origin] {
        let report = inspect_neighbors(NeighborRequest {
            schema_version: 1,
            coordinate_space: "world".into(),
            unit: "meters".into(),
            revision: "non-dyadic-origin".into(),
            radius_m,
            particles: particles.clone(),
            query_ids: vec![1, 2],
            max_output_neighbors: 10,
            backend: ComputeBackend::Cpu,
            precision: PrecisionMode::F64,
            coordinate_frame_origin_m: test_origin,
        })
        .unwrap();
        assert_eq!(report.coordinate_frame_origin_m, test_origin);
        assert_eq!(report.directed_neighbors, 0);
        assert!(report.rows[0].neighbor_ids.is_empty());
        assert!(report.rows[1].neighbor_ids.is_empty());
    }
}
