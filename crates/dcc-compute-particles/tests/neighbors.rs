use dcc_compute_particles::{inspect_neighbors, NeighborIndex, NeighborRequest, Particle};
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
    }
}
#[test]
fn transport_bounds_are_explicit_no_partial_rows() {
    let r = inspect_neighbors(request("meters", vec![4, 2], 2)).unwrap();
    assert_eq!(r.directed_neighbors, 2);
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
