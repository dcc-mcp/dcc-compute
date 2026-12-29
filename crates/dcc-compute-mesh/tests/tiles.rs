use dcc_compute_mesh::scatter::{
    scatter,
    tiles::{partition, Tile},
    Request,
};
use std::collections::BTreeSet;
fn fixture() -> Request {
    serde_json::from_str(include_str!("../../../examples/pcg/tiles.json")).unwrap()
}

#[test]
fn changing_tiles_never_changes_global_candidates_or_ids() {
    let mut q = fixture();
    let tiles = std::mem::take(&mut q.tiles);
    for seed in [0, 7, 42] {
        q.seed = seed;
        let global = scatter(q.clone()).unwrap();
        assert!(global.ownership.is_none());
        for divisions in [2, 4] {
            let mut request = q.clone();
            request.tiles = (0..divisions)
                .map(|i| Tile {
                    id: i.to_string(),
                    min: [i as f64 / divisions as f64, 0., -1.],
                    max: [(i + 1) as f64 / divisions as f64, 1., 1.],
                })
                .collect();
            let a = scatter(request.clone()).unwrap();
            request.tiles.reverse();
            let b = scatter(request.clone()).unwrap();
            assert_eq!(a.placements, global.placements);
            assert_eq!(a.placements, b.placements);
            assert_eq!(a.ownership, b.ownership);
            let ownership = a.ownership.unwrap();
            assert_eq!(
                ownership,
                partition(&global.placements, &request.tiles).unwrap()
            );
            assert!(ownership.unassigned.is_empty());
            let mut seen = BTreeSet::new();
            for (name, ids) in &ownership.by_tile {
                for id in ids {
                    assert!(seen.insert(id));
                    let p = global
                        .placements
                        .iter()
                        .find(|item| item.id == *id)
                        .unwrap();
                    assert_eq!(
                        (p.position[0] * divisions as f64).floor() as usize,
                        name.parse::<usize>().unwrap()
                    );
                }
            }
            assert_eq!(seen.len(), q.count);
        }
        let mut partial = q.clone();
        partial.tiles = tiles[..1].to_vec();
        let subset = scatter(partial).unwrap();
        let parts = subset.ownership.unwrap();
        assert!(!parts.unassigned.is_empty());
        assert_eq!(
            parts.by_tile["west"].len() + parts.unassigned.len(),
            global.placements.len()
        );
    }
}

#[test]
fn invalid_ownership_does_not_fall_back_to_single_tile_generation() {
    let mut q = fixture();
    q.tiles[1].min[0] = 0.49;
    assert!(scatter(q.clone()).unwrap_err().contains("overlap"));
    q.tiles = vec![q.tiles[0].clone(); 257];
    assert!(scatter(q).unwrap_err().contains("256"));
}

#[test]
fn tile_bounds_use_returned_units_including_nonmetre_snapshots() {
    let mut a = fixture();
    let expected = scatter(a.clone()).unwrap();
    a.unit = dcc_compute_mesh::Unit::Centimeters;
    for v in &mut a.object.vertices {
        v.position = v.position.map(|x| 100. * x)
    }
    for x in &mut a.exclusions {
        x.center = x.center.map(|v| 100. * v)
    }
    for p in &mut a.halo {
        *p = p.map(|v| 100. * v)
    }
    for tile in &mut a.tiles {
        tile.min = tile.min.map(|v| 100. * v);
        tile.max = tile.max.map(|v| 100. * v);
    }
    let actual = scatter(a).unwrap();
    assert_eq!(actual.ownership, expected.ownership);
}
