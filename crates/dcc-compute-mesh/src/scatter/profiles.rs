use super::*;
use std::time::Instant;

#[test]
fn a_one_radius_halo_cannot_replay_a_global_greedy_decision() {
    let accepts = |xs: &[f64]| {
        let mut grid = Grid {
            spacing: 1.,
            cells: BTreeMap::new(),
            budget: 100,
        };
        xs.iter()
            .copied()
            .filter(|&x| grid.insert([x, 0., 0.]).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(accepts(&[-1.75, -0.85, 0.05]), [-1.75, 0.05]);
    assert_eq!(accepts(&[-0.85, 0.05]), [-0.85]);
}

fn fixture(seed: u32, count: usize) -> Request {
    let mut q: Request =
        serde_json::from_str(include_str!("../../../../examples/pcg/tiles.json")).unwrap();
    q.count = count;
    q.max_attempts = 20000;
    q.spacing_m = 0.002;
    q.seed = seed;
    q
}

// The exact same weighted candidates, but check every accepted point
// including the halo instead of selecting nearby spatial cells.
fn linear(q: Request) -> Report {
    let mesh = Topology::new(&q.object, q.unit).unwrap();
    let regions = eligible(&q, &mesh).unwrap();
    let mut accepted = q
        .halo
        .iter()
        .map(|&p| mul(p, q.unit.scale()))
        .collect::<Vec<_>>();
    let minimum = q.spacing_m;
    draw(q, &mesh, &regions, |p| {
        for previous in &accepted {
            if len(sub(p, *previous)) < minimum {
                return Ok(false);
            }
        }
        accepted.push(p);
        Ok(true)
    })
    .unwrap()
}

#[test]
fn accepted_results_match_exhaustive_darts_on_identical_streams() {
    for seed in [0, 7, 42] {
        let mut q = fixture(seed, 600);
        q.spacing_m = 0.02;
        let expected = linear(q.clone());
        let actual = scatter(q).unwrap();
        assert_eq!(actual.placements, expected.placements);
        assert_eq!(actual.ownership, expected.ownership);
        assert_eq!(actual.attempts, expected.attempts);
        assert_eq!(actual.rejected_spacing, expected.rejected_spacing);
        assert_eq!(actual.rejected_mask, expected.rejected_mask);
    }
}

fn measure(full_scan: bool) {
    let mut times = Vec::new();
    for seed in [0, 7, 42] {
        for _ in 0..7 {
            let q = fixture(seed, 10000);
            let t = Instant::now();
            let result = if full_scan {
                linear(q)
            } else {
                scatter(q).unwrap()
            };
            times.push(t.elapsed().as_secs_f64() * 1000.);
            assert_eq!(result.shortfall, 0);
            std::hint::black_box(result);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "full_scan={full_scan} p50_ms={:.4} p95_ms={:.4}",
        times[10], times[19]
    );
}

#[test]
#[ignore = "measure in a fresh process"]
fn grid_placement_profile() {
    measure(false)
}

#[test]
#[ignore = "measure in a fresh process"]
fn scan_placement_profile() {
    measure(true)
}

#[test]
#[ignore = "full 10k exhaustive oracle"]
fn full_grid_oracle() {
    for seed in [0, 7, 42] {
        let q = fixture(seed, 10_000);
        let expected = linear(q.clone());
        let actual = scatter(q).unwrap();
        assert_eq!(actual.placements, expected.placements);
        assert_eq!(actual.attempts, expected.attempts);
        assert_eq!(actual.shortfall, 0);
        assert_eq!(actual.ownership, expected.ownership);
    }
}
