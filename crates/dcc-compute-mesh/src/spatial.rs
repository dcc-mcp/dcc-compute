//! Deterministic axis sweep for conservative AABB candidates. No narrow-phase collision claim.
use crate::V;

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: V,
    pub max: V,
}
#[derive(Debug)]
pub struct CandidatePairs {
    /// Original input indices, each unordered pair once, sorted by source order.
    pub pairs: Vec<(usize, usize)>,
    /// Surviving active pairs tested on the other two axes.
    pub active_pair_tests: usize,
    pub axis: usize,
}

/// Return exactly the inclusive, padded AABB overlap pairs or an explicit work-limit error.
/// Input boxes share a coordinate space; padding is in those units. No contact certification.
pub fn sweep_pairs(boxes: &[Aabb], padding: f64) -> Result<CandidatePairs, String> {
    if !padding.is_finite()
        || padding < 0.
        || boxes.iter().any(|b| {
            (0..3).any(|i| !b.min[i].is_finite() || !b.max[i].is_finite() || b.min[i] > b.max[i])
        })
    {
        return Err("invalid AABB or padding".into());
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for b in boxes {
        for i in 0..3 {
            let c = b.min[i] * 0.5 + b.max[i] * 0.5;
            lo[i] = lo[i].min(c);
            hi[i] = hi[i].max(c);
        }
    }
    let mut axis = 0;
    for i in 1..3 {
        if hi[i] - lo[i] > hi[axis] - lo[axis] {
            axis = i;
        }
    }
    let mut order: Vec<_> = (0..boxes.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        boxes[a].min[axis]
            .total_cmp(&boxes[b].min[axis])
            .then(a.cmp(&b))
    });
    let mut active: Vec<usize> = Vec::new();
    let mut pairs = Vec::new();
    let mut tests = 0usize;
    for j in order {
        let b = boxes[j];
        active.retain(|&i| boxes[i].max[axis] + padding >= b.min[axis]);
        for &i in &active {
            tests += 1;
            if tests > 2_000_000 {
                return Err("reference broad-phase active-pair work limit; use bounded subset, no complete report".into());
            }
            let a = boxes[i];
            if (0..3)
                .filter(|&k| k != axis)
                .all(|k| a.max[k] + padding >= b.min[k] && b.max[k] + padding >= a.min[k])
            {
                pairs.push((i.min(j), i.max(j)));
            }
        }
        active.push(j);
    }
    pairs.sort_unstable();
    Ok(CandidatePairs {
        pairs,
        active_pair_tests: tests,
        axis,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn brute(boxes: &[Aabb], padding: f64) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for i in 0..boxes.len() {
            for j in i + 1..boxes.len() {
                if (0..3).all(|k| {
                    boxes[i].max[k] + padding >= boxes[j].min[k]
                        && boxes[j].max[k] + padding >= boxes[i].min[k]
                }) {
                    out.push((i, j));
                }
            }
        }
        out
    }
    #[test]
    fn exact_pairs_against_brute_oracle_with_ties_and_padding() {
        let mut seed = 173u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % 101) as f64 / 10.
        };
        let mut boxes: Vec<_> = (0..128)
            .map(|_| {
                let lo = [next(), next(), next()];
                Aabb {
                    min: lo,
                    max: lo.map(|v| v + 0.7),
                }
            })
            .collect();
        boxes.push(Aabb {
            min: [0., 0., 0.],
            max: [1., 1., 1.],
        });
        boxes.push(Aabb {
            min: [1., 1., 1.],
            max: [2., 2., 2.],
        });
        boxes.push(Aabb {
            min: [1.05, 0., 0.],
            max: [2., 1., 1.],
        });
        for e in [0., 0.05, 0.25] {
            let a = sweep_pairs(&boxes, e).unwrap();
            assert_eq!(a.pairs, brute(&boxes, e));
            assert_eq!(a.pairs, sweep_pairs(&boxes, e).unwrap().pairs);
        }
        assert!(sweep_pairs(
            &[Aabb {
                min: [1., 0., 0.],
                max: [0., 1., 1.]
            }],
            0.
        )
        .is_err());
        assert!(sweep_pairs(&boxes, -1.).is_err());
    }
    #[test]
    fn sparse_large_and_dense_work_bound() {
        let b: Vec<_> = (0..3000)
            .map(|i| Aabb {
                min: [i as f64 * 2., 0., 0.],
                max: [i as f64 * 2. + 1., 1., 1.],
            })
            .collect();
        let r = sweep_pairs(&b, 0.).unwrap();
        assert_eq!(r.active_pair_tests, 0);
        assert!(r.pairs.is_empty());
        let dense = vec![
            Aabb {
                min: [0., 0., 0.],
                max: [1., 1., 1.]
            };
            2001
        ];
        assert!(sweep_pairs(&dense, 0.).unwrap_err().contains("work limit"));
    }
    #[test]
    #[ignore = "observational same-input reference benchmark; run release explicitly"]
    fn spatial_benchmark() {
        let b: Vec<_> = (0..2000)
            .map(|i| Aabb {
                min: [i as f64, 0., 0.],
                max: [i as f64 + 1.2, 1., 1.],
            })
            .collect();
        let mut brute_ms = Vec::new();
        let mut sweep_ms = Vec::new();
        let mut counts = (0, 0);
        for _ in 0..7 {
            let t = std::time::Instant::now();
            let expected = brute(&b, 0.);
            brute_ms.push(t.elapsed().as_secs_f64() * 1000.);
            let t = std::time::Instant::now();
            let candidate = sweep_pairs(&b, 0.).unwrap();
            sweep_ms.push(t.elapsed().as_secs_f64() * 1000.);
            assert_eq!(candidate.pairs, expected);
            counts = (candidate.pairs.len(), candidate.active_pair_tests);
        }
        brute_ms.sort_by(f64::total_cmp);
        sweep_ms.sort_by(f64::total_cmp);
        println!("identical precomputed AABB inputs: boxes=2000 candidate_pairs={} brute_pair_tests=1999000 sweep_active_pair_tests={} brute_median_ms={:.6} sweep_median_ms={:.6} iterations=7",counts.0,counts.1,brute_ms[3],sweep_ms[3]);
    }
}
