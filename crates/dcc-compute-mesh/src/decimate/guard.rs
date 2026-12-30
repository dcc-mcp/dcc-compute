//! Each original sample has a live witness face. Only samples whose witnesses
//! changed need reassignment. A local miss rejects conservatively, even when
//! a more distant patch might have supplied a witness.
use crate::{
    correspondence::DistanceIndex,
    edit::{self, SampleStats},
    point_tri, Tri, V,
};

pub(super) struct Guard {
    source: Vec<Tri>,
    index: DistanceIndex,
    owners: Vec<Vec<V>>,
    limit: f64,
    dense: bool,
    layers: Option<super::crossings::Sheets>,
}

pub(super) type Assignment = Vec<(usize, Vec<V>, Tri)>;

fn probes(t: Tri, dense: bool) -> impl Iterator<Item = V> {
    // Probe off-centre positions on long edges as well as the seven
    // canonical points used for comparable report statistics.
    edit::samples(t)
        .into_iter()
        .chain((0..if dense { 6 } else { 0 }).map(move |i| {
            crate::lerp(
                t[i % 3],
                t[(i + 1) % 3],
                if i < 3 { 1. / 3. } else { 2. / 3. },
            )
        }))
}

fn covered(src: Tri, dst: Tri, limit: f64) -> bool {
    src.into_iter().zip(dst).all(|(a, b)| {
        let d = crate::sub(a, b);
        let margin = 64. * f64::EPSILON * crate::len(a).max(crate::len(b));
        crate::len(d) + margin < limit
    })
}
// A corner inside the radius is enough to witness proximity even when
// projection onto the triangle would land outside its interior.
pub(super) fn near_corner(p: V, tri: Tri, limit: f64) -> bool {
    let bound = limit * limit * (1. - 32. * f64::EPSILON);
    tri.into_iter().any(|x| {
        let d = crate::sub(p, x);
        crate::dot(d, d) < bound
    })
}

struct Extent {
    min: V,
    max: V,
}
impl Extent {
    fn new([a, b, c]: Tri) -> Self {
        Self {
            min: std::array::from_fn(|i| a[i].min(b[i]).min(c[i])),
            max: std::array::from_fn(|i| a[i].max(b[i]).max(c[i])),
        }
    }
    fn outside(&self, p: V, r: f64) -> bool {
        (0..3).any(|i| self.min[i] - p[i] > r || p[i] - self.max[i] > r)
    }
}

impl Guard {
    pub fn new(source: Vec<Tri>, limit: f64, dense: bool) -> Self {
        Self {
            index: DistanceIndex::new(&source),
            owners: source.iter().map(|&t| probes(t, dense).collect()).collect(),
            source,
            limit,
            dense,
            layers: None,
        }
    }

    pub fn protect(mut self, o: &crate::Object, r: &super::Request) -> Result<Self, String> {
        if let Some(e) = r
            .layer_crossing_tolerance_m
            .filter(|_| r.layer_scope != super::crossings::Scope::Measure)
        {
            self.layers = Some(super::crossings::Sheets::new(
                o,
                &self.source,
                e,
                r.layer_scope,
            )?);
        }
        Ok(self)
    }
    pub fn trial(
        &self,
        old: &[usize],
        next: &[(usize, Tri)],
        work: &mut usize,
        reason: &'static str,
    ) -> Result<Assignment, &'static str> {
        if let Some(sheets) = &self.layers {
            sheets.check(next, work)?;
        }
        let mut assigned: Assignment = next
            .iter()
            .map(|&(i, t)| (i, Vec::with_capacity(self.owners[i].len() + 4), t))
            .collect();
        let extents: Vec<_> = next.iter().map(|&(_, t)| Extent::new(t)).collect();
        for &(i, t) in next {
            if self.source[i] == t {
                continue;
            }
            // Barycentric interpolation cannot exceed the maximum corner
            // displacement. Reserve a rounding margin before taking this bound.
            if covered(self.source[i], t, self.limit) {
                *work = work
                    .checked_sub(if self.dense { 13 } else { 7 })
                    .ok_or("work_budget")?;
                continue;
            }
            for p in probes(t, self.dense) {
                // A matching source slot is a cheap upper bound. Only a
                // failed local witness needs to traverse the source BVH.
                *work = work.checked_sub(1).ok_or("work_budget")?;
                if point_tri(p, self.source[i]) > self.limit
                    && self.index.distance(&self.source, p, self.limit, work)? > self.limit
                {
                    return Err(reason);
                }
            }
        }
        for &owner in old {
            let original = next.iter().position(|(i, _)| *i == owner);
            for p in &self.owners[owner] {
                if let Some(slot) = original {
                    *work = work.checked_sub(1).ok_or("work_budget")?;
                    if near_corner(*p, next[slot].1, self.limit)
                        || point_tri(*p, next[slot].1) <= self.limit
                    {
                        assigned[slot].1.push(*p);
                        continue;
                    }
                }
                *work = work.checked_sub(next.len()).ok_or("work_budget")?;
                let mut best = (f64::INFINITY, 0);
                for (k, &(_, tri)) in next.iter().enumerate() {
                    if extents[k].outside(*p, best.0) {
                        continue;
                    }
                    let d = point_tri(*p, tri);
                    if d < best.0 {
                        best = (d, k);
                    }
                    if d == 0. {
                        break;
                    }
                }
                if best.0 > self.limit {
                    return Err(reason);
                }
                assigned[best.1].1.push(*p);
            }
        }
        Ok(assigned)
    }

    pub fn commit(&mut self, old: &[usize], assigned: Assignment) {
        if let Some(sheets) = &mut self.layers {
            sheets.commit(old, assigned.iter().map(|&(i, _, t)| (i, t)));
        }
        for &i in old {
            self.owners[i] = Vec::new();
        }
        for (i, points, _) in assigned {
            self.owners[i] = points;
        }
    }

    pub fn verify(&self, target: &[Tri]) -> Result<SampleStats, String> {
        let (_, stats) = audit(&self.source, target, Some(&self.index))?;
        if stats.max_m > self.limit {
            return Err("final sampled deviation exceeds the declared limit".into());
        }
        Ok(stats)
    }
}

// Fixed blocks ensure that cache hits and charged work do not depend on
// scheduling. The cache never spans different targets or poses.
const BLOCK: usize = 4096;

struct Block {
    distances: Vec<f64>,
    identical: usize,
    cost: usize,
}

fn sample_block(
    from: &[Tri],
    to: &[Tri],
    tree: &DistanceIndex,
    present: &std::collections::HashSet<[[u64; 3]; 3]>,
    budget: usize,
) -> Result<Block, String> {
    let mut work = budget;
    let mut distances = Vec::with_capacity(from.len() * 7);
    let mut identical = 0;
    let mut cache =
        std::collections::HashMap::<[u64; 3], (f64, usize)>::with_capacity(from.len() * 4);
    for &tri in from {
        if present.contains(&tri.map(|v| v.map(f64::to_bits))) {
            distances.extend([0.; 7]);
            identical += 7;
            continue;
        }
        for p in edit::samples(tri) {
            let d = match cache.entry(p.map(f64::to_bits)) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let &(d, cost) = e.get();
                    work = work.checked_sub(cost).ok_or("work_budget")?;
                    d
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    let before = work;
                    let d = tree.distance(to, p, 0., &mut work)?;
                    e.insert((d, before - work));
                    d
                }
            };
            distances.push(d);
        }
    }
    Ok(Block {
        distances,
        identical,
        cost: budget - work,
    })
}

fn directed(
    from: &[Tri],
    to: &[Tri],
    index: Option<&DistanceIndex>,
    distances: &mut Vec<f64>,
    identical: &mut usize,
    work: &mut usize,
    workers: usize,
) -> Result<f64, String> {
    let temp;
    let tree = if let Some(i) = index {
        i
    } else {
        temp = DistanceIndex::new(to);
        &temp
    };
    let present: std::collections::HashSet<_> =
        to.iter().map(|t| t.map(|v| v.map(f64::to_bits))).collect();
    let start = distances.len();
    for batch in from.chunks(BLOCK * workers) {
        let budget = *work;
        let run = |chunk: &[Tri]| sample_block(chunk, to, tree, &present, budget);
        let mut collect = |b: Block| -> Result<(), String> {
            *work = work.checked_sub(b.cost).ok_or("work_budget")?;
            *identical += b.identical;
            distances.extend(b.distances);
            Ok(())
        };
        if batch.len() <= BLOCK {
            collect(run(batch)?)?;
            continue;
        }
        let blocks: Vec<_> = batch.chunks(BLOCK).collect();
        for block in super::parallel::ordered(&blocks, workers, |chunk| run(chunk))? {
            collect(block)?;
        }
    }
    Ok(distances[start..].iter().copied().fold(0., f64::max))
}

/// Independent end-of-run audit in both directions. A search budget failure
/// cannot be represented as a successful tolerance check.
pub(super) fn audit(
    a: &[Tri],
    b: &[Tri],
    source: Option<&DistanceIndex>,
) -> Result<(edit::Deviation, SampleStats), String> {
    let mut distances = Vec::with_capacity((a.len() + b.len()) * 7);
    let mut identical_samples = 0;
    let mut work = 1_000_000_000usize;
    let workers = if a.len().max(b.len()) <= BLOCK {
        1
    } else {
        super::parallel::workers()
    };
    let forward_m = directed(
        a,
        b,
        None,
        &mut distances,
        &mut identical_samples,
        &mut work,
        workers,
    )?;
    let reverse_m = directed(
        b,
        a,
        source,
        &mut distances,
        &mut identical_samples,
        &mut work,
        workers,
    )?;
    let max_m = forward_m.max(reverse_m);
    let samples = distances.len();
    let p95_m = *distances
        .select_nth_unstable_by((95 * samples).div_ceil(100) - 1, f64::total_cmp)
        .1;
    Ok((
        edit::Deviation {
            forward_m,
            reverse_m,
            max_m,
            samples,
        },
        SampleStats {
            samples,
            identical_samples,
            p95_m,
            max_m,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_blocks_preserve_order_multiplicity_and_work_limit() {
        let a = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let b = a.map(|[x, y, _]| [x, y, 0.1]);
        let c = a.map(|[x, y, _]| [x, y, 0.2]);
        let target = [a];
        let source: Vec<_> = [a, b, c, b]
            .into_iter()
            .cycle()
            .take(BLOCK * 3 + 11)
            .collect();
        let mut expected = Vec::new();
        let mut expected_work = 0;
        let index = DistanceIndex::new(&target);
        for &tri in &source {
            if tri == a {
                expected.extend([0.; 7]);
                continue;
            }
            for p in edit::samples(tri) {
                let mut remaining = 100;
                expected.push(index.distance(&target, p, 0., &mut remaining).unwrap());
                expected_work += 100 - remaining;
            }
        }
        for workers in [1, 2, 4] {
            let mut scores = Vec::new();
            let mut identical = 0;
            let mut left = expected_work;
            let max = directed(
                &source,
                &target,
                Some(&index),
                &mut scores,
                &mut identical,
                &mut left,
                workers,
            )
            .unwrap();
            assert_eq!(left, 0);
            assert_eq!(identical, source.len().div_ceil(4) * 7);
            assert_eq!(scores, expected);
            assert_eq!(max, 0.2);
            let mut short = expected_work - 1;
            assert_eq!(
                directed(
                    &source,
                    &target,
                    Some(&index),
                    &mut vec![],
                    &mut 0,
                    &mut short,
                    workers
                )
                .unwrap_err(),
                "work_budget"
            );
        }
    }

    #[test]
    fn local_witness_is_conservative_and_obeys_the_original_budget() {
        let a = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let near = a.map(|[x, y, _]| [x, y, 0.001]);
        assert!(covered(a, near, 0.002));
        assert!(!covered(a, near, 0.001));
        assert!(!covered(a, near, 0.));
        assert!(near_corner([0., 0., 0.0005], a, 0.001));
        assert!(!near_corner([0., 0., 0.001], a, 0.001));
        for (dense, count) in [(false, 7), (true, 13)] {
            let guard = Guard::new(vec![a], 0.002, dense);
            let patch = [(0, near)];
            let mut work = count * 2;
            let change = guard.trial(&[0], &patch, &mut work, "distance").unwrap();
            assert_eq!(change[0].1.len(), count);
            assert_eq!(work, 0);
            let mut short = count * 2 - 1;
            assert_eq!(
                guard
                    .trial(&[0], &patch, &mut short, "distance")
                    .unwrap_err(),
                "work_budget"
            );
            let mut mismatch = near;
            mismatch[1][2] = 0.003;
            assert_eq!(
                guard
                    .trial(&[0], &[(0, mismatch)], &mut 1000, "distance")
                    .unwrap_err(),
                "distance"
            );
        }
    }
    #[test]
    fn indexed_audit_matches_both_directed_brute_force_queries() {
        let mut source = Vec::new();
        for i in 0..37 {
            let x = i as f64 * 0.0125;
            source.push([[x, 0., 0.], [x + 0.015, 0.1, 0.01], [x + 0.025, 0.02, 0.]]);
        }
        let mut next = source.clone();
        next.remove(12);
        for (i, t) in next.iter_mut().enumerate().step_by(3) {
            t[0][2] += 0.0001 * (i + 1) as f64;
        }
        let exact = edit::sample_stats(&source, &next, &mut 1_000_000).unwrap();
        let (dev, stats) = audit(&source, &next, Some(&DistanceIndex::new(&source))).unwrap();
        let direct = edit::deviation(&source, &next);
        assert_eq!(stats.p95_m, exact.p95_m);
        assert_eq!(stats.identical_samples, exact.identical_samples);
        assert_eq!(stats.max_m, exact.max_m);
        assert_eq!(dev.reverse_m, direct.reverse_m);
        assert_eq!(dev.forward_m, direct.forward_m);
    }
}
