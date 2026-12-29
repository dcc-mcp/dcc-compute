//! Common eligibility, geometric quality and two-sided sampling for local edits.
use crate::{
    add, cross, dot, len, mul, point_tri, sub,
    topology::{id, Topology},
    Object, Tri, Unit, V,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type Materials = BTreeMap<String, String>;
pub(crate) fn validate(o: &Object, unit: Unit, materials: &Materials) -> Result<Topology, String> {
    if o.faces.len() > 2048 || o.vertices.len() > 2048 {
        return Err("bounded edit limit of 2048 vertices and faces".into());
    }
    if o.faces.iter().any(|f| f.corner_normals.is_some()) {
        return Err("authored corner normals require a separate transfer policy".into());
    }
    if !materials.is_empty()
        && (materials.len() != o.faces.len()
            || o.faces
                .iter()
                .any(|f| materials.get(&f.id).is_none_or(|s| !id(s))))
    {
        return Err("material mapping must cover exactly the input faces".into());
    }
    Topology::new(o, unit)
}

pub(crate) fn locked(
    o: &Object,
    t: &Topology,
    materials: &Materials,
    protected: &[[String; 2]],
    feature_deg: f64,
) -> Result<BTreeSet<String>, String> {
    if !feature_deg.is_finite()
        || !(0.0..=180.).contains(&feature_deg)
        || protected.len() > 3 * o.faces.len()
    {
        return Err("invalid feature angle or protection count".into());
    }
    let mut indices = BTreeSet::new();
    for p in protected {
        let (a, b) = t.resolve(p)?;
        indices.extend([a, b])
    }
    for (&(a, b), uses) in &t.edges {
        let protect = match uses.as_slice() {
            [i, j] => {
                let (f, g) = (&o.faces[*i], &o.faces[*j]);
                let n = normal(f.vertices.map(|i| t.points[i]));
                let m = normal(g.vertices.map(|i| t.points[i]));
                let angle = len(cross(n, m)).atan2(dot(n, m)).to_degrees();
                f.component_id != g.component_id
                    || materials.get(&f.id) != materials.get(&g.id)
                    || angle > feature_deg
            }
            _ => true,
        };
        if protect {
            indices.extend([a, b])
        }
    }
    Ok(indices
        .into_iter()
        .map(|v| o.vertices[v].id.clone())
        .collect())
}

pub(crate) fn normal([a, b, c]: Tri) -> V {
    cross(sub(b, a), sub(c, a))
}
pub(crate) fn preserves_orientation(original: Tri, candidate: Tri) -> bool {
    let a = normal(original);
    let b = normal(candidate);
    dot(a, b) > 1e-8 * len(a) * len(b)
}
pub(crate) fn triangles(o: &Object, unit: Unit) -> Vec<Tri> {
    o.faces
        .iter()
        .map(|f| {
            f.vertices
                .map(|i| mul(o.vertices[i].position, unit.scale()))
        })
        .collect()
}

#[derive(Debug, Serialize)]
pub struct Quality {
    pub faces: usize,
    pub vertices: usize,
    pub area_m2: f64,
    pub signed_volume_m3: Option<f64>,
    pub min_angle_deg: f64,
    pub p05_angle_deg: f64,
    pub max_aspect_ratio: f64,
    pub edge_m_p05_p50_p95: [f64; 3],
}
pub(crate) fn min_angle(t: Tri) -> f64 {
    (0..3)
        .map(|i| {
            let a = sub(t[(i + 1) % 3], t[i]);
            let b = sub(t[(i + 2) % 3], t[i]);
            len(cross(a, b)).atan2(dot(a, b)).to_degrees()
        })
        .fold(180., f64::min)
}
pub(crate) fn quality(o: &Object, t: &Topology) -> Quality {
    let mut area = 0.;
    let mut volume = 0.;
    let mut angles = Vec::new();
    let mut aspect = 0_f64;
    let mut lengths = t
        .edges
        .keys()
        .map(|&(a, b)| len(sub(t.points[a], t.points[b])))
        .collect::<Vec<_>>();
    for f in &o.faces {
        let p = f.vertices.map(|i| t.points[i]);
        let n = normal(p);
        area += len(n) / 2.;
        volume += dot(sub(p[0], t.points[0]), n) / 6.;
        angles.push(min_angle(p));
        let longest = (0..3)
            .map(|i| len(sub(p[i], p[(i + 1) % 3])))
            .fold(0., f64::max);
        aspect = aspect.max(longest * longest / len(n))
    }
    angles.sort_by(f64::total_cmp);
    lengths.sort_by(f64::total_cmp);
    Quality {
        faces: o.faces.len(),
        vertices: o.vertices.len(),
        area_m2: area,
        signed_volume_m3: t.edges.values().all(|e| e.len() == 2).then_some(volume),
        min_angle_deg: angles[0],
        p05_angle_deg: angles[(angles.len() - 1) / 20],
        max_aspect_ratio: aspect,
        edge_m_p05_p50_p95: [5, 50, 95].map(|p| lengths[(lengths.len() - 1) * p / 100]),
    }
}

#[derive(Debug, Serialize)]
pub struct Deviation {
    pub samples: usize,
    pub forward_m: f64,
    pub reverse_m: f64,
    pub max_m: f64,
}
fn samples([a, b, c]: Tri) -> [V; 7] {
    [
        a,
        b,
        c,
        mul(add(a, b), 0.5),
        mul(add(b, c), 0.5),
        mul(add(c, a), 0.5),
        mul(add(add(a, b), c), 1. / 3.),
    ]
}

fn closest(p: V, to: &[Tri], cutoff: f64) -> f64 {
    let mut min = f64::INFINITY;
    for &t in to {
        min = min.min(point_tri(p, t));
        if min <= cutoff {
            break;
        }
    }
    min
}

pub(crate) fn deviation(a: &[Tri], b: &[Tri]) -> Deviation {
    fn directed(from: &[Tri], to: &[Tri]) -> f64 {
        let mut max = 0_f64;
        for &triangle in from {
            for p in samples(triangle) {
                max = max.max(closest(p, to, max));
            }
        }
        max
    }
    let forward_m = directed(a, b);
    let reverse_m = directed(b, a);
    Deviation {
        samples: (a.len() + b.len()) * 7,
        forward_m,
        reverse_m,
        max_m: forward_m.max(reverse_m),
    }
}

#[derive(Debug, Serialize)]
pub struct SampleStats {
    pub samples: usize,
    pub identical_samples: usize,
    pub p95_m: f64,
    pub max_m: f64,
}

impl SampleStats {
    pub(crate) fn unchanged(faces: usize) -> Self {
        Self {
            samples: 14 * faces,
            identical_samples: 14 * faces,
            p95_m: 0.,
            max_m: 0.,
        }
    }
}

/// Exact triangle matches contribute seven zero distances. Charge the full
/// target size for each remaining point even if the nearest test exits early.
pub(crate) fn sample_stats(
    a: &[Tri],
    b: &[Tri],
    work: &mut usize,
) -> Result<SampleStats, &'static str> {
    let key = |triangle: &Tri| triangle.map(|v| v.map(f64::to_bits));
    let mut distances = Vec::with_capacity(7 * (a.len() + b.len()));
    let mut identical_samples = 0;
    for (from, to) in [(a, b), (b, a)] {
        *work = work
            .checked_sub(to.len() + from.len())
            .ok_or("work_budget")?;
        let present: BTreeSet<_> = to.iter().map(key).collect();
        // Shared vertices and edge midpoints occur once per incident face.
        // Cache a distance only while the exact target slice stays fixed.
        let mut repeated = BTreeMap::new();
        for triangle in from {
            if present.contains(&key(triangle)) {
                identical_samples += 7;
                distances.extend([0.; 7]);
                continue;
            }
            *work = work.checked_sub(7 * to.len()).ok_or("work_budget")?;
            for p in samples(*triangle) {
                let distance = repeated
                    .entry(p.map(f64::to_bits))
                    .or_insert_with(|| closest(p, to, 0.));
                distances.push(*distance);
            }
        }
    }
    distances.sort_unstable_by(f64::total_cmp);
    let n = distances.len();
    Ok(SampleStats {
        samples: n,
        identical_samples,
        p95_m: distances[(95 * n).div_ceil(100) - 1],
        max_m: distances[n - 1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_faces_preserve_the_sample_distribution_and_work_bound() {
        let a = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let b = a.map(|v| add(v, [0., 0., 2.]));
        let source = vec![a; 20];
        let mut target = source.clone();
        target[0] = b;
        let mut work = 220;
        let stats = sample_stats(&source, &target, &mut work).unwrap();
        assert_eq!(work, 0);
        assert_eq!(stats.samples, 280);
        assert_eq!(stats.identical_samples, 273);
        assert_eq!(stats.max_m, 2.);
        assert_eq!(stats.p95_m, 0.);
        assert_eq!(
            sample_stats(&source, &target, &mut 219).unwrap_err(),
            "work_budget"
        );
    }

    #[test]
    fn repeated_probes_keep_both_directions_multiplicity_and_full_work() {
        let origin = [0., 0., 0.];
        let a = [origin, [1., 0., 0.], [0., 1., 0.]];
        let b = [a[1], [1., 1., 0.], a[2]];
        let c = [origin, [0., -0.5, 0.], a[1]];
        let original = [a, b, c];
        for dz in [1e-9, 0.007, 0.5, 4.] {
            // The origin occurs in both sets as an edge/vertex sample,
            // while the nearest surface and retained facet sets differ.
            let moved = [a[1], [1., 1., dz], a[2]];
            let target = [
                a,
                moved,
                [origin, [0., -0.5, -dz], a[1]],
                [origin, a[2], [-0.5, 0., 0.]],
            ];
            let mut expected = Vec::new();
            let mut budget = 0;
            for (from, to) in [(&original[..], &target[..]), (&target[..], &original[..])] {
                budget += from.len() + to.len();
                for &tri in from {
                    if to.contains(&tri) {
                        expected.extend([0.; 7]);
                    } else {
                        budget += 7 * to.len();
                        for p in samples(tri) {
                            expected.push(
                                to.iter()
                                    .map(|&f| point_tri(p, f))
                                    .fold(f64::INFINITY, f64::min),
                            );
                        }
                    }
                }
            }
            expected.sort_unstable_by(f64::total_cmp);
            let mut remaining = budget;
            let actual = sample_stats(&original, &target, &mut remaining).unwrap();
            assert_eq!(remaining, 0);
            assert_eq!(actual.samples, 49);
            assert_eq!(actual.identical_samples, 14);
            assert_eq!(actual.max_m, expected[48]);
            assert_eq!(actual.p95_m, expected[46]);
            let mut short = budget - 1;
            assert_eq!(
                sample_stats(&original, &target, &mut short).unwrap_err(),
                "work_budget"
            );
        }
    }
}
