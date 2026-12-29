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
pub(crate) fn deviation(a: &[Tri], b: &[Tri]) -> Deviation {
    fn directed(from: &[Tri], to: &[Tri]) -> f64 {
        let mut max = 0_f64;
        for &[a, b, c] in from {
            for p in [
                a,
                b,
                c,
                mul(add(a, b), 0.5),
                mul(add(b, c), 0.5),
                mul(add(c, a), 0.5),
                mul(add(add(a, b), c), 1. / 3.),
            ] {
                let mut min = f64::INFINITY;
                for &t in to {
                    min = min.min(point_tri(p, t));
                    if min <= max {
                        break;
                    }
                }
                max = max.max(min);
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
