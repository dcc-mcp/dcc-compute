//! Host-neutral quad proposals. The canonical result stays triangulated.
//! A host accepts a pair only after checking its own tessellator.
use super::surface::Surface;
use crate::{cross, dot, edit::Materials, len, mul, sub, topology::Topology, Object, Unit, V};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize)]
pub struct Pair {
    /// Indices in the output triangle array, in source order.
    pub faces: [usize; 2],
    /// Flat triangle-corner slots, not position indices.
    pub corners: [usize; 4],
    pub score: f64,
}

fn score(p: [V; 4]) -> Option<f64> {
    let mut edges = [[0.; 3]; 4];
    let mut normals = [[0.; 3]; 4];
    let unit = |d: V| {
        let n = len(d);
        (n > 1e-12).then(|| mul(d, 1. / n))
    };
    for i in 0..4 {
        edges[i] = unit(sub(p[(i + 1) % 4], p[i]))?;
    }
    let mut skew = 0_f64;
    for i in 0..4 {
        let prev = edges[(i + 3) % 4];
        normals[i] = unit(cross(prev, edges[i]))?;
        skew = skew.max(dot(prev, edges[i]).abs());
    }
    let flat = normals
        .iter()
        .map(|&v| dot(v, normals[0]))
        .fold(1., f64::min);
    (flat >= 0.88 && skew <= 0.8).then_some(skew + 3. * (1. - flat))
}

pub(crate) fn candidates(
    o: &Object,
    t: &Topology,
    materials: &Materials,
    surface: Option<&Surface>,
    allowed: &BTreeSet<String>,
) -> Result<Vec<Pair>, String> {
    if allowed.is_empty() {
        return Ok(Vec::new());
    }
    let known: BTreeSet<_> = materials.values().collect();
    if allowed.iter().any(|k| !known.contains(k)) {
        return Err("unmatched quad material".into());
    }
    let mut edges = BTreeMap::new();
    let mut result = Vec::new();
    for (i, face) in o.faces.iter().enumerate() {
        let Some(mat) = materials.get(&face.id).filter(|m| allowed.contains(*m)) else {
            continue;
        };
        for a in 0..3 {
            let b = (a + 1) % 3;
            let (v, w) = (face.vertices[a], face.vertices[b]);
            let Some((k, x, y)) = edges.remove(&(w, v)) else {
                edges.insert((v, w), (i, a, b));
                continue;
            };
            let other: &crate::Face = &o.faces[k];
            if face.component_id != other.component_id || materials.get(&other.id) != Some(mat) {
                continue;
            }
            if let Some(s) = surface {
                let first = s.faces.get(&face.id).ok_or("missing surface face")?;
                let second = s.faces.get(&other.id).ok_or("missing surface neighbor")?;
                if first.charts != second.charts
                    || first.corners[a] != second.corners[y]
                    || first.corners[b] != second.corners[x]
                {
                    continue;
                }
            }
            let corners = [
                3 * i + a,
                3 * k + (x + 2) % 3,
                3 * i + b,
                3 * i + (a + 2) % 3,
            ];
            let points = corners.map(|c| t.points[o.faces[c / 3].vertices[c % 3]]);
            if let Some(score) = score(points) {
                result.push(Pair {
                    faces: [k, i],
                    corners,
                    score,
                });
            }
        }
    }
    result.sort_by(|a, b| a.score.total_cmp(&b.score).then(a.faces.cmp(&b.faces)));
    Ok(result)
}

/// Obtain disjoint pairs for a validated triangle mesh without reducing it.
pub fn pair_quads(
    o: &Object,
    unit: Unit,
    materials: &Materials,
    surface: Option<&Surface>,
    allowed: &BTreeSet<String>,
) -> Result<Vec<Pair>, String> {
    let topology = crate::edit::validate_fields(o, unit, materials)?;
    let mut used = vec![false; o.faces.len()];
    let mut matches = candidates(o, &topology, materials, surface, allowed)?;
    matches.retain(|p| {
        let [a, b] = p.faces;
        if used[a] || used[b] {
            return false;
        }
        used[a] = true;
        used[b] = true;
        true
    });
    Ok(matches)
}
#[cfg(test)]
mod tests {
    #[test]
    fn folded_or_concave_pairs_are_rejected() {
        let a = [0., 0., 0.];
        let b = [1., 0., 0.];
        let d = [0., 1., 0.];
        assert_eq!(super::score([a, b, [1., 1., 0.], d]), Some(0.));
        assert!(super::score([a, b, [0.2, 0.2, 0.], d]).is_none());
        assert!(super::score([a, b, [1., 1., 1.], d]).is_none());
    }
}
