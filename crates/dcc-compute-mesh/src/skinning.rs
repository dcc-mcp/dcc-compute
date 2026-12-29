//! Common linear blend skinning math for evaluation and simplification.
use crate::{add, cross, dot, len, mul, sub, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Row-major affine transform. Translation uses the same unit as the point.
pub type Transform = [[f64; 4]; 3];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub id: String,
    pub parent: Option<String>,
    pub bind: Transform,
    pub inverse_bind: Transform,
}

pub(crate) fn transform(m: &Transform, p: V) -> V {
    m.map(|[x, y, z, w]| dot([x, y, z], p) + w)
}

pub(crate) fn rigid(m: &Transform, epsilon: f64) -> bool {
    let [x, y, z] = m.map(|[a, b, c, _]| [a, b, c]);
    m.iter().flatten().all(|v| v.is_finite() && v.abs() <= 1e6)
        && [x, y, z].iter().all(|&a| (len(a) - 1.).abs() <= epsilon)
        && dot(x, y).abs() <= epsilon
        && len(sub(cross(x, y), z)) <= epsilon
}

pub(crate) fn round_trip(a: &Transform, b: &Transform) -> f64 {
    [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        .iter()
        .map(|&p| len(sub(transform(b, transform(a, p)), p)))
        .fold(0., f64::max)
}

pub(crate) fn posed_point(joint: &Joint, world: &Transform, point: V) -> V {
    transform(world, transform(&joint.inverse_bind, point))
}

/// Keep the original joint order. Hosts choose how to validate their weight rows.
pub(crate) fn blend(
    joints: &[Joint],
    world: &[Transform],
    point: V,
    weights: impl IntoIterator<Item = (usize, f64)>,
) -> V {
    let mut result = [0.; 3];
    for (i, weight) in weights {
        if weight > 0. {
            result = add(
                result,
                mul(posed_point(&joints[i], &world[i], point), weight),
            );
        }
    }
    result
}

const WEIGHT_EPSILON: f64 = 1e-6;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Influence {
    pub joint_id: String,
    pub weight: f64,
}

pub(crate) fn weights(
    row: &[Influence],
    indices: &BTreeMap<String, usize>,
    max_error: &mut f64,
) -> Result<Vec<(usize, f64)>, String> {
    if !(1..=8).contains(&row.len()) {
        return Err("expected one to eight influences".into());
    }
    let mut result = Vec::with_capacity(row.len());
    for inf in row {
        if !(0.0..=1.).contains(&inf.weight) {
            return Err("invalid influence weight".into());
        }
        let index = *indices
            .get(inf.joint_id.as_str())
            .ok_or("unknown influence ID")?;
        result.push((index, inf.weight));
    }
    result.sort_unstable_by_key(|p| p.0);
    if result.windows(2).any(|p| p[0].0 == p[1].0) {
        return Err("duplicate joint in weight row".into());
    }
    let sum = result.iter().map(|p| p.1).sum::<f64>();
    *max_error = max_error.max((sum - 1.).abs());
    if *max_error > WEIGHT_EPSILON {
        return Err("weight sum outside tolerance".into());
    }
    for (_, value) in &mut result {
        *value /= sum;
    }
    Ok(result)
}
