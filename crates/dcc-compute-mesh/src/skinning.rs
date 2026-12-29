//! Common linear blend skinning math for evaluation and simplification.
use crate::{add, cross, dot, len, mul, sub, V};
use serde::{Deserialize, Serialize};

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

fn transform(m: &Transform, p: V) -> V {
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
            let local = transform(&joints[i].inverse_bind, point);
            result = add(result, mul(transform(&world[i], local), weight));
        }
    }
    result
}
