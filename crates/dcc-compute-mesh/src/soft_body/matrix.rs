//! Three-dimensional material frames stored as columns. World positions use metres.
use crate::{add, cross, dot, len, mul, sub, V};

pub type Matrix = [V; 3];

pub(super) fn edges([a, b, c, d]: [V; 4]) -> Matrix {
    [sub(b, a), sub(c, a), sub(d, a)]
}

pub(super) fn determinant([a, b, c]: Matrix) -> f64 {
    dot(a, cross(b, c))
}

pub(super) fn transform(m: Matrix, x: V) -> V {
    add(add(mul(m[0], x[0]), mul(m[1], x[1])), mul(m[2], x[2]))
}

pub(super) fn inverse_transpose([a, b, c]: Matrix, det: f64) -> Matrix {
    [cross(b, c), cross(c, a), cross(a, b)].map(|v| mul(v, 1. / det))
}

pub(super) fn gradient(deformed: Matrix, reference_inverse_t: Matrix) -> Matrix {
    std::array::from_fn(|j| transform(deformed, reference_inverse_t.map(|v| v[j])))
}

fn difference(a: Matrix, b: Matrix) -> f64 {
    (0..3).map(|i| len(sub(a[i], b[i]))).fold(0., f64::max)
}

/// Positive determinant polar factor. Iterates must stay nonsingular.
fn rotation(mut x: Matrix) -> Result<Matrix, String> {
    for _ in 0..32 {
        let det = determinant(x);
        if !det.is_finite() || det <= 1e-12 {
            return Err("polar factor outside working range".into());
        }
        let it = inverse_transpose(x, det);
        let next = std::array::from_fn(|i| mul(add(x[i], it[i]), 0.5));
        if difference(x, next) <= 1e-13 {
            if (determinant(next) - 1.).abs() <= 1e-9
                && difference(next, inverse_transpose(next, determinant(next))) <= 1e-9
            {
                return Ok(next);
            }
            break;
        }
        x = next;
    }
    Err("polar decomposition did not converge".into())
}

/// Corotated small-strain energy density and first Piola stress.
/// The rotation is stationary under infinitesimal rigid variations.
pub(super) fn response(f: Matrix, mu: f64, lambda: f64) -> Result<(f64, Matrix), String> {
    let r = rotation(f)?;
    let delta: Matrix = std::array::from_fn(|i| sub(f[i], r[i]));
    let trace = (0..3).map(|i| dot(delta[i], r[i])).sum::<f64>();
    let squared = delta.iter().map(|&v| dot(v, v)).sum::<f64>();
    let density = mu * squared + 0.5 * lambda * trace * trace;
    let stress = std::array::from_fn(|i| add(mul(delta[i], 2. * mu), mul(r[i], lambda * trace)));
    Ok((density, stress))
}
