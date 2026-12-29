//! Restricted least squares over the faces of a small probability simplex.
use crate::{add, dot, len, mul, sub, V};

pub(super) struct Sample {
    pub positions: Vec<V>,
    pub target: V,
}

pub(super) struct Problem<'a> {
    pub samples: &'a [Sample],
    pub prior: &'a [f64],
    pub regularization_sq: f64,
}

impl Sample {
    fn residual(&self, x: &[f64]) -> V {
        self.positions
            .iter()
            .zip(x)
            .fold(mul(self.target, -1.), |p, (&a, &w)| add(p, mul(a, w)))
    }
}

/// Solve a positive definite system of order at most seven. Fail closed
/// when the regularizer is too small relative to the coordinate scale.
fn cholesky(mut a: [[f64; 7]; 7], mut b: [f64; 7], n: usize) -> Result<[f64; 7], String> {
    let largest = (0..n).map(|i| a[i][i]).fold(0., f64::max);
    for i in 0..n {
        for j in 0..=i {
            let v = a[i][j] - (0..j).map(|k| a[i][k] * a[j][k]).sum::<f64>();
            if i == j {
                if !v.is_finite() || v <= largest * f64::EPSILON * 64. {
                    return Err("ill-conditioned skin fit, check units and regularization".into());
                }
                a[i][j] = v.sqrt();
            } else {
                a[i][j] = v / a[j][j];
            }
        }
        b[i] = (b[i] - (0..i).map(|j| a[i][j] * b[j]).sum::<f64>()) / a[i][i];
    }
    for i in (0..n).rev() {
        b[i] = (b[i] - (i + 1..n).map(|j| a[j][i] * b[j]).sum::<f64>()) / a[i][i];
    }
    Ok(b)
}

impl Problem<'_> {
    pub fn errors(&self, x: &[f64]) -> Vec<f64> {
        self.samples.iter().map(|s| len(s.residual(x))).collect()
    }

    fn objective(&self, x: &[f64]) -> f64 {
        let mse = self
            .samples
            .iter()
            .map(|s| {
                let diff = s.residual(x);
                dot(diff, diff)
            })
            .sum::<f64>()
            / self.samples.len() as f64;
        mse + self.regularization_sq
            * self
                .prior
                .iter()
                .zip(x)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
    }

    /// Upper bound on suboptimality in exact arithmetic by linearization.
    pub fn gap(&self, x: &[f64]) -> f64 {
        let mut gradient: Vec<_> = self
            .prior
            .iter()
            .zip(x)
            .map(|(a, b)| 2. * self.regularization_sq * (b - a))
            .collect();
        for s in self.samples {
            let r = s.residual(x);
            for (g, &p) in gradient.iter_mut().zip(&s.positions) {
                *g += 2. * dot(sub(p, s.positions[0]), r) / self.samples.len() as f64;
            }
        }
        let minimum = gradient.iter().copied().fold(f64::INFINITY, f64::min);
        gradient
            .iter()
            .zip(x)
            .map(|(value, w)| (value - minimum) * w)
            .sum()
    }

    fn on_face(&self, active: &[usize]) -> Result<Option<Vec<f64>>, String> {
        // Eliminate the first active weight via w0 = 1 - sum(other weights).
        let anchor = active[0];
        let free = &active[1..];
        let mut h = [[0.; 7]; 7];
        let mut rhs = [0.; 7];
        let count = self.samples.len() as f64;
        for (i, &u) in free.iter().enumerate() {
            rhs[i] = self.regularization_sq * (1. + self.prior[u] - self.prior[anchor]);
            h[i][..i].fill(self.regularization_sq);
            h[i][i] = 2. * self.regularization_sq;
            for sample in self.samples {
                let start = sample.positions[anchor];
                let delta = sub(sample.positions[u], start);
                rhs[i] += dot(delta, sub(sample.target, start)) / count;
                for (j, &v) in free[..=i].iter().enumerate() {
                    h[i][j] += dot(delta, sub(sample.positions[v], start)) / count;
                }
            }
        }
        let weights = cholesky(h, rhs, free.len())?;
        let mut x = vec![0.; self.prior.len()];
        x[anchor] = 1. - weights[..free.len()].iter().sum::<f64>();
        for (&u, w) in free.iter().zip(weights) {
            x[u] = w;
        }
        if x.iter().any(|w| !w.is_finite()) {
            return Err("nonfinite skin fit".into());
        }
        if x.iter().any(|&w| w < 0.) {
            return Ok(None);
        }
        Ok(Some(x))
    }

    pub fn solve(&self) -> Result<Vec<f64>, String> {
        let mut best = self.prior.to_vec();
        let mut cost = self.objective(&best);
        for mask in 1usize..(1 << self.prior.len()) {
            let active: Vec<_> = (0..self.prior.len())
                .filter(|i| mask & (1 << i) != 0)
                .collect();
            if let Some(candidate) = self.on_face(&active)? {
                let item = self.objective(&candidate);
                if item < cost {
                    cost = item;
                    best = candidate;
                }
            }
        }
        Ok(best)
    }
}
