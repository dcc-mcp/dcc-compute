//! Periodic pressure solve on the complete lattice. Pressure couples distant
//! cells, so sparse transport never silently truncates the linear system.
use crate::{
    grid::{Field, Index, Shape},
    Request,
};

pub(crate) fn divergence(field: &Field, p: Index, h: f64) -> f64 {
    (0..3)
        .map(|k| {
            let prev = field.shape.neighbor(p, k, -1);
            field.get(p).velocity[k] - field.get(prev).velocity[k]
        })
        .sum::<f64>()
        / h
}
fn laplace(shape: Shape, x: &[f64], out: &mut [f64]) {
    for (i, value) in out.iter_mut().enumerate() {
        let p = shape.point(i);
        let mut sum = 0.;
        for k in 0..3 {
            sum +=
                x[shape.index(shape.neighbor(p, k, 1))] + x[shape.index(shape.neighbor(p, k, -1))];
        }
        *value = 6. * x[i] - sum;
    }
}

fn inner(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn gauge(x: &mut [f64]) {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    x.iter_mut().for_each(|v| *v -= mean);
}
fn peak(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).fold(0., f64::max)
}

#[derive(Debug, serde::Serialize)]
pub struct Projection {
    pub iterations: usize,
    pub before_max_s_inv: f64,
    pub after_max_s_inv: f64,
    pub residual_max_pa: f64,
    pub scratch_values: usize,
}

pub(super) fn solve(field: &mut Field, q: &Request) -> Result<Projection, String> {
    let h = q.state.voxel_m;
    let shape = field.shape;
    let n = shape.count();
    let scale = q.reference_density_kg_m3 * h * h / q.dt_s;
    let mut b: Vec<_> = (0..n)
        .map(|i| -scale * divergence(field, shape.point(i), h))
        .collect();
    let before = peak(&b) / scale;
    if before <= q.divergence_tolerance_s_inv {
        return Ok(Projection {
            iterations: 0,
            before_max_s_inv: before,
            after_max_s_inv: before,
            residual_max_pa: peak(&b),
            scratch_values: n,
        });
    }
    gauge(&mut b);
    let mut pressure = vec![0.; n];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut ap = vec![0.; n];
    let mut rr = inner(&r, &r);
    for iteration in 1..=q.max_pressure_iterations {
        laplace(shape, &p, &mut ap);
        let pap = inner(&p, &ap);
        if !pap.is_finite() || pap <= 0. || !rr.is_finite() {
            return Err("invalid pressure system".into());
        }
        let alpha = rr / pap;
        for i in 0..n {
            pressure[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        gauge(&mut r);
        if peak(&r) <= q.divergence_tolerance_s_inv * scale {
            gauge(&mut pressure);
            laplace(shape, &pressure, &mut ap);
            let residual = ap
                .iter()
                .zip(&b)
                .map(|(a, x)| (a - x).abs())
                .fold(0., f64::max);
            if !residual.is_finite() || residual > q.divergence_tolerance_s_inv * scale {
                return Err("recomputed pressure residual exceeds limit".into());
            }
            let correction = q.dt_s / (q.reference_density_kg_m3 * h);
            for i in 0..n {
                let cell = shape.point(i);
                let mut v = field.get(cell);
                for k in 0..3 {
                    let other = shape.index(shape.neighbor(cell, k, 1));
                    v.velocity[k] -= correction * (pressure[other] - pressure[i]);
                }
                field.set(cell, v)?;
            }
            let after = (0..n)
                .map(|i| divergence(field, shape.point(i), h).abs())
                .fold(0., f64::max);
            if after > q.divergence_tolerance_s_inv || !after.is_finite() {
                return Err("post-projection divergence exceeds limit".into());
            }
            return Ok(Projection {
                iterations: iteration,
                before_max_s_inv: before,
                after_max_s_inv: after,
                residual_max_pa: residual,
                scratch_values: 5 * n,
            });
        }
        let next = inner(&r, &r);
        let beta = next / rr;
        for i in 0..n {
            p[i] = r[i] + beta * p[i]
        }
        rr = next;
    }
    Err("pressure iteration budget exhausted".into())
}
