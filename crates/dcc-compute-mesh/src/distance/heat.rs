//! Lumped FEM heat diffusion followed by a seed-pinned Poisson projection.
use crate::{add, cross, dot, len, mul, sub, topology::Topology, Object, V};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Diagnostics {
    pub time_m2: f64,
    pub diffusion_iterations: usize,
    pub poisson_iterations: usize,
    pub diffusion_relative_residual: f64,
    pub poisson_relative_residual: f64,
    pub negative_count: usize,
}
struct Element {
    indices: [usize; 3],
    area: f64,
    gradient: [V; 3],
}
impl Element {
    fn gradient_of(&self, x: &[f64]) -> V {
        (0..3).fold([0.; 3], |g, k| {
            add(g, mul(self.gradient[k], x[self.indices[k]]))
        })
    }
    fn scatter(&self, vector: V, out: &mut [f64]) {
        for k in 0..3 {
            out[self.indices[k]] += self.area * dot(vector, self.gradient[k]);
        }
    }
}
fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cg(
    elements: &[Element],
    mass: &[f64],
    scale: f64,
    free: &[bool],
    mut rhs: Vec<f64>,
) -> Result<(Vec<f64>, usize, f64), String> {
    let n = mass.len();
    let mut diag = mass.to_vec();
    for f in elements {
        for k in 0..3 {
            diag[f.indices[k]] += scale * f.area * dot(f.gradient[k], f.gradient[k]);
        }
    }
    for i in 0..n {
        if !free[i] {
            rhs[i] = 0.;
            diag[i] = 1.;
        }
        if diag[i] <= 0. || !diag[i].is_finite() {
            return Err("singular heat system".into());
        }
    }
    let mut x = vec![0.; n];
    let norm = inner(&rhs, &rhs);
    if norm == 0. {
        return Ok((x, 0, 0.));
    }
    let mut z: Vec<_> = rhs.iter().zip(&diag).map(|(q, d)| q / d).collect();
    let mut p = z.clone();
    let mut weighted = inner(&rhs, &z);
    let mut ap = vec![0.; n];
    for iteration in 1..=512 {
        for i in 0..n {
            ap[i] = p[i] * mass[i]
        }
        for f in elements {
            f.scatter(mul(f.gradient_of(&p), scale), &mut ap)
        }
        let denominator = inner(&p, &ap);
        if !denominator.is_finite() || denominator <= 0. {
            return Err("unstable heat system".into());
        }
        let alpha = weighted / denominator;
        for i in 0..n {
            if !free[i] {
                continue;
            }
            x[i] += alpha * p[i];
            rhs[i] -= alpha * ap[i];
            z[i] = rhs[i] / diag[i];
        }
        let relative = (inner(&rhs, &rhs) / norm).sqrt();
        if relative <= 1e-10 && x.iter().all(|v| v.is_finite()) {
            return Ok((x, iteration, relative));
        }
        let next = inner(&rhs, &z);
        for i in 0..n {
            p[i] = z[i] + (next / weighted) * p[i]
        }
        weighted = next;
    }
    Err("heat comparison did not converge in 512 iterations".into())
}

pub(super) fn solve(
    mesh: &Topology,
    o: &Object,
    seeds: &[bool],
    reached: &[bool],
) -> Result<(Vec<f64>, Diagnostics), String> {
    let n = seeds.len();
    if n > 8192 || o.faces.len() > 16384 {
        return Err("heat comparison budget exceeded".into());
    }
    let mut mass = vec![0.; n];
    let mut elements = vec![];
    let mut lengths = 0.;
    let mut count = 0;
    for &(i, j) in mesh.edges.keys() {
        if reached[i] {
            lengths += len(sub(mesh.points[i], mesh.points[j]));
            count += 1
        }
    }
    let time_m2 = (lengths / (count as f64)).powi(2);
    for f in &o.faces {
        if !reached[f.vertices[0]] {
            continue;
        }
        let [a, b, c] = f.vertices.map(|i| mesh.points[i]);
        let normal = cross(sub(b, a), sub(c, a));
        let area = len(normal) * 0.5;
        let gradient = [sub(c, b), sub(a, c), sub(b, a)]
            .map(|edge| mul(cross(normal, edge), 1. / dot(normal, normal)));
        for i in f.vertices {
            mass[i] += area / 3.;
        }
        elements.push(Element {
            indices: f.vertices,
            area,
            gradient,
        })
    }
    let impulse = seeds.iter().map(|&s| if s { 1. } else { 0. }).collect();
    let (temperature, diffusion_iterations, diffusion_relative_residual) =
        cg(&elements, &mass, time_m2, reached, impulse)?;
    let mut rhs = vec![0.; n];
    for f in &elements {
        let g = f.gradient_of(&temperature);
        let mag = len(g);
        if mag == 0. && !f.indices.iter().all(|&i| seeds[i]) {
            return Err("unresolved heat gradient, use edge paths or smaller patches".into());
        }
        if mag > 0. {
            f.scatter(mul(g, -1. / mag), &mut rhs)
        }
    }
    let free: Vec<_> = (0..n).map(|i| reached[i] && !seeds[i]).collect();
    mass.fill(0.);
    let (v, poisson_iterations, poisson_relative_residual) = cg(&elements, &mass, 1., &free, rhs)?;
    let negative_count = v.iter().filter(|&&x| x < 0.).count();
    Ok((
        v,
        Diagnostics {
            time_m2,
            diffusion_iterations,
            poisson_iterations,
            diffusion_relative_residual,
            poisson_relative_residual,
            negative_count,
        },
    ))
}
