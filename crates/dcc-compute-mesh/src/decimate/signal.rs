//! Optional texture signal on the first UV set. Use in-memory, bottom-up
//! samples supplied by the adapter. No file or host access occurs here.
use super::{surface::Surface, Quadric};
use crate::{cross, dot, mul, sub, topology::Topology, Object, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Signal {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}
impl Signal {
    pub(super) fn validate(&self) -> Result<usize, String> {
        if !(2..=2048).contains(&self.width)
            || !(2..=2048).contains(&self.height)
            || self.rgb.len() != self.width * self.height * 3
        {
            return Err("invalid RGB signal size".into());
        }
        Ok(self.rgb.len())
    }
    pub(super) fn sample(&self, uv: [f64; 2]) -> V {
        let [u, v] = uv;
        let x = u.rem_euclid(1.) * self.width as f64 - 0.5;
        let y = v.rem_euclid(1.) * self.height as f64 - 0.5;
        let at = |i: i32, j: i32| {
            let x = (x.floor() as i32 + i).rem_euclid(self.width as i32) as usize;
            let y = (y.floor() as i32 + j).rem_euclid(self.height as i32) as usize;
            std::array::from_fn(|k| f64::from(self.rgb[(x + y * self.width) * 3 + k]) / 255.)
        };
        let row = |j| crate::lerp(at(0, j), at(1, j), x - x.floor());
        crate::lerp(row(0), row(1), y - y.floor())
    }
    fn detail(&self, uv: [f64; 2]) -> f64 {
        let scale = [self.width, self.height];
        let mut total = 0.;
        for k in 0..2 {
            let mut a = uv;
            let mut b = uv;
            a[k] -= 0.5 / scale[k] as f64;
            b[k] += 0.5 / scale[k] as f64;
            let d = sub(self.sample(a), self.sample(b));
            total += dot(d, d);
        }
        (total / 6.).sqrt()
    }
}

pub(super) struct Metric {
    planes: Vec<Quadric>,
    detail: Vec<f64>,
    weight: f64,
}

impl Metric {
    pub fn build(
        o: &Object,
        t: &Topology,
        surface: &Surface,
        materials: &crate::edit::Materials,
        signals: &BTreeMap<String, Signal>,
        weight: f64,
    ) -> Self {
        let mut planes = vec![Quadric::default(); t.points.len()];
        let mut detail = vec![0_f64; t.points.len()];
        for face in &o.faces {
            let field = &surface.faces[&face.id];
            let signal = &signals[&materials[&face.id]];
            let uv = field.corners.each_ref().map(|c| c.uv[0]);
            let [a, b, c] = face.vertices.map(|i| t.points[i]);
            let u = sub(b, a);
            let v = sub(c, a);
            let n = cross(u, v);
            let scale = dot(n, n);
            let mut contrast = signal.detail(std::array::from_fn(|k| {
                (uv[0][k] + uv[1][k] + uv[2][k]) / 3.
            }));
            for i in 0..3 {
                contrast = contrast.max(signal.detail(uv[i]));
                let d = sub(signal.sample(uv[i]), signal.sample(uv[(i + 1) % 3]));
                contrast = contrast.max((dot(d, d) / 3.).sqrt());
            }
            // Penalize motion across the stronger texture directions. The
            // gradients are the dual basis of the original triangle edges.
            for (k, size) in surface.sets[0].size_px.into_iter().enumerate() {
                let g = crate::add(
                    mul(cross(v, n), (uv[1][k] - uv[0][k]) / scale),
                    mul(cross(n, u), (uv[2][k] - uv[0][k]) / scale),
                );
                let pixels = f64::from(size);
                // Re-anchor at each original vertex so unchanged positions
                // have zero penalty, including across multiple UV charts.
                for &i in &face.vertices {
                    let local =
                        Quadric::plane(g, t.points[i], (pixels * weight * contrast).powi(2) / 3.);
                    planes[i].add(&local);
                    detail[i] = detail[i].max(contrast);
                }
            }
        }
        Self {
            planes,
            detail,
            weight,
        }
    }
    pub fn quadric(&self, a: usize, b: usize) -> Quadric {
        let mut q = self.planes[a];
        q.add(&self.planes[b]);
        q
    }
    pub fn edge(&self, a: usize, b: usize, t: f64) -> f64 {
        let detail = self.detail[a].max(self.detail[b]);
        (self.weight * detail).powi(2) * (t * t + (1. - t).powi(2))
    }
    pub fn merge(&mut self, a: usize, b: usize) {
        let q = self.planes[b];
        self.planes[a].add(&q);
        self.detail[a] = self.detail[a].max(self.detail[b]);
    }
}
