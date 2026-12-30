//! Projected contour edges constrain motion across the outline while
//! allowing tangential simplification along a straight contour.
use super::Quadric;
use crate::{
    cross, dot, len, mul,
    reference_projection::{contour::boundary, raster_triangle},
    sub,
    topology::Topology,
    Object, V,
};

const SIZE: usize = 384;
const VIEWS: usize = 24;

pub(super) fn frame(i: usize) -> [V; 3] {
    // Orthographic coverage is invariant under view reversal.
    let h = (i as f64 + 0.5) / VIEWS as f64;
    let r = (1. - h * h).sqrt();
    let angle = i as f64 * std::f64::consts::PI * (3. - 5f64.sqrt());
    let (s, c) = (libm::sin(angle), libm::cos(angle));
    let x = [-s, c, 0.];
    let z = [c * r, s * r, h];
    [x, cross(z, x), z]
}

pub(super) fn planes(
    o: &Object,
    topology: &Topology,
    p: &[V],
    weight: f64,
) -> Result<Vec<Quadric>, String> {
    let mut qs = vec![Quadric::default(); p.len()];
    let mut lo = p[0];
    let mut hi = p[0];
    for v in p {
        for j in 0..3 {
            lo[j] = lo[j].min(v[j]);
            hi[j] = hi[j].max(v[j]);
        }
    }
    // Subtract the box origin before centering to avoid rounding the
    // midpoint onto an endpoint in a translated, very small object.
    let half_extent = mul(sub(hi, lo), 0.5);
    let scale = (SIZE - 6) as f64 / len(sub(hi, lo));
    let mut work = 512_000_000;
    let empty = vec![false; SIZE * SIZE];
    for view in 0..VIEWS {
        let [u, v, axis] = frame(view);
        let xy: Vec<_> = p
            .iter()
            .map(|&pos| {
                [u, v]
                    .map(|dir| dot(sub(sub(pos, lo), half_extent), dir) * scale + SIZE as f64 / 2.)
            })
            .collect();
        let mut mask = empty.clone();
        let mut signs = Vec::with_capacity(o.faces.len());
        for face in &o.faces {
            let tri = face.vertices.map(|i| xy[i]);
            let [a, b, c] = tri;
            signs.push((b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]));
            raster_triangle(tri, SIZE as u32, SIZE as u32, &mut work, |i, _| {
                mask[i] = true
            })?;
        }
        let mut rim = empty.clone();
        for i in boundary(&mask, &empty, SIZE) {
            if i / SIZE == 0 || i / SIZE + 1 >= SIZE || i % SIZE == 0 || i % SIZE + 1 >= SIZE {
                continue;
            }
            for off in [i - SIZE, i, i + SIZE] {
                rim[off - 1..=off + 1].fill(true);
            }
        }
        for (&(a, b), adj) in &topology.edges {
            if adj.len() == 2 && signs[adj[0]] == signs[adj[1]] {
                continue;
            }
            let mid = |k: usize| ((xy[a][k] + xy[b][k]) * 0.5) as usize;
            if mid(0) >= SIZE || mid(1) >= SIZE || !rim[mid(1) * SIZE + mid(0)] {
                continue;
            }
            let normal = cross(sub(p[b], p[a]), axis);
            let size = len(normal);
            if size <= 1e-15 {
                continue;
            }
            let q = Quadric::plane(mul(normal, 1. / size), p[a], weight);
            qs[a].add(&q);
            qs[b].add(&q);
        }
    }
    Ok(qs)
}
