//! MAC velocity advection and conservative tracer fluxes. Stencil offsets
//! wrap at the periodic box. The support halo is valid for one-cell motion.
use crate::{
    grid::{Field, Index, CAP, MAX_DENSITY, MAX_TEMPERATURE_DELTA},
    Cell, Request, V,
};

/// Advect a staggered velocity component from its own face lattice.
fn face(field: &Field, p: Index, k: usize, dt_over_h: f64) -> Result<f64, String> {
    let shape = field.shape;
    let mut base = p;
    let mut weights = [0.; 3];
    for (a, weight) in weights.iter_mut().enumerate() {
        let u = if a == k {
            field.velocity(p, a)
        } else {
            let right = shape.neighbor(p, k, 1);
            (field.velocity(p, a)
                + field.velocity(right, a)
                + field.velocity(shape.neighbor(p, a, -1), a)
                + field.velocity(shape.neighbor(right, a, -1), a))
                * 0.25
        };
        let shift = -dt_over_h * u;
        if shift.abs() > 1. {
            return Err("MAC displacement exceeds one cell".into());
        }
        let lower = shift.floor();
        base = shape.neighbor(base, a, lower as isize);
        *weight = shift - lower;
    }
    let mut value = 0.;
    for corner in 0..8 {
        let mut cell = base;
        let mut factor = 1.;
        for (axis, &w) in weights.iter().enumerate() {
            if corner & (1 << axis) != 0 {
                cell = shape.neighbor(cell, axis, 1);
                factor *= w
            } else {
                factor *= 1. - w
            }
        }
        if factor != 0. {
            value += factor * field.get(cell).velocity[k]
        }
    }
    Ok(value)
}

pub(super) fn velocity(field: &Field, q: &Request) -> Result<(Field, usize), String> {
    let work = field.work(true);
    let mut result = field.empty_like();
    let scale = q.dt_s / q.state.voxel_m;
    for &t in &work {
        for p in field.shape.points(t) {
            let mut c = field.get(p);
            for k in 0..3 {
                c.velocity[k] = face(field, p, k, scale)?;
            }
            let neighbor = field.get(field.shape.neighbor(p, 1, 1));
            c.velocity[1] +=
                0.5 * q.dt_s * q.buoyancy_m_s2_k * (c.temperature + neighbor.temperature);
            result.set(p, c)?;
        }
    }
    Ok((result, work.len() * CAP))
}

pub(super) struct Transport {
    pub field: Field,
    pub courant: f64,
    pub seam_mass_kg: V,
    pub visits: usize,
}

// A sparse background may have no visited cells. Scale each face before
// summing, exactly as in the tracer stencil, even when the work list is empty.
pub(super) fn background_courant(q: &Request) -> f64 {
    let dt_h = q.dt_s / q.state.voxel_m;
    q.state
        .background_m_s
        .iter()
        .map(|v| (v * dt_h).abs())
        .sum()
}

pub(super) fn tracers(field: &Field, q: &Request) -> Result<Transport, String> {
    let work = field.work(true);
    let mut result = field.empty_like();
    let h = q.state.voxel_m;
    let dt_h = q.dt_s / h;
    let visits = work.len() * CAP;
    let mut courant = if visits < field.shape.count() {
        background_courant(q)
    } else {
        0.
    };
    let mut seam = [0.; 3];
    for &t in &work {
        for p in field.shape.points(t) {
            let c = field.get(p);
            let mut outgoing = 0.;
            let mut balanced_faces = true;
            let mut mass = 0.;
            let mut heat = 0.;
            for k in 0..3 {
                let behind = field.shape.neighbor(p, k, -1);
                let ahead = field.shape.neighbor(p, k, 1);
                let left = field.get(behind);
                let right = field.get(ahead);
                let a = (field.background[k] + left.velocity[k]) * dt_h;
                let b = (field.background[k] + c.velocity[k]) * dt_h;
                balanced_faces &= a == b;
                outgoing += b.max(0.) + (-a).max(0.);
                mass += a.max(0.) * left.density + (-b).max(0.) * right.density;
                heat += a.max(0.) * left.temperature + (-b).max(0.) * right.temperature;
                if p[k] + 1 == field.shape.0[k] {
                    seam[k] += h.powi(3) * (b.max(0.) * c.density + b.min(0.) * right.density);
                }
            }
            if outgoing > 1. {
                return Err("outgoing tracer Courant number exceeds one".into());
            }
            courant = courant.max(outgoing);
            let mut next = Cell {
                density: (1. - outgoing) * c.density + mass,
                temperature: (1. - outgoing) * c.temperature + heat,
                velocity: c.velocity,
            };
            // Equal opposite face speeds give a convex combination of valid
            // tracers. Only rounding can exceed their bounds in this case.
            // Keep the strict check for compressive flow and for input data.
            if balanced_faces {
                next.density = next.density.min(MAX_DENSITY);
                next.temperature = next
                    .temperature
                    .clamp(-MAX_TEMPERATURE_DELTA, MAX_TEMPERATURE_DELTA);
            }
            result.set(p, next)?;
        }
    }
    Ok(Transport {
        field: result,
        courant,
        seam_mass_kg: seam,
        visits,
    })
}
