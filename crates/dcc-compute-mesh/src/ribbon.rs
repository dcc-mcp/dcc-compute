//! Two-rail strip dynamics in world metres with a rigidly driven root.
use crate::{
    add, cross, dot, finite, len, mul,
    skinning::{rigid, transform, Transform},
    sub,
    topology::id,
    xpbd::{
        step_with_twist,
        twist::{angle_gradient, residual, Twist},
        XpbdConfig, XpbdConstraint, XpbdParticle,
    },
    Unit, V,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub start_s: f64,
    pub dt_s: f64,
    /// Root-to-tip rows, left edge then right edge. Rows zero and one are fixed.
    pub rows: Vec<[XpbdParticle; 2]>,
    /// Absolute rigid maps from rest space to each end-of-step owner frame.
    pub root_frames: Vec<Transform>,
    pub iterations: usize,
    pub gravity_m_s2: V,
    pub damping_per_s: f64,
    pub friction: f64,
    pub thickness_m: f64,
    pub floor_y_m: f64,
    pub tolerance_m: f64,
    pub stretch_compliance: f64,
    pub shear_compliance: f64,
    pub bend_compliance: f64,
    pub twist_compliance: Option<f64>,
    pub max_energy_j: f64,
}

#[derive(Debug, Serialize)]
pub struct Event {
    pub particle_id: String,
    pub entering: bool,
    pub time_s: f64,
}

#[derive(Debug, Serialize)]
pub struct Sample {
    pub time_s: f64,
    pub particles: Vec<XpbdParticle>,
    pub root_drift_m: f64,
    pub max_distance_error_m: f64,
    pub max_rail_stretch_m: f64,
    pub max_bend_deg: f64,
    pub max_twist_error_deg: f64,
    pub max_penetration_m: f64,
    pub kinetic_energy_j: f64,
    pub tip_displacement_m: f64,
    pub contacting: Vec<String>,
    pub events: Vec<Event>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub dt_s: f64,
    pub iterations: usize,
    pub floor_y_m: f64,
    pub thickness_m: f64,
    pub tolerance_m: f64,
    pub twist_compliance: Option<f64>,
    pub friction: f64,
    pub triangles: Vec<[String; 3]>,
    pub initial_contact: Vec<String>,
    pub samples: Vec<Sample>,
    pub scope: &'static str,
}

fn validate(q: &Request) -> Result<(), String> {
    let n = q.rows.len();
    let steps = q.root_frames.len();
    let floor = q.floor_y_m + q.thickness_m;
    if q.schema_version != 1
        || !id(&q.revision)
        || !(4..=128).contains(&n)
        || !(1..=512).contains(&steps)
        || !(1..=128).contains(&q.iterations)
        || 2 * n * steps > 32_768
        || n * steps * q.iterations * 10 > 8_000_000
        || !q.start_s.is_finite()
        || !(1e-7..=1.).contains(&q.dt_s)
        || !finite(q.gravity_m_s2)
        || !(0.0..=1e3).contains(&q.damping_per_s)
        || !(0.0..=10.).contains(&q.friction)
        || !(0.0..=1e3).contains(&q.thickness_m)
        || !(1e-12..=1.).contains(&q.tolerance_m)
        || !floor.is_finite()
        || !(floor + q.tolerance_m).is_finite()
        || [
            q.stretch_compliance,
            q.shear_compliance,
            q.bend_compliance,
            q.twist_compliance.unwrap_or(0.),
        ]
        .iter()
        .any(|c| !(0.0..=1e6).contains(c))
    {
        return Err("invalid ribbon metadata, parameter range or work budget".into());
    }
    for (i, p) in q.rows.iter().flatten().enumerate() {
        if !id(&p.id)
            || !finite(p.position)
            || !finite(p.velocity)
            || p.position.iter().any(|v| v.abs() > 1e6)
            || p.position[1] < floor
            || (i < 4) != (p.inverse_mass == 0.)
        {
            return Err("expected exactly two driven rows and no initial floor overlap".into());
        }
    }
    if q.root_frames.iter().any(|m| !rigid(m, 1e-8)) {
        return Err("expected finite rigid owner transforms".into());
    }
    Ok(())
}

fn distance(a: &XpbdParticle, b: &XpbdParticle) -> f64 {
    len(sub(a.position, b.position))
}
fn center(row: &[XpbdParticle]) -> V {
    mul(add(row[0].position, row[1].position), 0.5)
}

struct Strip {
    lengths: Vec<XpbdConstraint>,
    twist: Vec<Twist>,
    rest_angles: Vec<f64>,
    triangles: Vec<[String; 3]>,
}

fn strip(q: &Request, p: &[XpbdParticle]) -> Result<Strip, String> {
    let mut lengths = vec![];
    let mut twist = vec![];
    let mut rest_angles = vec![];
    let mut triangles = vec![];
    let mut connect = |a: usize, b: usize, compliance: f64| -> Result<(), String> {
        let d = distance(&p[a], &p[b]);
        if d <= q.tolerance_m {
            return Err("collapsed ribbon link".into());
        }
        if a >= 4 || b >= 4 {
            lengths.push(XpbdConstraint::Distance {
                a: p[a].id.clone(),
                b: p[b].id.clone(),
                rest_length_m: d,
                compliance,
            });
        }
        Ok(())
    };
    for i in (0..p.len()).step_by(2) {
        connect(i, i + 1, q.stretch_compliance)?;
        if i < 2 {
            continue;
        }
        for side in 0..2 {
            connect(i + side, i - 2 + side, q.stretch_compliance)?;
            connect(i + side, i - 2 + (1 - side), q.shear_compliance)?;
            if i >= 4 {
                connect(i + side, i - 4 + side, q.bend_compliance)?;
            }
        }
        let indices = [i - 2, i - 1, i, i + 1];
        let rest_rad = angle_gradient(indices.map(|j| p[j].position))?.0;
        rest_angles.push(rest_rad);
        if let Some(compliance) = q.twist_compliance.filter(|_| i >= 4) {
            twist.push(Twist {
                indices,
                rest_rad,
                compliance,
            });
        }
        for tri in [[i - 2, i - 1, i], [i, i - 1, i + 1]] {
            triangles.push(tri.map(|k| p[k].id.clone()));
        }
    }
    for particle in &p[4..] {
        lengths.push(XpbdConstraint::PlaneNonPenetration {
            particle: particle.id.clone(),
            plane_point: [0., q.floor_y_m, 0.],
            plane_normal: [0., 1., 0.],
            margin_m: q.thickness_m,
            compliance: 0.,
        });
    }
    Ok(Strip {
        lengths,
        twist,
        rest_angles,
        triangles,
    })
}

fn shape_errors(
    p: &[XpbdParticle],
    rest: &[XpbdParticle],
    angles: &[f64],
) -> Result<(f64, f64, f64), String> {
    let (mut stretch, mut bend, mut twist) = (0_f64, 0_f64, 0_f64);
    for (cell, &reference) in angles.iter().enumerate() {
        let i = cell * 2;
        for j in [i, i + 1] {
            stretch =
                stretch.max((distance(&p[j], &p[j + 2]) - distance(&rest[j], &rest[j + 2])).abs());
        }
        let current = angle_gradient([i, i + 1, i + 2, i + 3].map(|j| p[j].position))?.0;
        twist = twist.max(residual(current, reference)?.abs().to_degrees());
        for [a, b, c] in [[i, i + 1, i + 2], [i + 2, i + 1, i + 3]] {
            let ac = sub(p[c].position, p[a].position);
            let ab = sub(p[b].position, p[a].position);
            if len(cross(ac, ab)) <= 1e-12 * len(ac).max(len(ab)).powi(2) {
                return Err("collapsed ribbon face".into());
            }
        }
        if i > 0 {
            let u = sub(center(&p[i..]), center(&p[i - 2..]));
            let v = sub(center(&p[i + 2..]), center(&p[i..]));
            bend = bend.max(libm::atan2(len(cross(u, v)), dot(u, v)).to_degrees());
        }
    }
    Ok((stretch, bend, twist))
}

/// Distance and angle compliance share the XPBD step. Only the first two
/// rows are kinematic. Contacts refer to free particles and one plane.
pub fn simulate(q: Request) -> Result<Report, String> {
    validate(&q)?;
    let rest: Vec<_> = q.rows.iter().flatten().cloned().collect();
    let strip = strip(&q, &rest)?;
    shape_errors(&rest, &rest, &strip.rest_angles)?;
    let cfg = XpbdConfig {
        unit: Unit::Meters,
        dt_s: q.dt_s,
        max_substeps: 1,
        max_iterations: q.iterations,
        max_constraint_evals: (strip.lengths.len() + strip.twist.len()) * q.iterations,
        max_penetration_m: q.tolerance_m,
        max_kinetic_energy_j: q.max_energy_j,
    };
    let floor = q.floor_y_m + q.thickness_m;
    let contact = floor + q.tolerance_m;
    let ids = |p: &[XpbdParticle]| {
        p.iter()
            .skip(4)
            .filter(|p| p.position[1] <= contact)
            .map(|p| p.id.clone())
            .collect()
    };
    let initial_contact = ids(&rest);
    let mut p = rest.clone();
    let mut samples = Vec::with_capacity(q.root_frames.len());
    let mut time = q.start_s;
    let damping = libm::exp(-q.damping_per_s * q.dt_s);
    for frame in &q.root_frames {
        let next = time + q.dt_s;
        if !next.is_finite() || next <= time {
            return Err("unrepresentable ribbon time".into());
        }
        for j in 0..4 {
            let target = transform(frame, rest[j].position);
            if target[1] < floor {
                return Err("driven root crosses floor".into());
            }
            p[j].velocity = mul(sub(target, p[j].position), 1. / q.dt_s);
            p[j].position = target;
        }
        for v in &mut p[4..] {
            v.velocity = mul(v.velocity, damping);
        }
        let solved = step_with_twist(
            &p,
            &strip.lengths,
            &cfg,
            q.gravity_m_s2,
            &strip.twist,
            q.friction,
        )?;
        let mut events = vec![];
        for (old, new) in p.iter().zip(&solved.particles).skip(4) {
            let (a, b) = (old.position[1], new.position[1]);
            if (a <= contact) != (b <= contact) {
                let t = ((contact - a) / (b - a)).clamp(0., 1.);
                events.push(Event {
                    particle_id: old.id.clone(),
                    entering: b <= contact,
                    time_s: time + t * q.dt_s,
                });
            }
        }
        events.sort_by(|a, b| {
            a.time_s
                .total_cmp(&b.time_s)
                .then_with(|| a.particle_id.cmp(&b.particle_id))
        });
        p = solved.particles;
        let root_drift_m = (0..4)
            .map(|j| len(sub(p[j].position, transform(frame, rest[j].position))))
            .fold(0., f64::max);
        let (max_rail_stretch_m, max_bend_deg, max_twist_error_deg) =
            shape_errors(&p, &rest, &strip.rest_angles)?;
        time = next;
        samples.push(Sample {
            time_s: time,
            root_drift_m,
            max_distance_error_m: solved.max_distance_error_m,
            max_rail_stretch_m,
            max_bend_deg,
            max_twist_error_deg,
            max_penetration_m: solved.max_penetration_m,
            kinetic_energy_j: solved.kinetic_energy_j,
            tip_displacement_m: len(sub(
                center(&p[p.len() - 2..]),
                center(&rest[rest.len() - 2..]),
            )),
            contacting: ids(&p),
            events,
            particles: p.clone(),
        });
    }
    Ok(Report {
        schema_version: 1,
        revision: q.revision,
        dt_s: q.dt_s,
        iterations: q.iterations,
        floor_y_m: q.floor_y_m,
        thickness_m: q.thickness_m,
        tolerance_m: q.tolerance_m,
        twist_compliance: q.twist_compliance,
        friction: q.friction,
        triangles: strip.triangles,
        initial_contact,
        samples,
        scope: "two pinned rows and one horizontal floor; no self or inter-card collision",
    })
}
