//! A single planar strand attached to a prescribed moving root.
use crate::{
    cross, dot, finite, len, sub,
    xpbd::{step_xpbd, XpbdConfig, XpbdConstraint, XpbdParticle},
    Unit, V,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strand {
    pub schema_version: u32,
    pub revision: String,
    pub start_s: f64,
    pub dt_s: f64,
    pub particles: Vec<XpbdParticle>,
    /// End-of-step world positions. The initial root is particles[0].
    pub root_positions_m: Vec<V>,
    pub gravity_m_s2: V,
    pub iterations: usize,
    pub floor_y_m: f64,
    pub thickness_m: f64,
    pub tolerance_m: f64,
    pub stretch_compliance: f64,
    pub bend_compliance: Option<f64>,
    pub max_energy_j: f64,
}
#[derive(Debug, Serialize)]
pub struct Sample {
    pub time_s: f64,
    pub particles: Vec<XpbdParticle>,
    pub contacting: Vec<String>,
    pub contact_start: Vec<String>,
    pub contact_end: Vec<String>,
    pub max_stretch_m: f64,
    pub max_bend_deg: f64,
    pub max_penetration_m: f64,
    pub kinetic_energy_j: f64,
    pub root_drift_m: f64,
    pub tip_displacement_m: f64,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub root_id: String,
    pub dt_s: f64,
    pub thickness_m: f64,
    pub floor_y_m: f64,
    pub tolerance_m: f64,
    pub initial_contact: Vec<String>,
    pub samples: Vec<Sample>,
    pub scope: &'static str,
}
fn positions_ok(p: V, z: f64) -> bool {
    finite(p) && p[2] == z && p.iter().all(|x| x.abs() <= 1e12)
}
fn bending(p: &[XpbdParticle]) -> f64 {
    p.windows(3)
        .map(|w| {
            let a = sub(w[1].position, w[0].position);
            let b = sub(w[2].position, w[1].position);
            libm::atan2(len(cross(a, b)), dot(a, b)).to_degrees()
        })
        .fold(0., f64::max)
}
pub fn simulate(r: Strand) -> Result<Report, String> {
    let n = r.particles.len();
    let steps = r.root_positions_m.len();
    if r.schema_version != 1
        || !crate::topology::id(&r.revision)
        || !(3..=256).contains(&n)
        || !(1..=512).contains(&steps)
        || !(1..=128).contains(&r.iterations)
        || n * steps > 16384
        || n * steps * r.iterations * 3 > 4_000_000
        || !r.start_s.is_finite()
        || !r.dt_s.is_finite()
        || r.dt_s <= 0.
        || !r.floor_y_m.is_finite()
        || !r.tolerance_m.is_finite()
        || r.tolerance_m <= 0.
        || !r.thickness_m.is_finite()
        || r.thickness_m < 0.
        || !positions_ok(r.gravity_m_s2, 0.)
    {
        return Err("invalid strand contract, planar gravity, time or work limit".into());
    }
    let z = r.particles[0].position[2];
    let floor = r.floor_y_m + r.thickness_m;
    if !floor.is_finite()
        || !(floor + r.tolerance_m).is_finite()
        || r.particles.iter().enumerate().any(|(i, p)| {
            !crate::topology::id(&p.id)
                || !positions_ok(p.position, z)
                || !positions_ok(p.velocity, 0.)
                || (i == 0) != (p.inverse_mass == 0.)
                || p.position[1] < floor
        })
        || r.root_positions_m
            .iter()
            .any(|p| !positions_ok(*p, z) || p[1] < floor)
    {
        return Err(
            "expected one fixed root, planar free span and no initial or root overlap".into(),
        );
    }
    let mut constraints = vec![];
    for (span, compliance) in [(1, Some(r.stretch_compliance)), (2, r.bend_compliance)] {
        let Some(compliance) = compliance else {
            continue;
        };
        for pair in r.particles.windows(span + 1) {
            let d = len(sub(pair[0].position, pair[span].position));
            if d <= r.tolerance_m {
                return Err("collapsed rest link".into());
            }
            constraints.push(XpbdConstraint::Distance {
                a: pair[0].id.clone(),
                b: pair[span].id.clone(),
                rest_length_m: d,
                compliance,
            })
        }
    }
    for p in &r.particles[1..] {
        constraints.push(XpbdConstraint::PlaneNonPenetration {
            particle: p.id.clone(),
            plane_point: [0., r.floor_y_m, 0.],
            plane_normal: [0., 1., 0.],
            margin_m: r.thickness_m,
            compliance: 0.,
        })
    }
    let cfg = XpbdConfig {
        unit: Unit::Meters,
        dt_s: r.dt_s,
        max_substeps: 1,
        max_iterations: r.iterations,
        max_constraint_evals: constraints.len() * r.iterations,
        max_penetration_m: r.tolerance_m,
        max_kinetic_energy_j: r.max_energy_j,
    };
    let near = |p: &XpbdParticle| p.position[1] <= floor + r.tolerance_m;
    let mut current = r.particles.clone();
    let initial_contact = current
        .iter()
        .skip(1)
        .filter(|p| near(p))
        .map(|p| p.id.clone())
        .collect();
    let mut samples = Vec::with_capacity(steps);
    let mut time = r.start_s;
    for root in r.root_positions_m {
        let next = time + r.dt_s;
        if next <= time || !next.is_finite() {
            return Err("invalid strand interval".into());
        }
        time = next;
        current[0].velocity = crate::mul(sub(root, current[0].position), 1. / r.dt_s);
        current[0].position = root;
        let solved = step_xpbd(&current, &constraints, &cfg, r.gravity_m_s2)?;
        let mut start = vec![];
        let mut end = vec![];
        let mut contacting = vec![];
        for (a, b) in current.iter().zip(&solved.particles).skip(1) {
            if near(b) {
                contacting.push(b.id.clone())
            }
            match (near(a), near(b)) {
                (false, true) => start.push(b.id.clone()),
                (true, false) => end.push(b.id.clone()),
                _ => {}
            }
        }
        current = solved.particles;
        let max_stretch_m = current
            .windows(2)
            .zip(r.particles.windows(2))
            .map(|(a, b)| {
                (len(sub(a[0].position, a[1].position)) - len(sub(b[0].position, b[1].position)))
                    .abs()
            })
            .fold(0., f64::max);
        samples.push(Sample {
            time_s: time,
            particles: current.clone(),
            contacting,
            contact_start: start,
            contact_end: end,
            max_stretch_m,
            max_bend_deg: bending(&current),
            max_penetration_m: solved.max_penetration_m,
            kinetic_energy_j: solved.kinetic_energy_j,
            root_drift_m: len(sub(current[0].position, root)),
            tip_displacement_m: len(sub(current[n - 1].position, r.particles[n - 1].position)),
        })
    }
    Ok(Report{schema_version:1,revision:r.revision,unit:Unit::Meters,root_id:r.particles[0].id.clone(),dt_s:r.dt_s,
        thickness_m:r.thickness_m,floor_y_m:r.floor_y_m,tolerance_m:r.tolerance_m,initial_contact,samples,
        scope:"planar XY, world root samples, distance and optional bend chord, Y floor, linear step contacts only, no twist, friction, mesh or self collision"})
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Strand {
        serde_json::from_str(include_str!("../../../examples/hair/strand.json")).unwrap()
    }
    #[test]
    fn identical_root_and_timestep_bending_control() {
        let mut q = fixture();
        let a = simulate(q.clone()).unwrap();
        q.bend_compliance = None;
        let b = simulate(q.clone()).unwrap();
        assert_eq!(a.initial_contact, ["p5"]);
        for ((x, y), root) in a.samples.iter().zip(&b.samples).zip(q.root_positions_m) {
            assert_eq!(x.particles[0].position, root);
            assert_eq!(x.particles[0].position, y.particles[0].position);
            assert_eq!(x.time_s, y.time_s);
            assert!(
                x.root_drift_m == 0.
                    && x.max_penetration_m <= q.tolerance_m
                    && x.max_stretch_m < 0.02
            )
        }
        assert!(a.samples.iter().any(|s| s.tip_displacement_m > 0.02));
        assert!(a.samples.iter().any(|s| !s.contact_end.is_empty()));
        assert!(a.samples.iter().any(|s| !s.contact_start.is_empty()));
    }
    #[test]
    fn initial_overlap_and_nonplanar_motion_refuse() {
        let mut q = fixture();
        q.particles[5].position[1] = -0.1;
        assert!(simulate(q).is_err());
        let mut q = fixture();
        q.root_positions_m[0][2] = 0.5;
        assert!(simulate(q).is_err());
        let mut q = fixture();
        q.particles[2].inverse_mass = 0.;
        assert!(simulate(q).is_err());
    }
}
