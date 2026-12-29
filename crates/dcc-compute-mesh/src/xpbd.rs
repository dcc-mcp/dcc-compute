//! Bounded, deterministic XPBD constraint step primitives.
//!
//! Operates on explicit world-space particles with stable string IDs, explicit units and
//! timestep `dt_s`, and hard budgets on substeps, iterations, constraint evaluations,
//! penetration depth, and kinetic energy. Unsupported, degenerate, non-finite, or
//! budget-exceeding configurations return explicit errors rather than partial state.

pub(crate) mod twist;
use crate::{add, dot, finite, len, mul, sub, Unit, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use twist::Twist;

/// Explicit configuration and safety bounds for a deterministic XPBD step.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XpbdConfig {
    /// Coordinate unit of particle positions, velocities, and geometric lengths.
    pub unit: Unit,
    /// Total step duration in seconds (must be finite and positive).
    pub dt_s: f64,
    /// Number of substeps per call (must be `>= 1`).
    pub max_substeps: usize,
    /// Number of Gauss-Seidel constraint iterations per substep (must be `>= 1`).
    pub max_iterations: usize,
    /// Hard cap on total constraint evaluations across all substeps and iterations.
    pub max_constraint_evals: usize,
    /// Maximum allowed residual penetration depth in meters after solving.
    pub max_penetration_m: f64,
    /// Maximum allowed total kinetic energy in joules after solving (in unit-scaled meters).
    pub max_kinetic_energy_j: f64,
}

impl XpbdConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_iterations > 4096
            || self.max_substeps > 1024
            || self.max_constraint_evals > 8_000_000
        {
            return Err("XPBD work limit exceeded".into());
        }
        if !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err("dt_s must be finite and positive".into());
        }
        if self.max_substeps == 0 {
            return Err("max_substeps must be > 0".into());
        }
        if self.max_iterations == 0 {
            return Err("max_iterations must be > 0".into());
        }
        if self.max_constraint_evals == 0 {
            return Err("max_constraint_evals must be > 0".into());
        }
        if !self.max_penetration_m.is_finite() || self.max_penetration_m < 0.0 {
            return Err("max_penetration_m must be finite and non-negative".into());
        }
        if !self.max_kinetic_energy_j.is_finite() || self.max_kinetic_energy_j < 0.0 {
            return Err("max_kinetic_energy_j must be finite and non-negative".into());
        }
        Ok(())
    }
}

/// Particle / vertex state with a stable string identifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XpbdParticle {
    pub id: String,
    pub position: V,
    pub velocity: V,
    /// Inverse mass (`0.0` denotes a fixed / pinned particle).
    pub inverse_mass: f64,
}

/// Explicit XPBD constraint primitive evaluated in deterministic slice order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum XpbdConstraint {
    /// Bilateral distance constraint between two distinct particles.
    Distance {
        a: String,
        b: String,
        rest_length_m: f64,
        compliance: f64,
    },
    /// Unilateral half-space non-penetration constraint: `dot(p - plane_point, n) >= margin_m`.
    PlaneNonPenetration {
        particle: String,
        plane_point: V,
        plane_normal: V,
        margin_m: f64,
        compliance: f64,
    },
}

/// Read-only report returned by `step_xpbd` containing updated particle states and bounds metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XpbdStepReport {
    pub unit: Unit,
    pub dt_s: f64,
    pub substeps: usize,
    pub iterations_per_substep: usize,
    pub constraint_evals: usize,
    pub max_distance_error_m: f64,
    pub max_penetration_m: f64,
    pub kinetic_energy_j: f64,
    pub converged: bool,
    pub particles: Vec<XpbdParticle>,
}

fn validate_particles(particles: &[XpbdParticle]) -> Result<BTreeMap<&str, usize>, String> {
    let mut index_by_id = BTreeMap::new();
    for (idx, p) in particles.iter().enumerate() {
        if p.id.trim().is_empty() {
            return Err("particle id must be non-empty".into());
        }
        if index_by_id.insert(p.id.as_str(), idx).is_some() {
            return Err(format!("duplicate particle id: {}", p.id));
        }
        if !finite(p.position) {
            return Err(format!("non-finite position for particle {}", p.id));
        }
        if !finite(p.velocity) {
            return Err(format!("non-finite velocity for particle {}", p.id));
        }
        if !p.inverse_mass.is_finite() || p.inverse_mass < 0.0 {
            return Err(format!(
                "inverse_mass must be finite and non-negative for particle {}",
                p.id
            ));
        }
    }
    Ok(index_by_id)
}

enum ResolvedConstraint {
    Twist(Twist),
    Distance {
        a: usize,
        b: usize,
        rest_length_m: f64,
        compliance: f64,
    },
    PlaneNonPenetration {
        particle: usize,
        plane_point_m: V,
        unit_normal: V,
        margin_m: f64,
        compliance: f64,
    },
}

fn resolve_constraints(
    constraints: &[XpbdConstraint],
    index_by_id: &BTreeMap<&str, usize>,
    scale: f64,
) -> Result<Vec<ResolvedConstraint>, String> {
    let mut resolved = Vec::with_capacity(constraints.len());
    for c in constraints {
        match c {
            XpbdConstraint::Distance {
                a,
                b,
                rest_length_m,
                compliance,
            } => {
                if a == b {
                    return Err(format!("distance constraint references same particle {a}"));
                }
                let ia = *index_by_id
                    .get(a.as_str())
                    .ok_or_else(|| format!("unknown particle id: {a}"))?;
                let ib = *index_by_id
                    .get(b.as_str())
                    .ok_or_else(|| format!("unknown particle id: {b}"))?;
                if !rest_length_m.is_finite() || *rest_length_m < 0.0 {
                    return Err("rest_length_m must be finite and non-negative".into());
                }
                if !compliance.is_finite() || *compliance < 0.0 {
                    return Err("compliance must be finite and non-negative".into());
                }
                resolved.push(ResolvedConstraint::Distance {
                    a: ia,
                    b: ib,
                    rest_length_m: *rest_length_m,
                    compliance: *compliance,
                });
            }
            XpbdConstraint::PlaneNonPenetration {
                particle,
                plane_point,
                plane_normal,
                margin_m,
                compliance,
            } => {
                let ip = *index_by_id
                    .get(particle.as_str())
                    .ok_or_else(|| format!("unknown particle id: {particle}"))?;
                if !finite(*plane_point) || !finite(*plane_normal) {
                    return Err("plane_point and plane_normal must be finite".into());
                }
                let n_len = len(*plane_normal);
                if !n_len.is_finite() || n_len <= 1e-12 {
                    return Err("degenerate zero-length plane_normal is unsupported".into());
                }
                if !margin_m.is_finite() || *margin_m < 0.0 {
                    return Err("margin_m must be finite and non-negative".into());
                }
                if !compliance.is_finite() || *compliance < 0.0 {
                    return Err("compliance must be finite and non-negative".into());
                }
                resolved.push(ResolvedConstraint::PlaneNonPenetration {
                    particle: ip,
                    plane_point_m: mul(*plane_point, scale),
                    unit_normal: mul(*plane_normal, 1.0 / n_len),
                    margin_m: *margin_m,
                    compliance: *compliance,
                });
            }
        }
    }
    Ok(resolved)
}

/// Run a bounded, deterministic XPBD constraint step without mutating caller inputs.
pub fn step_xpbd(
    particles: &[XpbdParticle],
    constraints: &[XpbdConstraint],
    config: &XpbdConfig,
    gravity_m_s2: V,
) -> Result<XpbdStepReport, String> {
    step_with_twist(particles, constraints, config, gravity_m_s2, &[], 0.)
}

/// Internal specialization. Resolve angular constraints before the plane
/// projection, then limit tangential velocity by the solved normal impulse.
pub(crate) fn step_with_twist(
    particles: &[XpbdParticle],
    constraints: &[XpbdConstraint],
    config: &XpbdConfig,
    gravity_m_s2: V,
    twists: &[Twist],
    friction: f64,
) -> Result<XpbdStepReport, String> {
    config.validate()?;
    if !friction.is_finite()
        || friction < 0.
        || twists.iter().any(|t| {
            t.indices.iter().any(|&i| i >= particles.len())
                || !t.rest_rad.is_finite()
                || !t.compliance.is_finite()
                || t.compliance < 0.
        })
    {
        return Err("invalid twist or friction input".into());
    }
    if !finite(gravity_m_s2) {
        return Err("gravity_m_s2 must be finite".into());
    }
    let index_by_id = validate_particles(particles)?;
    let scale = config.unit.scale();
    let mut resolved = resolve_constraints(constraints, &index_by_id, scale)?;
    if !twists.is_empty() {
        let insertion = resolved
            .iter()
            .position(|c| matches!(c, ResolvedConstraint::PlaneNonPenetration { .. }))
            .unwrap_or(resolved.len());
        resolved.splice(
            insertion..insertion,
            twists.iter().copied().map(ResolvedConstraint::Twist),
        );
    }

    let required_evals = resolved
        .len()
        .checked_mul(config.max_substeps)
        .and_then(|v| v.checked_mul(config.max_iterations))
        .ok_or_else(|| "constraint evaluation budget overflow".to_string())?;
    if required_evals > config.max_constraint_evals {
        return Err(format!(
            "constraint evaluation budget exceeded: required {required_evals}, max {}",
            config.max_constraint_evals
        ));
    }

    let n = particles.len();
    let mut pos_m: Vec<V> = particles.iter().map(|p| mul(p.position, scale)).collect();
    let mut vel_m: Vec<V> = particles.iter().map(|p| mul(p.velocity, scale)).collect();
    let inv_m: Vec<f64> = particles.iter().map(|p| p.inverse_mass).collect();

    let h = config.dt_s / config.max_substeps as f64;
    let h2 = h * h;
    if !h2.is_normal() || particles.len().saturating_mul(config.max_substeps) > 8_000_000 {
        return Err("unrepresentable squared substep or particle update budget".into());
    }
    let mut evals = 0usize;

    for _sub in 0..config.max_substeps {
        let prev_pos = pos_m.clone();
        for i in 0..n {
            if inv_m[i] > 0.0 {
                vel_m[i] = add(vel_m[i], mul(gravity_m_s2, h));
                pos_m[i] = add(pos_m[i], mul(vel_m[i], h));
            }
        }

        let mut lambda = vec![0.0_f64; resolved.len()];
        for _iter in 0..config.max_iterations {
            for (ci, c) in resolved.iter().enumerate() {
                evals += 1;
                match c {
                    ResolvedConstraint::Twist(twist) => {
                        twist.project(&mut pos_m, &inv_m, h2, &mut lambda[ci])?
                    }
                    ResolvedConstraint::Distance {
                        a,
                        b,
                        rest_length_m,
                        compliance,
                    } => {
                        let wa = inv_m[*a];
                        let wb = inv_m[*b];
                        let w_sum = wa + wb;
                        if w_sum == 0.0 {
                            continue;
                        }
                        let delta = sub(pos_m[*a], pos_m[*b]);
                        let d = len(delta);
                        // A zero-length stitch already at coincidence has no
                        // usable direction and needs no further correction.
                        if d <= 1e-12 && *rest_length_m == 0.0 {
                            continue;
                        }
                        if d <= 1e-12 {
                            return Err(
                                "degenerate coincident particles in distance constraint".into()
                            );
                        }
                        let c_val = d - *rest_length_m;
                        let alpha = *compliance / h2;
                        let d_lambda = (-c_val - alpha * lambda[ci]) / (w_sum + alpha);
                        lambda[ci] += d_lambda;
                        let grad = mul(delta, 1.0 / d);
                        if wa > 0.0 {
                            pos_m[*a] = add(pos_m[*a], mul(grad, wa * d_lambda));
                        }
                        if wb > 0.0 {
                            pos_m[*b] = sub(pos_m[*b], mul(grad, wb * d_lambda));
                        }
                    }
                    ResolvedConstraint::PlaneNonPenetration {
                        particle,
                        plane_point_m,
                        unit_normal,
                        margin_m,
                        compliance,
                    } => {
                        let w = inv_m[*particle];
                        if w == 0.0 {
                            continue;
                        }
                        let signed_d = dot(sub(pos_m[*particle], *plane_point_m), *unit_normal);
                        let c_val = signed_d - *margin_m;
                        if c_val >= 0.0 && lambda[ci] == 0.0 {
                            continue;
                        }
                        let alpha = *compliance / h2;
                        let d_lambda = (-c_val - alpha * lambda[ci]) / (w + alpha);
                        let next_lambda = (lambda[ci] + d_lambda).max(0.0);
                        let applied = next_lambda - lambda[ci];
                        lambda[ci] = next_lambda;
                        pos_m[*particle] = add(pos_m[*particle], mul(*unit_normal, w * applied));
                    }
                }
            }
        }

        for i in 0..n {
            if inv_m[i] > 0.0 {
                vel_m[i] = mul(sub(pos_m[i], prev_pos[i]), 1.0 / h);
            }
        }
        if friction > 0. {
            for (constraint, impulse) in resolved.iter().zip(lambda) {
                let ResolvedConstraint::PlaneNonPenetration {
                    particle: i,
                    unit_normal: n,
                    ..
                } = constraint
                else {
                    continue;
                };
                let v = vel_m[*i];
                let tangent = sub(v, mul(*n, dot(v, *n)));
                let speed = len(tangent);
                if speed > 0. && impulse > 0. {
                    let drop = (friction * impulse * inv_m[*i] / h).min(speed);
                    vel_m[*i] = sub(v, mul(tangent, drop / speed));
                }
            }
        }
    }

    let mut max_twist_error_rad = 0.0_f64;
    let mut max_distance_error_m = 0.0_f64;
    let mut max_penetration_m = 0.0_f64;
    for c in &resolved {
        match c {
            ResolvedConstraint::Twist(t) => {
                let angle = twist::angle_gradient(t.indices.map(|i| pos_m[i]))?.0;
                max_twist_error_rad =
                    max_twist_error_rad.max(twist::residual(angle, t.rest_rad)?.abs());
            }
            ResolvedConstraint::Distance {
                a,
                b,
                rest_length_m,
                ..
            } => {
                let err = (len(sub(pos_m[*a], pos_m[*b])) - *rest_length_m).abs();
                if err > max_distance_error_m {
                    max_distance_error_m = err;
                }
            }
            ResolvedConstraint::PlaneNonPenetration {
                particle,
                plane_point_m,
                unit_normal,
                margin_m,
                ..
            } => {
                let signed_d = dot(sub(pos_m[*particle], *plane_point_m), *unit_normal);
                let pen = (*margin_m - signed_d).max(0.0);
                if pen > max_penetration_m {
                    max_penetration_m = pen;
                }
            }
        }
    }

    let mut kinetic_energy_j = 0.0_f64;
    for i in 0..n {
        if !finite(pos_m[i]) || !finite(vel_m[i]) {
            return Err("non-finite state produced during XPBD step".into());
        }
        if inv_m[i] > 0.0 {
            let mass = 1.0 / inv_m[i];
            kinetic_energy_j += 0.5 * mass * dot(vel_m[i], vel_m[i]);
        }
    }
    if !kinetic_energy_j.is_finite() {
        return Err("non-finite kinetic energy produced during XPBD step".into());
    }
    if max_penetration_m > config.max_penetration_m {
        return Err(format!(
            "penetration bound exceeded: {max_penetration_m} > {}",
            config.max_penetration_m
        ));
    }
    if kinetic_energy_j > config.max_kinetic_energy_j {
        return Err(format!(
            "kinetic energy bound exceeded: {kinetic_energy_j} > {}",
            config.max_kinetic_energy_j
        ));
    }

    let inv_scale = 1.0 / scale;
    let out_particles: Vec<_> = particles
        .iter()
        .enumerate()
        .map(|(i, p)| XpbdParticle {
            id: p.id.clone(),
            position: mul(pos_m[i], inv_scale),
            velocity: mul(vel_m[i], inv_scale),
            inverse_mass: p.inverse_mass,
        })
        .collect();

    if !max_distance_error_m.is_finite()
        || out_particles
            .iter()
            .any(|p| !finite(p.position) || !finite(p.velocity))
    {
        return Err("non-finite XPBD output in source units".into());
    }
    Ok(XpbdStepReport {
        unit: config.unit,
        dt_s: config.dt_s,
        substeps: config.max_substeps,
        iterations_per_substep: config.max_iterations,
        constraint_evals: evals,
        max_distance_error_m,
        max_penetration_m,
        kinetic_energy_j,
        converged: max_twist_error_rad <= 1e-4
            && max_distance_error_m <= 1e-4
            && max_penetration_m <= config.max_penetration_m,
        particles: out_particles,
    })
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StepRequest {
    pub schema_version: u32,
    pub revision: String,
    pub start_s: f64,
    pub config: XpbdConfig,
    pub particles: Vec<XpbdParticle>,
    pub constraints: Vec<XpbdConstraint>,
    pub gravity_m_s2: V,
}

#[derive(Debug, Serialize)]
pub struct StepReceipt {
    pub schema_version: u32,
    pub revision: String,
    pub start_s: f64,
    pub end_s: f64,
    pub state: XpbdStepReport,
}

pub fn evaluate_step(r: StepRequest) -> Result<StepReceipt, String> {
    let end_s = r.start_s + r.config.dt_s;
    if r.schema_version != 1
        || r.revision.trim().is_empty()
        || r.revision.len() > 256
        || !r.start_s.is_finite()
        || !end_s.is_finite()
        || end_s <= r.start_s
        || r.particles.is_empty()
        || r.particles.len() > 65536
        || r.constraints.len() > 65536
        || r.particles.iter().any(|p| p.id.len() > 256)
    {
        return Err("invalid XPBD schema, revision, time or state budget".into());
    }
    let state = step_xpbd(&r.particles, &r.constraints, &r.config, r.gravity_m_s2)?;
    Ok(StepReceipt {
        schema_version: 1,
        revision: r.revision,
        start_s: r.start_s,
        end_s,
        state,
    })
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    fn fixture() -> StepRequest {
        serde_json::from_str(include_str!("../../../examples/mesh/xpbd-step.json")).unwrap()
    }
    #[test]
    fn pendulum_keeps_pin_moves_tip_and_stays_bounded_at_two_rates() {
        for hz in [60, 120] {
            let mut r = fixture();
            r.config.dt_s = 1. / hz as f64;
            let pin = r.particles[0].clone();
            let mut lowest = 1_f64;
            for _ in 0..hz {
                let next = evaluate_step(r.clone()).unwrap();
                let s = next.state;
                assert_eq!(s.particles[0], pin);
                assert!(s.max_distance_error_m < 1e-6 && s.max_penetration_m < 1e-8);
                assert!(s.kinetic_energy_j < 4.1);
                lowest = lowest.min(s.particles[1].position[1]);
                r.particles = s.particles;
                r.start_s = next.end_s;
            }
            assert!(lowest.abs() < 1e-3 && r.particles[1].position[0] < -0.5);
        }
    }
    #[test]
    fn refusals_even_without_constraints() {
        let mut r = fixture();
        r.constraints.clear();
        r.config.max_iterations = usize::MAX;
        assert!(evaluate_step(r.clone()).is_err());
        r.config.max_iterations = 1;
        r.config.dt_s = 1e-250;
        assert!(evaluate_step(r.clone()).is_err());
        r.start_s = 1e20;
        r.config.dt_s = 0.001;
        assert!(evaluate_step(r).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config() -> XpbdConfig {
        XpbdConfig {
            unit: Unit::Meters,
            dt_s: 1.0 / 60.0,
            max_substeps: 4,
            max_iterations: 8,
            max_constraint_evals: 256,
            max_penetration_m: 1e-4,
            max_kinetic_energy_j: 1000.0,
        }
    }

    #[test]
    fn distance_constraint_converges_and_respects_fixed_particle() {
        let particles = vec![
            XpbdParticle {
                id: "anchor".into(),
                position: [0.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                inverse_mass: 0.0,
            },
            XpbdParticle {
                id: "bob".into(),
                position: [1.05, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                inverse_mass: 1.0,
            },
        ];
        let constraints = vec![XpbdConstraint::Distance {
            a: "anchor".into(),
            b: "bob".into(),
            rest_length_m: 1.0,
            compliance: 0.0,
        }];
        let report = step_xpbd(&particles, &constraints, &base_config(), [0.0, 0.0, 0.0]).unwrap();
        assert!(report.converged);
        assert_eq!(report.particles[0].position, [0.0, 0.0, 0.0]);
        assert!((report.particles[1].position[0] - 1.0).abs() < 1e-9);
        assert!(report.max_distance_error_m < 1e-9);
    }

    #[test]
    fn plane_non_penetration_converges_under_gravity() {
        let particles = vec![XpbdParticle {
            id: "drop".into(),
            position: [0.0, 0.045, 0.0],
            velocity: [0.0, 0.0, 0.0],
            inverse_mass: 1.0,
        }];
        let constraints = vec![XpbdConstraint::PlaneNonPenetration {
            particle: "drop".into(),
            plane_point: [0.0, 0.0, 0.0],
            plane_normal: [0.0, 1.0, 0.0],
            margin_m: 0.05,
            compliance: 0.0,
        }];
        let report =
            step_xpbd(&particles, &constraints, &base_config(), [0.0, -9.81, 0.0]).unwrap();
        assert!(report.converged);
        assert!(report.particles[0].position[1] >= 0.05 - 1e-9);
        assert!(report.max_penetration_m <= 1e-9);
    }

    #[test]
    fn deterministic_repeatability_is_bit_exact() {
        let particles = vec![
            XpbdParticle {
                id: "p0".into(),
                position: [0.0, 1.0, 0.0],
                velocity: [0.1, 0.0, 0.0],
                inverse_mass: 1.0,
            },
            XpbdParticle {
                id: "p1".into(),
                position: [1.4, 1.0, 0.0],
                velocity: [-0.1, 0.0, 0.0],
                inverse_mass: 0.5,
            },
        ];
        let constraints = vec![XpbdConstraint::Distance {
            a: "p0".into(),
            b: "p1".into(),
            rest_length_m: 1.0,
            compliance: 1e-4,
        }];
        let r1 = step_xpbd(&particles, &constraints, &base_config(), [0.0, -9.81, 0.0]).unwrap();
        let r2 = step_xpbd(&particles, &constraints, &base_config(), [0.0, -9.81, 0.0]).unwrap();
        assert_eq!(r1.particles, r2.particles);
        assert_eq!(
            r1.max_distance_error_m.to_bits(),
            r2.max_distance_error_m.to_bits()
        );
        assert_eq!(
            r1.max_penetration_m.to_bits(),
            r2.max_penetration_m.to_bits()
        );
        assert_eq!(r1.kinetic_energy_j.to_bits(), r2.kinetic_energy_j.to_bits());
        assert_eq!(r1.constraint_evals, r2.constraint_evals);
    }

    #[test]
    fn rejects_budget_exceeded_degenerate_and_invalid_inputs() {
        let particles = vec![
            XpbdParticle {
                id: "a".into(),
                position: [0.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                inverse_mass: 1.0,
            },
            XpbdParticle {
                id: "b".into(),
                position: [0.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                inverse_mass: 1.0,
            },
        ];
        let dist = vec![XpbdConstraint::Distance {
            a: "a".into(),
            b: "b".into(),
            rest_length_m: 1.0,
            compliance: 0.0,
        }];
        // Degenerate coincident pair
        assert!(
            step_xpbd(&particles, &dist, &base_config(), [0.0, 0.0, 0.0])
                .unwrap_err()
                .contains("degenerate")
        );

        // Budget exceeded
        let mut tight = base_config();
        tight.max_constraint_evals = 2;
        assert!(step_xpbd(&particles, &dist, &tight, [0.0, 0.0, 0.0])
            .unwrap_err()
            .contains("budget exceeded"));

        // Invalid energy bound
        let mut low_e = base_config();
        low_e.max_kinetic_energy_j = 0.0;
        let moving = vec![XpbdParticle {
            id: "m".into(),
            position: [0.0, 1.0, 0.0],
            velocity: [1.0, 0.0, 0.0],
            inverse_mass: 1.0,
        }];
        assert!(step_xpbd(&moving, &[], &low_e, [0.0, 0.0, 0.0])
            .unwrap_err()
            .contains("kinetic energy bound exceeded"));
    }
}
