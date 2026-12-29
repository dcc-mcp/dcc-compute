//! Input snapshots for inspecting, advancing and resuming the WCSPH reference.
use crate::{
    checkpoint::{SphCheckpoint, CHECKPOINT_UNITS_SI},
    sph::{
        DensityEstimationMode, DomainBounds, NeighborStorageMode, SphParams, SphState,
        SphStepReport,
    },
    Particle,
};
use serde::{Deserialize, Serialize};

const MAX_COUNT: usize = 4096;
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub source: Source,
    pub storage: NeighborStorageMode,
    pub steps: u32,
    pub boundary_error_gate: f64,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    Initial {
        params: SphParams,
        bounds: DomainBounds,
        density_mode: DensityEstimationMode,
        time_s: f64,
        particles: Vec<Particle>,
        velocities_m_s: Vec<[f64; 3]>,
    },
    Resume {
        revision: String,
        checkpoint: String,
    },
}
#[derive(Debug, Serialize)]
pub struct Receipt {
    pub schema_version: u32,
    pub revision: String,
    pub units: &'static str,
    pub start_s: f64,
    pub end_s: f64,
    pub steps: u32,
    pub samples: Vec<SphStepReport>,
    pub boundary_error_gate: f64,
    pub gate_passed: bool,
    pub particles: Vec<Particle>,
    pub velocities_m_s: Vec<[f64; 3]>,
    pub densities_kg_m3: Vec<f64>,
    pub pressures_pa: Vec<f64>,
    pub checkpoint: String,
}
fn finite(r: &SphStepReport) -> bool {
    r.all_finite
        && [
            r.density_min_kg_m3,
            r.density_max_kg_m3,
            r.density_mean_kg_m3,
            r.density_rel_error_mean,
            r.density_rel_error_max,
            r.boundary_density_rel_error_max,
            r.total_mass_kg,
            r.kinetic_energy_j,
            r.max_boundary_penetration_m,
        ]
        .into_iter()
        .chain(r.total_momentum_kg_m_s)
        .all(f64::is_finite)
}
pub fn dynamics(r: Request) -> Result<Receipt, String> {
    if r.schema_version != 1
        || r.revision.trim().is_empty()
        || r.revision.len() > 256
        || r.steps > 128
        || !r.boundary_error_gate.is_finite()
        || r.boundary_error_gate < 0.
    {
        return Err("invalid SPH revision, step count or boundary gate".into());
    }
    let mut cp = match r.source {
        Source::Initial {
            params,
            bounds,
            density_mode,
            time_s,
            particles,
            velocities_m_s,
        } => {
            if particles.len() > MAX_COUNT {
                return Err("particle budget exceeded".into());
            }
            let state =
                SphState::new(particles, velocities_m_s, &params)?.with_density_mode(density_mode);
            SphCheckpoint::new(time_s, params, bounds, state)?
        }
        Source::Resume {
            revision,
            checkpoint,
        } => {
            if revision != r.revision || checkpoint.len() > 2 * 1024 * 1024 {
                return Err("checkpoint revision mismatch or size limit".into());
            }
            SphCheckpoint::from_text_bounded(&checkpoint, MAX_COUNT)?
        }
    };
    let n = cp.state.particles.len();
    if n * n * (r.steps.max(1) as usize) > 32_000_000
        || cp.step_index.checked_add(r.steps.into()).is_none()
    {
        return Err("step work or counter budget exceeded".into());
    }
    let start_s = cp.time_s;
    let mut samples = Vec::with_capacity(r.steps.max(1) as usize);
    for _ in 0..r.steps.max(1) {
        let report = if r.steps == 0 {
            cp.state.evaluate(&cp.params, Some(cp.bounds), r.storage)?
        } else {
            let next = cp.time_s + cp.params.dt_s;
            if !next.is_finite() || next <= cp.time_s {
                return Err("time not representable".into());
            }
            cp.time_s = next;
            cp.state.step(&cp.params, Some(cp.bounds), r.storage)?
        };
        if !finite(&report) {
            return Err("nonfinite dynamics result".into());
        }
        samples.push(report);
    }
    cp.step_index = cp.state.step_index;
    let checkpoint = cp.to_text()?;
    let passed = samples.iter().all(|s| {
        s.boundary_particle_count > 0 && s.boundary_density_rel_error_max <= r.boundary_error_gate
    });
    Ok(Receipt {
        schema_version: 1,
        revision: r.revision,
        units: CHECKPOINT_UNITS_SI,
        start_s,
        end_s: cp.time_s,
        steps: r.steps,
        samples,
        boundary_error_gate: r.boundary_error_gate,
        gate_passed: passed,
        particles: cp.state.particles,
        velocities_m_s: cp.state.velocities_m_s,
        densities_kg_m3: cp.state.densities_kg_m3,
        pressures_pa: cp.state.pressures_pa,
        checkpoint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        serde_json::from_str(include_str!("../../../examples/particles/dynamics.json")).unwrap()
    }
    #[test]
    fn rejected_rest_density_is_visible_and_inspection_does_not_advance() {
        let mut r = fixture();
        r.steps = 0;
        if let Source::Initial { density_mode, .. } = &mut r.source {
            *density_mode = DensityEstimationMode::Baseline
        }
        let a = dynamics(r).unwrap();
        assert_eq!(a.start_s, a.end_s);
        assert_eq!(a.samples[0].step_index, 0);
        assert!(!a.gate_passed);
        assert!(a.samples[0].boundary_density_rel_error_max > 0.2);
    }
    #[test]
    fn stored_state_restores_continuity_and_ids_across_storage_modes() {
        let mut r = fixture();
        let initial = dynamics(r.clone()).unwrap();
        assert!(initial.gate_passed);
        let mut full = r.clone();
        full.steps *= 2;
        let expected = dynamics(full).unwrap();
        r.storage = NeighborStorageMode::Csr;
        r.source = Source::Resume {
            revision: r.revision.clone(),
            checkpoint: initial.checkpoint,
        };
        let result = dynamics(r.clone()).unwrap();
        assert_eq!(result.particles, expected.particles);
        assert_eq!(result.checkpoint, expected.checkpoint);
        assert_eq!(result.particles[0].id, 700);
        assert!(result.end_s > result.start_s && result.particles[0].position_m[1] < 0.2);
        r.revision = "stale".into();
        assert!(dynamics(r).is_err());
    }
    #[test]
    fn dense_work_limits_precede_integration() {
        let mut r = fixture();
        r.steps = 129;
        assert!(dynamics(r.clone()).is_err());
        r.steps = 2;
        r.storage = NeighborStorageMode::Csr;
        if let Source::Initial { params, .. } = &mut r.source {
            params.max_directed_pairs = 1
        }
        assert!(dynamics(r).is_err())
    }
}
