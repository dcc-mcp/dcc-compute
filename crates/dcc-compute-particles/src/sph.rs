//! Host-neutral WCSPH density, pressure, and symplectic Euler integration reference.
//!
//! Built strictly on top of [`crate::NeighborIndex`] (exact radius query, SI meters, `f64`).
//! Neighbor storage is selectable per step between [`NeighborStorageMode::Stream`] (no stored
//! adjacency) and [`NeighborStorageMode::Csr`] (materialized CSR via
//! [`NeighborIndex::materialize_csr`]).
//!
//! This module is a transparent reference baseline: it does **not** tune away or hide the
//! classic free-surface / boundary density deficit at rest. Use
//! [`SphStepReport::boundary_density_rel_error_max`] to inspect the rest-state boundary error
//! directly against an explicit error gate.

use crate::{NeighborIndex, Particle};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Neighbor traversal strategy for a single SPH step.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NeighborStorageMode {
    /// Query [`NeighborIndex::query_row`] into a reused scratch buffer; zero adjacency storage.
    Stream,
    /// Materialize [`crate::NeighborCsr`] for the step within an explicit pair budget.
    Csr,
}

/// Axis-aligned bounding box domain in SI meters.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DomainBounds {
    pub min_m: [f64; 3],
    pub max_m: [f64; 3],
}

impl DomainBounds {
    pub fn validate(&self) -> Result<(), String> {
        for axis in 0..3 {
            let lo = self.min_m[axis];
            let hi = self.max_m[axis];
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err("domain bounds must be finite with min_m < max_m on every axis".into());
            }
        }
        Ok(())
    }
}

/// Physical and numerical parameters for the WCSPH reference solver (SI units, `f64`).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SphParams {
    /// Smoothing length `h` in meters. Kernel compact support radius is `2.0 * h`.
    pub smoothing_length_m: f64,
    /// Reference rest density `rho_0` in `kg/m^3`.
    pub rest_density_kg_m3: f64,
    /// Uniform particle mass in `kg`.
    pub particle_mass_kg: f64,
    /// Tait equation-of-state stiffness `B` in `Pa`.
    pub eos_stiffness_pa: f64,
    /// Tait exponent `gamma` (typically `7.0` for weakly compressible water).
    pub eos_gamma: f64,
    /// Speed of sound `c_s` in `m/s` used for Monaghan artificial viscosity.
    pub speed_of_sound_m_s: f64,
    /// Monaghan artificial viscosity coefficient `alpha` (dimensionless, `>= 0`).
    pub viscosity_alpha: f64,
    /// Constant gravitational acceleration in `m/s^2`.
    pub gravity_m_s2: [f64; 3],
    /// Fixed integration timestep in seconds.
    pub dt_s: f64,
    /// Velocity restitution coefficient on domain walls (`0.0..=1.0`).
    pub wall_restitution: f64,
    /// Hard budget for CSR directed neighbor pairs when using [`NeighborStorageMode::Csr`].
    pub max_directed_pairs: u32,
}

impl SphParams {
    pub fn support_radius_m(&self) -> f64 {
        2.0 * self.smoothing_length_m
    }

    pub fn validate(&self) -> Result<(), String> {
        let h = self.smoothing_length_m;
        if !h.is_finite() || h <= 0.0 || !self.support_radius_m().is_finite() {
            return Err("smoothing_length_m must be positive and finite".into());
        }
        if !self.rest_density_kg_m3.is_finite() || self.rest_density_kg_m3 <= 0.0 {
            return Err("rest_density_kg_m3 must be positive and finite".into());
        }
        if !self.particle_mass_kg.is_finite() || self.particle_mass_kg <= 0.0 {
            return Err("particle_mass_kg must be positive and finite".into());
        }
        if !self.eos_stiffness_pa.is_finite() || self.eos_stiffness_pa < 0.0 {
            return Err("eos_stiffness_pa must be non-negative and finite".into());
        }
        if !self.eos_gamma.is_finite() || self.eos_gamma <= 0.0 {
            return Err("eos_gamma must be positive and finite".into());
        }
        if !self.speed_of_sound_m_s.is_finite() || self.speed_of_sound_m_s < 0.0 {
            return Err("speed_of_sound_m_s must be non-negative and finite".into());
        }
        if !self.viscosity_alpha.is_finite() || self.viscosity_alpha < 0.0 {
            return Err("viscosity_alpha must be non-negative and finite".into());
        }
        if self.gravity_m_s2.iter().any(|g| !g.is_finite()) {
            return Err("gravity_m_s2 must be finite".into());
        }
        if !self.dt_s.is_finite() || self.dt_s <= 0.0 {
            return Err("dt_s must be positive and finite".into());
        }
        if !self.wall_restitution.is_finite() || !(0.0..=1.0).contains(&self.wall_restitution) {
            return Err("wall_restitution must be in 0.0..=1.0".into());
        }
        Ok(())
    }
}

/// 3D Cubic Spline kernel value `W(r, h)` with compact support `r <= 2*h`.
#[inline]
pub fn cubic_spline_w(r: f64, h: f64) -> f64 {
    let q = r / h;
    if q >= 2.0 || q < 0.0 {
        return 0.0;
    }
    let sigma = 1.0 / (PI * h * h * h);
    if q < 1.0 {
        sigma * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
    } else {
        let t = 2.0 - q;
        sigma * 0.25 * t * t * t
    }
}

/// 3D Cubic Spline kernel gradient `grad W(r_ij, h)` where `r_ij = x_i - x_j`.
#[inline]
pub fn cubic_spline_grad_w(r_ij: [f64; 3], h: f64) -> [f64; 3] {
    let r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
    if r2 == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let r = r2.sqrt();
    let q = r / h;
    if q >= 2.0 {
        return [0.0, 0.0, 0.0];
    }
    let sigma = 1.0 / (PI * h * h * h);
    let dw_dq = if q < 1.0 {
        sigma * (-3.0 * q + 2.25 * q * q)
    } else {
        let t = 2.0 - q;
        sigma * (-0.75 * t * t)
    };
    let scale = dw_dq / (h * r);
    [r_ij[0] * scale, r_ij[1] * scale, r_ij[2] * scale]
}

/// Tait equation of state with non-negative free-surface clamping.
#[inline]
pub fn tait_pressure(density: f64, params: &SphParams) -> f64 {
    signed_pressure(density, params).max(0.)
}

fn signed_pressure(density: f64, params: &SphParams) -> f64 {
    let ratio = density / params.rest_density_kg_m3;
    params.eos_stiffness_pa * (ratio.powf(params.eos_gamma) - 1.)
}

/// Density estimation strategy for rest-state boundary handling.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DensityEstimationMode {
    /// Raw SPH summation `rho_i = sum_j m * W(r_ij, h)`. Exposes the classic free-surface and
    /// boundary kernel-truncation deficit at rest (baseline).
    #[default]
    Baseline,
    /// Weakly-compressible SPH continuity equation evolution:
    /// `d(rho_i)/dt = sum_j m * (v_i - v_j) . grad W(r_ij, h)` integrated from `rho_0`.
    /// At rest (`v = 0`) the density remains exactly `rho_0` with zero free-surface truncation
    /// deficit, while converging particles produce genuine compression (`rho > rho_0`, `p > 0`).
    Continuity,
    /// Experimental two-sided Tait response. Negative pressure can cause
    /// tensile pairing. Check neighbor spacing as well as density error.
    ContinuitySignedTait,
}

/// Per-step diagnostic summary including rest-state boundary density error and conservation stats.
///
/// When returned from [`SphState::step`], density and neighbor statistics reflect the
/// start-of-step evaluation while `total_momentum_kg_m_s`, `kinetic_energy_j`, and
/// `max_boundary_penetration_m` are updated after symplectic Euler integration.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SphStepReport {
    pub step_index: u64,
    pub storage_mode: NeighborStorageMode,
    pub density_mode: DensityEstimationMode,
    pub active_particles: usize,
    pub occupied_cells: usize,
    pub directed_neighbors: usize,
    pub index_capacity_bytes: usize,
    pub csr_capacity_bytes: usize,
    pub density_min_kg_m3: f64,
    pub density_max_kg_m3: f64,
    pub density_mean_kg_m3: f64,
    pub density_rel_error_mean: f64,
    pub density_rel_error_max: f64,
    pub boundary_particle_count: usize,
    pub boundary_density_rel_error_max: f64,
    pub total_mass_kg: f64,
    /// Sum of m/rho at density evaluation. This is a volume estimate.
    pub volume_m3: f64,
    /// Signed fraction relative to total mass divided by rest density.
    pub relative_volume_change: f64,
    /// Minimum pair distance within kernel support, absent for isolated particles.
    pub closest_neighbor_m: Option<f64>,
    pub wall_impulse_kg_m_s: [f64; 3],
    pub wall_energy_loss_j: f64,
    /// Final minus initial momentum, gravity impulse and wall impulse.
    pub momentum_residual_kg_m_s: [f64; 3],
    pub total_momentum_kg_m_s: [f64; 3],
    pub kinetic_energy_j: f64,
    pub max_boundary_penetration_m: f64,
    pub all_finite: bool,
}

impl SphStepReport {
    fn validate(&self) -> Result<(), String> {
        let r = self;
        if r.all_finite
            && r.density_min_kg_m3 > 0.
            && r.volume_m3 > 0.
            && [
                r.density_min_kg_m3,
                r.density_max_kg_m3,
                r.density_mean_kg_m3,
                r.density_rel_error_mean,
                r.density_rel_error_max,
                r.boundary_density_rel_error_max,
                r.total_mass_kg,
                r.volume_m3,
                r.relative_volume_change,
                r.wall_energy_loss_j,
                r.kinetic_energy_j,
                r.max_boundary_penetration_m,
            ]
            .into_iter()
            .chain(r.total_momentum_kg_m_s)
            .chain(r.closest_neighbor_m)
            .chain(r.wall_impulse_kg_m_s)
            .chain(r.momentum_residual_kg_m_s)
            .all(f64::is_finite)
        {
            Ok(())
        } else {
            Err("nonfinite or nonpositive SPH state".into())
        }
    }
}

/// Owned host-neutral WCSPH simulation state.
#[derive(Clone, Debug)]
pub struct SphState {
    pub particles: Vec<Particle>,
    pub velocities_m_s: Vec<[f64; 3]>,
    pub densities_kg_m3: Vec<f64>,
    pub pressures_pa: Vec<f64>,
    pub accelerations_m_s2: Vec<[f64; 3]>,
    pub is_boundary_layer: Vec<bool>,
    pub density_mode: DensityEstimationMode,
    pub step_index: u64,
}

impl SphState {
    /// Construct a new state from particles and initial velocities.
    ///
    /// Particles within one kernel support radius (`2*h`) of the initial particle AABB surface
    /// are tagged in `is_boundary_layer` so rest-state boundary density error is reported
    /// explicitly without modifying the physics.
    pub fn new(
        particles: Vec<Particle>,
        velocities_m_s: Vec<[f64; 3]>,
        params: &SphParams,
    ) -> Result<Self, String> {
        params.validate()?;
        if particles.is_empty() {
            return Err("particles must be non-empty".into());
        }
        if particles.len() != velocities_m_s.len() {
            return Err("velocities_m_s length must match particles length".into());
        }
        for (p, v) in particles.iter().zip(velocities_m_s.iter()) {
            if p.position_m.iter().any(|x| !x.is_finite()) || v.iter().any(|x| !x.is_finite()) {
                return Err("particle positions and velocities must be finite".into());
            }
        }
        let n = particles.len();
        let mut lo = particles[0].position_m;
        let mut hi = particles[0].position_m;
        for p in &particles[1..] {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p.position_m[axis]);
                hi[axis] = hi[axis].max(p.position_m[axis]);
            }
        }
        let margin = params.support_radius_m();
        let is_boundary_layer = particles
            .iter()
            .map(|p| {
                (0..3).any(|axis| {
                    (p.position_m[axis] - lo[axis]) < margin
                        || (hi[axis] - p.position_m[axis]) < margin
                })
            })
            .collect();

        Ok(Self {
            particles,
            velocities_m_s,
            densities_kg_m3: vec![params.rest_density_kg_m3; n],
            pressures_pa: vec![0.0; n],
            accelerations_m_s2: vec![[0.0; 3]; n],
            is_boundary_layer,
            density_mode: DensityEstimationMode::Baseline,
            step_index: 0,
        })
    }

    /// Select the density estimation mode (default: [`DensityEstimationMode::Baseline`]).
    pub fn with_density_mode(mut self, mode: DensityEstimationMode) -> Self {
        self.density_mode = mode;
        self
    }

    /// Evaluate density, pressure, and accelerations without advancing positions/velocities.
    /// In [`DensityEstimationMode::Continuity`], this is read-only with respect to particle
    /// densities (it does not integrate `drho/dt * dt`); density evolution occurs atomically
    /// inside [`SphState::step`].
    pub fn evaluate(
        &mut self,
        params: &SphParams,
        bounds: Option<DomainBounds>,
        mode: NeighborStorageMode,
    ) -> Result<SphStepReport, String> {
        let (next, report) = self.evaluate_internal(params, bounds, mode, false)?;
        *self = next;
        Ok(report)
    }

    fn evaluate_internal(
        &self,
        params: &SphParams,
        bounds: Option<DomainBounds>,
        mode: NeighborStorageMode,
        advance_continuity_density: bool,
    ) -> Result<(Self, SphStepReport), String> {
        params.validate()?;
        if let Some(b) = bounds {
            b.validate()?;
        }
        let n = self.particles.len();
        if n == 0
            || [
                self.velocities_m_s.len(),
                self.densities_kg_m3.len(),
                self.pressures_pa.len(),
                self.accelerations_m_s2.len(),
                self.is_boundary_layer.len(),
            ]
            .iter()
            .any(|&length| length != n)
        {
            return Err("inconsistent SPH state array lengths".into());
        }
        let h = params.smoothing_length_m;
        let support = params.support_radius_m();
        let m = params.particle_mass_kg;

        let index = NeighborIndex::new(&self.particles, support)?;
        let csr = match mode {
            NeighborStorageMode::Stream => None,
            NeighborStorageMode::Csr => Some(index.materialize_csr(params.max_directed_pairs)?),
        };

        // Map original particle ID -> row index using a sorted table (no HashMap nondeterminism).
        let mut id_to_row: Vec<(u32, usize)> = self
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();
        id_to_row.sort_unstable_by_key(|&(id, _)| id);

        let resolve_row = |id: u32| -> Result<usize, String> {
            id_to_row
                .binary_search_by_key(&id, |&(pid, _)| pid)
                .map(|k| id_to_row[k].1)
                .map_err(|_| "neighbor id missing from state".into())
        };

        let mut scratch = Vec::new();
        let w_self = cubic_spline_w(0.0, h);
        let mut directed_neighbors = 0usize;
        let dt = params.dt_s;

        // Pass 1: density and pressure into temporary buffers so failures never leave partial state.
        let mut next_densities = Vec::with_capacity(n);
        let mut next_pressures = Vec::with_capacity(n);
        for i in 0..n {
            let p_i = self.particles[i].position_m;
            let v_i = self.velocities_m_s[i];
            let row: &[u32] = match csr {
                Some(ref c) => c.row(i).ok_or("csr row missing")?,
                None => {
                    index.query_row(i, &mut scratch)?;
                    &scratch
                }
            };
            directed_neighbors += row.len();
            let rho = match self.density_mode {
                DensityEstimationMode::Baseline => {
                    let mut rho_sum = m * w_self;
                    for &nid in row {
                        let j = resolve_row(nid)?;
                        let p_j = self.particles[j].position_m;
                        let dx = p_i[0] - p_j[0];
                        let dy = p_i[1] - p_j[1];
                        let dz = p_i[2] - p_j[2];
                        let r = (dx * dx + dy * dy + dz * dz).sqrt();
                        rho_sum += m * cubic_spline_w(r, h);
                    }
                    rho_sum
                }
                DensityEstimationMode::Continuity | DensityEstimationMode::ContinuitySignedTait => {
                    let current_rho = self.densities_kg_m3[i];
                    if !current_rho.is_finite() || current_rho <= 0.0 {
                        return Err("continuity density became non-positive or non-finite".into());
                    }
                    if advance_continuity_density {
                        let mut drho_dt = 0.0;
                        for &nid in row {
                            let j = resolve_row(nid)?;
                            let p_j = self.particles[j].position_m;
                            let v_j = self.velocities_m_s[j];
                            let r_ij = [p_i[0] - p_j[0], p_i[1] - p_j[1], p_i[2] - p_j[2]];
                            let v_ij = [v_i[0] - v_j[0], v_i[1] - v_j[1], v_i[2] - v_j[2]];
                            let grad_w = cubic_spline_grad_w(r_ij, h);
                            drho_dt += m
                                * (v_ij[0] * grad_w[0] + v_ij[1] * grad_w[1] + v_ij[2] * grad_w[2]);
                        }
                        let next_rho = current_rho + drho_dt * dt;
                        if !next_rho.is_finite() || next_rho <= 0.0 {
                            return Err(
                                "continuity density became non-positive or non-finite".into()
                            );
                        }
                        next_rho
                    } else {
                        current_rho
                    }
                }
            };
            let pressure = if self.density_mode == DensityEstimationMode::ContinuitySignedTait {
                signed_pressure(rho, params)
            } else {
                tait_pressure(rho, params)
            };
            if !pressure.is_finite() || !rho.is_finite() || rho <= 0. {
                return Err("invalid SPH density or pressure".into());
            }
            next_densities.push(rho);
            next_pressures.push(pressure);
        }
        let mut acceleration = Vec::with_capacity(n);
        let mut closest_squared = f64::INFINITY;

        // Pass 2: symmetric pressure + Monaghan artificial viscosity + gravity
        let eps_r2 = 0.01 * h * h;
        for i in 0..n {
            let p_i = self.particles[i].position_m;
            let v_i = self.velocities_m_s[i];
            let rho_i = next_densities[i];
            let pr_i = next_pressures[i];
            let p_over_rho2_i = pr_i / (rho_i * rho_i);

            let row: &[u32] = match csr {
                Some(ref c) => c.row(i).ok_or("csr row missing")?,
                None => {
                    index.query_row(i, &mut scratch)?;
                    &scratch
                }
            };

            let mut acc = params.gravity_m_s2;
            for &nid in row {
                let j = resolve_row(nid)?;
                let p_j = self.particles[j].position_m;
                let v_j = self.velocities_m_s[j];
                let rho_j = next_densities[j];
                let pr_j = next_pressures[j];

                let r_ij = [p_i[0] - p_j[0], p_i[1] - p_j[1], p_i[2] - p_j[2]];
                let grad_w = cubic_spline_grad_w(r_ij, h);
                let press_term = p_over_rho2_i + pr_j / (rho_j * rho_j);

                let v_ij = [v_i[0] - v_j[0], v_i[1] - v_j[1], v_i[2] - v_j[2]];
                let vr = v_ij[0] * r_ij[0] + v_ij[1] * r_ij[1] + v_ij[2] * r_ij[2];
                let r2 = r_ij[0] * r_ij[0] + r_ij[1] * r_ij[1] + r_ij[2] * r_ij[2];
                closest_squared = closest_squared.min(r2);
                let visc_term = if vr < 0.0 && params.viscosity_alpha > 0.0 {
                    let mu = h * vr / (r2 + eps_r2);
                    let rho_avg = 0.5 * (rho_i + rho_j);
                    (-params.viscosity_alpha * params.speed_of_sound_m_s * mu) / rho_avg
                } else {
                    0.0
                };

                let factor = -m * (press_term + visc_term);
                acc[0] += factor * grad_w[0];
                acc[1] += factor * grad_w[1];
                acc[2] += factor * grad_w[2];
            }
            acceleration.push(acc);
        }

        let next = Self {
            particles: self.particles.clone(),
            velocities_m_s: self.velocities_m_s.clone(),
            densities_kg_m3: next_densities,
            pressures_pa: next_pressures,
            accelerations_m_s2: acceleration,
            is_boundary_layer: self.is_boundary_layer.clone(),
            density_mode: self.density_mode,
            step_index: self.step_index,
        };
        let mut report = next.build_report(
            params,
            bounds,
            mode,
            index.occupied_cell_count(),
            directed_neighbors,
            index.index_capacity_bytes(),
            csr.as_ref().map_or(0, |c| c.capacity_bytes()),
        );
        report.closest_neighbor_m = (directed_neighbors > 0).then(|| closest_squared.sqrt());
        report.validate()?;
        Ok((next, report))
    }

    /// Advance the simulation by one fixed symplectic Euler timestep.
    pub fn step(
        &mut self,
        params: &SphParams,
        bounds: Option<DomainBounds>,
        mode: NeighborStorageMode,
    ) -> Result<SphStepReport, String> {
        let next_index = self
            .step_index
            .checked_add(1)
            .ok_or("SPH step counter exhausted")?;
        let (mut next, mut report) = self.evaluate_internal(params, bounds, mode, true)?;
        let initial = report.total_momentum_kg_m_s;
        let dt = params.dt_s;
        let mass = params.particle_mass_kg;
        let mut momentum = [0.; 3];
        let mut energy = 0.;
        let mut penetration = 0_f64;
        for ((particle, v), acc) in next
            .particles
            .iter_mut()
            .zip(&mut next.velocities_m_s)
            .zip(&next.accelerations_m_s2)
        {
            for axis in 0..3 {
                v[axis] += acc[axis] * dt;
                let pos = &mut particle.position_m[axis];
                *pos += v[axis] * dt;
                if !pos.is_finite() || !v[axis].is_finite() {
                    return Err("nonfinite integrated SPH state".into());
                }
                if let Some(b) = bounds {
                    let corrected = pos.clamp(b.min_m[axis], b.max_m[axis]);
                    let excess = *pos - corrected;
                    penetration = penetration.max(excess.abs());
                    *pos = corrected;
                    if (excess < 0. && v[axis] < 0.) || (excess > 0. && v[axis] > 0.) {
                        let before = v[axis];
                        v[axis] = -before * params.wall_restitution;
                        report.wall_impulse_kg_m_s[axis] += mass * (v[axis] - before);
                        report.wall_energy_loss_j +=
                            0.5 * mass * (before * before - v[axis] * v[axis]);
                    }
                }
                momentum[axis] += mass * v[axis];
            }
            energy += 0.5 * mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
        next.step_index = next_index;
        report.step_index = next_index;
        report.max_boundary_penetration_m = penetration;
        report.total_momentum_kg_m_s = momentum;
        report.kinetic_energy_j = energy;
        for i in 0..3 {
            let gravity = report.total_mass_kg * params.gravity_m_s2[i] * dt;
            report.momentum_residual_kg_m_s[i] =
                momentum[i] - initial[i] - gravity - report.wall_impulse_kg_m_s[i];
        }
        report.validate()?;
        *self = next;
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_report(
        &self,
        params: &SphParams,
        bounds: Option<DomainBounds>,
        mode: NeighborStorageMode,
        occupied_cells: usize,
        directed_neighbors: usize,
        index_capacity_bytes: usize,
        csr_capacity_bytes: usize,
    ) -> SphStepReport {
        let n = self.particles.len();
        let rho0 = params.rest_density_kg_m3;
        let mut rho_min = f64::INFINITY;
        let mut rho_max = f64::NEG_INFINITY;
        let mut rho_sum = 0.0;
        let mut volume_m3 = 0.;
        let mut rel_err_sum = 0.0;
        let mut rel_err_max = 0.0f64;
        let mut boundary_count = 0usize;
        let mut boundary_err_max = 0.0f64;
        let mut momentum = [0.0f64; 3];
        let mut ke = 0.0f64;
        let mut max_penetration = 0.0f64;
        let mut all_finite = true;

        for i in 0..n {
            let rho = self.densities_kg_m3[i];
            let pr = self.pressures_pa[i];
            let acc = self.accelerations_m_s2[i];
            let p = self.particles[i].position_m;
            let v = self.velocities_m_s[i];
            if !rho.is_finite()
                || !pr.is_finite()
                || acc.iter().any(|x| !x.is_finite())
                || p.iter().any(|x| !x.is_finite())
                || v.iter().any(|x| !x.is_finite())
            {
                all_finite = false;
            }
            rho_min = rho_min.min(rho);
            rho_max = rho_max.max(rho);
            rho_sum += rho;
            volume_m3 += params.particle_mass_kg / rho;
            let rel_err = (rho - rho0).abs() / rho0;
            rel_err_sum += rel_err;
            rel_err_max = rel_err_max.max(rel_err);
            if self.is_boundary_layer[i] {
                boundary_count += 1;
                boundary_err_max = boundary_err_max.max(rel_err);
            }
            let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            ke += 0.5 * params.particle_mass_kg * v2;
            for axis in 0..3 {
                momentum[axis] += params.particle_mass_kg * v[axis];
            }
            if let Some(b) = bounds {
                for (axis, &coord) in p.iter().enumerate() {
                    if coord < b.min_m[axis] {
                        max_penetration = max_penetration.max(b.min_m[axis] - coord);
                    } else if coord > b.max_m[axis] {
                        max_penetration = max_penetration.max(coord - b.max_m[axis]);
                    }
                }
            }
        }

        SphStepReport {
            step_index: self.step_index,
            storage_mode: mode,
            density_mode: self.density_mode,
            active_particles: n,
            occupied_cells,
            directed_neighbors,
            index_capacity_bytes,
            csr_capacity_bytes,
            density_min_kg_m3: rho_min,
            density_max_kg_m3: rho_max,
            density_mean_kg_m3: rho_sum / n as f64,
            density_rel_error_mean: rel_err_sum / n as f64,
            density_rel_error_max: rel_err_max,
            boundary_particle_count: boundary_count,
            boundary_density_rel_error_max: boundary_err_max,
            total_mass_kg: params.particle_mass_kg * n as f64,
            volume_m3,
            relative_volume_change: volume_m3 / (params.particle_mass_kg * n as f64 / rho0) - 1.,
            closest_neighbor_m: None,
            wall_impulse_kg_m_s: [0.; 3],
            wall_energy_loss_j: 0.,
            momentum_residual_kg_m_s: [0.; 3],
            total_momentum_kg_m_s: momentum,
            kinetic_energy_j: ke,
            max_boundary_penetration_m: max_penetration,
            all_finite,
        }
    }
}
