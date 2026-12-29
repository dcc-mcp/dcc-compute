//! Typed IEEE-754 bit-exact checkpoint serialization, validation, and hydrostatic diagnostics
//! for [`SphState`].

use crate::sph::{DensityEstimationMode, DomainBounds, SphParams, SphState};
use crate::Particle;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;

/// Required unit system tag for persisted SPH checkpoints.
pub const CHECKPOINT_UNITS_SI: &str = "SI_m_kg_s";

/// Hard upper bound on particle rows accepted by [`SphCheckpoint::from_text`] to prevent
/// unbounded allocation on malformed inputs.
pub const MAX_CHECKPOINT_PARTICLES: usize = 10_000_000;

/// Deterministic checkpoint schema carried across process boundaries.
///
/// Floating-point values are encoded as 16-hex-digit IEEE-754 bit patterns (`f64::to_bits()`)
/// so round-tripping is bit-exact without additional dependencies.
#[derive(Clone, Debug)]
pub struct SphCheckpoint {
    pub units: String,
    pub time_s: f64,
    pub step_index: u64,
    pub density_mode: DensityEstimationMode,
    pub params: SphParams,
    pub bounds: DomainBounds,
    pub state: SphState,
}

impl SphCheckpoint {
    /// Construct and validate a new SI checkpoint from an existing [`SphState`].
    pub fn new(
        time_s: f64,
        params: SphParams,
        bounds: DomainBounds,
        state: SphState,
    ) -> Result<Self, String> {
        let cp = Self {
            units: CHECKPOINT_UNITS_SI.to_string(),
            time_s,
            step_index: state.step_index,
            density_mode: state.density_mode,
            params,
            bounds,
            state,
        };
        cp.validate()?;
        Ok(cp)
    }

    /// Validate units, metadata consistency, bounds, parameters, lengths, IDs, and finiteness.
    pub fn validate(&self) -> Result<(), String> {
        if self.units != CHECKPOINT_UNITS_SI {
            return Err(format!(
                "invalid checkpoint units: expected {CHECKPOINT_UNITS_SI}, got {}",
                self.units
            ));
        }
        if !self.time_s.is_finite() || self.time_s < 0.0 {
            return Err("checkpoint time_s must be finite and non-negative".into());
        }
        if self.step_index != self.state.step_index {
            return Err(format!(
                "checkpoint step_index ({}) does not match state.step_index ({})",
                self.step_index, self.state.step_index
            ));
        }
        if self.density_mode != self.state.density_mode {
            return Err(format!(
                "checkpoint density_mode ({:?}) does not match state.density_mode ({:?})",
                self.density_mode, self.state.density_mode
            ));
        }
        self.params.validate()?;
        self.bounds.validate()?;

        let n = self.state.particles.len();
        if n == 0 {
            return Err("checkpoint state must contain at least one particle".into());
        }
        if self.state.velocities_m_s.len() != n
            || self.state.densities_kg_m3.len() != n
            || self.state.pressures_pa.len() != n
            || self.state.accelerations_m_s2.len() != n
            || self.state.is_boundary_layer.len() != n
        {
            return Err("checkpoint state array lengths must all match particle count".into());
        }

        let mut seen_ids = HashSet::with_capacity(n);
        for i in 0..n {
            let p = self.state.particles[i];
            if !seen_ids.insert(p.id) {
                return Err(format!("duplicate particle id in checkpoint: {}", p.id));
            }
            if p.position_m.iter().any(|x| !x.is_finite()) {
                return Err(format!("non-finite position at particle row {i}"));
            }
            if self.state.velocities_m_s[i].iter().any(|x| !x.is_finite()) {
                return Err(format!("non-finite velocity at particle row {i}"));
            }
            if !self.state.densities_kg_m3[i].is_finite() || self.state.densities_kg_m3[i] <= 0.0 {
                return Err(format!(
                    "density must be finite and positive at particle row {i}"
                ));
            }
            if !self.state.pressures_pa[i].is_finite() {
                return Err(format!("non-finite pressure at particle row {i}"));
            }
            if self.state.accelerations_m_s2[i]
                .iter()
                .any(|x| !x.is_finite())
            {
                return Err(format!("non-finite acceleration at particle row {i}"));
            }
        }
        Ok(())
    }

    /// Serialize this checkpoint to the bit-exact text format after validation.
    pub fn to_text(&self) -> Result<String, String> {
        self.validate()?;
        let mut out = String::new();
        let mode_tag = match self.density_mode {
            DensityEstimationMode::Baseline => "baseline",
            DensityEstimationMode::Continuity => "continuity",
            DensityEstimationMode::ContinuitySignedTait => "continuity_signed_tait",
        };
        let _ = writeln!(out, "units={}", self.units);
        let _ = writeln!(out, "time_s={}", fmt_f64(self.time_s));
        let _ = writeln!(out, "step_index={}", self.step_index);
        let _ = writeln!(out, "density_mode={mode_tag}");
        let _ = writeln!(
            out,
            "params={} {} {} {} {} {} {} {} {} {} {} {} {}",
            fmt_f64(self.params.smoothing_length_m),
            fmt_f64(self.params.rest_density_kg_m3),
            fmt_f64(self.params.particle_mass_kg),
            fmt_f64(self.params.eos_stiffness_pa),
            fmt_f64(self.params.eos_gamma),
            fmt_f64(self.params.speed_of_sound_m_s),
            fmt_f64(self.params.viscosity_alpha),
            fmt_f64(self.params.gravity_m_s2[0]),
            fmt_f64(self.params.gravity_m_s2[1]),
            fmt_f64(self.params.gravity_m_s2[2]),
            fmt_f64(self.params.dt_s),
            fmt_f64(self.params.wall_restitution),
            self.params.max_directed_pairs,
        );
        let _ = writeln!(
            out,
            "bounds={} {} {} {} {} {}",
            fmt_f64(self.bounds.min_m[0]),
            fmt_f64(self.bounds.min_m[1]),
            fmt_f64(self.bounds.min_m[2]),
            fmt_f64(self.bounds.max_m[0]),
            fmt_f64(self.bounds.max_m[1]),
            fmt_f64(self.bounds.max_m[2]),
        );
        let _ = writeln!(out, "count={}", self.state.particles.len());
        for i in 0..self.state.particles.len() {
            let p = self.state.particles[i];
            let v = self.state.velocities_m_s[i];
            let a = self.state.accelerations_m_s2[i];
            let _ = writeln!(
                out,
                "p={} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                p.id,
                fmt_f64(p.position_m[0]),
                fmt_f64(p.position_m[1]),
                fmt_f64(p.position_m[2]),
                fmt_f64(v[0]),
                fmt_f64(v[1]),
                fmt_f64(v[2]),
                fmt_f64(self.state.densities_kg_m3[i]),
                fmt_f64(self.state.pressures_pa[i]),
                fmt_f64(a[0]),
                fmt_f64(a[1]),
                fmt_f64(a[2]),
                u8::from(self.state.is_boundary_layer[i]),
                i,
            );
        }
        Ok(out)
    }

    /// Parse and strictly validate a checkpoint from the bit-exact text format.
    pub fn from_text(text: &str) -> Result<Self, String> {
        Self::from_text_bounded(text, MAX_CHECKPOINT_PARTICLES)
    }
    pub(crate) fn from_text_bounded(text: &str, limit: usize) -> Result<Self, String> {
        let mut lines = text.lines();
        let next_prefixed =
            |lines: &mut std::str::Lines<'_>, prefix: &str| -> Result<String, String> {
                let line = lines
                    .next()
                    .ok_or_else(|| format!("unexpected EOF waiting for '{prefix}'"))?;
                line.strip_prefix(prefix)
                    .map(str::to_string)
                    .ok_or_else(|| format!("expected prefix '{prefix}', got '{line}'"))
            };

        let units = next_prefixed(&mut lines, "units=")?;
        if units != CHECKPOINT_UNITS_SI {
            return Err(format!(
                "invalid checkpoint units: expected {CHECKPOINT_UNITS_SI}, got {units}"
            ));
        }
        let time_s = parse_f64(&next_prefixed(&mut lines, "time_s=")?, "time_s")?;
        let step_index: u64 = next_prefixed(&mut lines, "step_index=")?
            .parse()
            .map_err(|e| format!("invalid step_index: {e}"))?;
        let density_mode = match next_prefixed(&mut lines, "density_mode=")?.as_str() {
            "baseline" => DensityEstimationMode::Baseline,
            "continuity" => DensityEstimationMode::Continuity,
            "continuity_signed_tait" => DensityEstimationMode::ContinuitySignedTait,
            other => return Err(format!("unknown density_mode: {other}")),
        };
        let params_raw = next_prefixed(&mut lines, "params=")?;
        let ps: Vec<&str> = params_raw.split_whitespace().collect();
        if ps.len() != 13 {
            return Err(format!("expected 13 param columns, got {}", ps.len()));
        }
        let params = SphParams {
            smoothing_length_m: parse_f64(ps[0], "smoothing_length_m")?,
            rest_density_kg_m3: parse_f64(ps[1], "rest_density_kg_m3")?,
            particle_mass_kg: parse_f64(ps[2], "particle_mass_kg")?,
            eos_stiffness_pa: parse_f64(ps[3], "eos_stiffness_pa")?,
            eos_gamma: parse_f64(ps[4], "eos_gamma")?,
            speed_of_sound_m_s: parse_f64(ps[5], "speed_of_sound_m_s")?,
            viscosity_alpha: parse_f64(ps[6], "viscosity_alpha")?,
            gravity_m_s2: [
                parse_f64(ps[7], "gravity_m_s2[0]")?,
                parse_f64(ps[8], "gravity_m_s2[1]")?,
                parse_f64(ps[9], "gravity_m_s2[2]")?,
            ],
            dt_s: parse_f64(ps[10], "dt_s")?,
            wall_restitution: parse_f64(ps[11], "wall_restitution")?,
            max_directed_pairs: ps[12]
                .parse()
                .map_err(|e| format!("invalid max_directed_pairs: {e}"))?,
        };
        let bounds_raw = next_prefixed(&mut lines, "bounds=")?;
        let bs: Vec<&str> = bounds_raw.split_whitespace().collect();
        if bs.len() != 6 {
            return Err(format!("expected 6 bound columns, got {}", bs.len()));
        }
        let bounds = DomainBounds {
            min_m: [
                parse_f64(bs[0], "bounds.min_m[0]")?,
                parse_f64(bs[1], "bounds.min_m[1]")?,
                parse_f64(bs[2], "bounds.min_m[2]")?,
            ],
            max_m: [
                parse_f64(bs[3], "bounds.max_m[0]")?,
                parse_f64(bs[4], "bounds.max_m[1]")?,
                parse_f64(bs[5], "bounds.max_m[2]")?,
            ],
        };
        let count: usize = next_prefixed(&mut lines, "count=")?
            .parse()
            .map_err(|e| format!("invalid particle count: {e}"))?;
        if count == 0 || count > limit {
            return Err(format!(
                "checkpoint particle count must be in 1..={limit}, got {count}"
            ));
        }

        let mut particles = Vec::with_capacity(count);
        let mut velocities_m_s = Vec::with_capacity(count);
        let mut densities_kg_m3 = Vec::with_capacity(count);
        let mut pressures_pa = Vec::with_capacity(count);
        let mut accelerations_m_s2 = Vec::with_capacity(count);
        let mut is_boundary_layer = Vec::with_capacity(count);

        for i in 0..count {
            let row_raw = next_prefixed(&mut lines, "p=")?;
            let cols: Vec<&str> = row_raw.split_whitespace().collect();
            if cols.len() != 14 {
                return Err(format!(
                    "expected 14 particle columns at row {i}, got {}",
                    cols.len()
                ));
            }
            let col_idx: usize = cols[13]
                .parse()
                .map_err(|e| format!("invalid particle row index at row {i}: {e}"))?;
            if col_idx != i {
                return Err(format!(
                    "checkpoint particle index mismatch: expected {i}, got {col_idx}"
                ));
            }
            let id: u32 = cols[0]
                .parse()
                .map_err(|e| format!("invalid particle id at row {i}: {e}"))?;
            let boundary_flag = match cols[12] {
                "0" => false,
                "1" => true,
                other => {
                    return Err(format!(
                        "invalid boundary flag at row {i}: expected 0 or 1, got '{other}'"
                    ))
                }
            };
            particles.push(Particle {
                id,
                position_m: [
                    parse_f64(cols[1], "position_m[0]")?,
                    parse_f64(cols[2], "position_m[1]")?,
                    parse_f64(cols[3], "position_m[2]")?,
                ],
            });
            velocities_m_s.push([
                parse_f64(cols[4], "velocity_m_s[0]")?,
                parse_f64(cols[5], "velocity_m_s[1]")?,
                parse_f64(cols[6], "velocity_m_s[2]")?,
            ]);
            densities_kg_m3.push(parse_f64(cols[7], "density_kg_m3")?);
            pressures_pa.push(parse_f64(cols[8], "pressure_pa")?);
            accelerations_m_s2.push([
                parse_f64(cols[9], "acceleration_m_s2[0]")?,
                parse_f64(cols[10], "acceleration_m_s2[1]")?,
                parse_f64(cols[11], "acceleration_m_s2[2]")?,
            ]);
            is_boundary_layer.push(boundary_flag);
        }

        if let Some(extra) = lines.next() {
            return Err(format!("unexpected trailing checkpoint line: '{extra}'"));
        }

        let cp = Self {
            units,
            time_s,
            step_index,
            density_mode,
            params,
            bounds,
            state: SphState {
                particles,
                velocities_m_s,
                densities_kg_m3,
                pressures_pa,
                accelerations_m_s2,
                is_boundary_layer,
                density_mode,
                step_index,
            },
        };
        cp.validate()?;
        Ok(cp)
    }

    /// Validate and write this checkpoint to disk.
    pub fn write_to_path(&self, path: &Path) -> Result<(), String> {
        let text = self.to_text()?;
        std::fs::write(path, text).map_err(|e| format!("failed to write checkpoint: {e}"))
    }

    /// Read, parse, and validate a checkpoint from disk.
    pub fn read_from_path(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("failed to read checkpoint: {e}"))?;
        Self::from_text(&text)
    }
}

/// Summary comparing simulated particle pressures against analytical hydrostatic `rho * g * depth`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrostaticProfileReport {
    pub surface_y_m: f64,
    pub sample_count: usize,
    pub bottom_half_count: usize,
    pub top_half_count: usize,
    pub bottom_mean_pressure_pa: f64,
    pub top_mean_pressure_pa: f64,
    pub mean_abs_error_pa: f64,
    pub max_abs_error_pa: f64,
    pub rmse_pa: f64,
    pub mean_rel_error: f64,
}

/// Evaluate particle pressures against the analytical hydrostatic profile
/// `p(y) = rho_0 * |g_y| * max(0, surface_y_m - y)`.
pub fn evaluate_hydrostatic_profile(
    state: &SphState,
    params: &SphParams,
    surface_y_m: f64,
    mid_y_m: f64,
) -> Result<HydrostaticProfileReport, String> {
    params.validate()?;
    if !surface_y_m.is_finite() || !mid_y_m.is_finite() {
        return Err("surface_y_m and mid_y_m must be finite".into());
    }
    if state.particles.is_empty() || state.particles.len() != state.pressures_pa.len() {
        return Err("state particles and pressures_pa must be non-empty and aligned".into());
    }

    let g_abs = params.gravity_m_s2[1].abs();
    let mut sum_abs_err = 0.0;
    let mut max_abs_err = 0.0f64;
    let mut sum_sq_err = 0.0;
    let mut sum_rel_err = 0.0;
    let mut rel_count = 0usize;
    let mut bot_p = 0.0;
    let mut bot_n = 0usize;
    let mut top_p = 0.0;
    let mut top_n = 0usize;

    for (p, &pressure) in state.particles.iter().zip(state.pressures_pa.iter()) {
        if !p.position_m[1].is_finite() || !pressure.is_finite() {
            return Err("particle y position and pressure must be finite".into());
        }
        let depth = (surface_y_m - p.position_m[1]).max(0.0);
        let p_exact = params.rest_density_kg_m3 * g_abs * depth;
        let err = (pressure - p_exact).abs();
        sum_abs_err += err;
        max_abs_err = max_abs_err.max(err);
        sum_sq_err += err * err;
        if p_exact > 0.0 {
            sum_rel_err += err / p_exact;
            rel_count += 1;
        }
        if p.position_m[1] < mid_y_m {
            bot_p += pressure;
            bot_n += 1;
        } else {
            top_p += pressure;
            top_n += 1;
        }
    }

    let n = state.particles.len() as f64;
    Ok(HydrostaticProfileReport {
        surface_y_m,
        sample_count: state.particles.len(),
        bottom_half_count: bot_n,
        top_half_count: top_n,
        bottom_mean_pressure_pa: if bot_n > 0 { bot_p / bot_n as f64 } else { 0.0 },
        top_mean_pressure_pa: if top_n > 0 { top_p / top_n as f64 } else { 0.0 },
        mean_abs_error_pa: sum_abs_err / n,
        max_abs_error_pa: max_abs_err,
        rmse_pa: (sum_sq_err / n).sqrt(),
        mean_rel_error: if rel_count > 0 {
            sum_rel_err / rel_count as f64
        } else {
            0.0
        },
    })
}

fn fmt_f64(v: f64) -> String {
    format!("{:016x}", v.to_bits())
}

fn parse_f64(s: &str, field: &str) -> Result<f64, String> {
    if s.len() != 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid hex f64 width/digits for {field}: expected 16 ASCII hex chars, got '{s}'"
        ));
    }
    let bits =
        u64::from_str_radix(s, 16).map_err(|e| format!("invalid hex f64 bits for {field}: {e}"))?;
    let val = f64::from_bits(bits);
    if !val.is_finite() {
        return Err(format!("non-finite f64 value for {field}"));
    }
    Ok(val)
}
