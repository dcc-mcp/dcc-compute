//! Deterministic seeded 2D periodic scalar fields in explicit world units (meters).
//!
//! Supported layer kinds for Slice 1:
//! - `PeriodicSine`: analytic periodic wave with exact derivatives and exact box-average sinc filter.
//! - `PeriodicFbm`: 2D periodic multi-octave smooth value noise with footprint-aware sinc attenuation.
//! - `Cellular`: 2D periodic Worley distance (`F1`, `F2`, or edge `F2 - F1`) field.
//!
//! Every evaluation is pure, stateless, and strictly keyed on `(x_m, y_m, footprint_m, seed, params)`.
//! Consequently, sampling the same world coordinate and footprint produces identical results
//! regardless of bake resolution, tile partition, or tile evaluation order.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Declared pixel-footprint filtering mode for field evaluation and baking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterMode {
    /// Point sample at the exact coordinate / texel center (no anti-alias attenuation).
    Point,
    /// Exact box average where closed-form exists (`PeriodicSine`), and footprint-aware
    /// attenuation / stratified box averaging for multi-octave and cellular layers.
    ExactBox,
}

impl FilterMode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::ExactBox => "exact_box",
        }
    }
}

/// Output mode for a periodic cellular (Worley) field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellularOutput {
    /// Nearest feature-point distance in cell units (roughly `[0, ~1.2]`).
    F1,
    /// Second-nearest feature-point distance in cell units.
    F2,
    /// Edge distance `F2 - F1` (0 on cell borders, positive inside cells).
    Edge,
}

/// Typed procedural field specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FieldSpec {
    /// Analytic unit-amplitude periodic sine:
    /// `amplitude * sin(2*pi*(cycles_x * u + cycles_y * v) + phase_rad)`.
    PeriodicSine {
        cycles_x: f64,
        cycles_y: f64,
        #[serde(default)]
        phase_rad: f64,
    },
    /// 2D periodic multi-octave smooth value noise (output roughly in `[-1, 1]`).
    PeriodicFbm {
        base_period_x: u32,
        base_period_y: u32,
        octaves: u32,
        lacunarity: u32,
        persistence: f64,
        /// Optional local seed offset combined deterministically with the recipe seed.
        #[serde(default)]
        seed_offset: u64,
    },
    /// 2D periodic cellular (Worley) distance or edge field.
    Cellular {
        cells_x: u32,
        cells_y: u32,
        /// Jitter factor in `[0, 1]` controlling feature-point offset from cell center.
        jitter: f64,
        output: CellularOutput,
        /// Optional smoothstep bevel width applied to `edge` (0 disables remapping).
        #[serde(default)]
        bevel_width: f64,
        #[serde(default)]
        seed_offset: u64,
    },
}

/// One weighted composable field layer inside a material recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldLayer {
    pub id: String,
    pub weight: f64,
    #[serde(default)]
    pub bias: f64,
    pub field: FieldSpec,
}

/// Validate a `FieldSpec` against bounded deterministic domain rules.
pub fn validate_field_spec(spec: &FieldSpec, label: &str) -> Result<(), String> {
    match spec {
        FieldSpec::PeriodicSine {
            cycles_x,
            cycles_y,
            phase_rad,
        } => {
            if !cycles_x.is_finite() || !cycles_y.is_finite() || !phase_rad.is_finite() {
                return Err(format!("{label}: periodic_sine parameters must be finite"));
            }
            if cycles_x.abs() > 10_000.0 || cycles_y.abs() > 10_000.0 {
                return Err(format!(
                    "{label}: periodic_sine cycle counts exceed bound 10000"
                ));
            }
        }
        FieldSpec::PeriodicFbm {
            base_period_x,
            base_period_y,
            octaves,
            lacunarity,
            persistence,
            ..
        } => {
            if *base_period_x == 0 || *base_period_y == 0 {
                return Err(format!("{label}: periodic_fbm base_period must be >= 1"));
            }
            if *base_period_x > 4096 || *base_period_y > 4096 {
                return Err(format!(
                    "{label}: periodic_fbm base_period exceeds bound 4096"
                ));
            }
            if *octaves == 0 || *octaves > 12 {
                return Err(format!("{label}: periodic_fbm octaves must be in 1..=12"));
            }
            if *lacunarity == 0 || *lacunarity > 4 {
                return Err(format!("{label}: periodic_fbm lacunarity must be in 1..=4"));
            }
            if !persistence.is_finite() || !(0.0..=1.0).contains(persistence) {
                return Err(format!(
                    "{label}: periodic_fbm persistence must be finite in [0, 1]"
                ));
            }
        }
        FieldSpec::Cellular {
            cells_x,
            cells_y,
            jitter,
            bevel_width,
            ..
        } => {
            if *cells_x == 0 || *cells_y == 0 || *cells_x > 512 || *cells_y > 512 {
                return Err(format!(
                    "{label}: cellular cells_x/cells_y must be in 1..=512"
                ));
            }
            if !jitter.is_finite() || !(0.0..=1.0).contains(jitter) {
                return Err(format!("{label}: cellular jitter must be finite in [0, 1]"));
            }
            if !bevel_width.is_finite() || *bevel_width < 0.0 || *bevel_width > 2.0 {
                return Err(format!(
                    "{label}: cellular bevel_width must be finite in [0, 2]"
                ));
            }
        }
    }
    Ok(())
}

/// Normalized sinc: `sin(x) / x` with exact value `1.0` at `x = 0`.
#[inline]
#[must_use]
pub fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        libm::sin(x) / x
    }
}

/// Analytic box-average gain for a periodic wave with `cycles` across a normalized footprint `du`.
///
/// Exact integral: `(1 / du) * integral_{u-du/2}^{u+du/2} sin(2*pi*f*t) dt = sinc(pi*f*du) * sin(2*pi*f*u)`.
#[inline]
#[must_use]
pub fn box_filter_gain(cycles: f64, footprint_uv: f64) -> f64 {
    sinc(PI * cycles * footprint_uv)
}

/// Evaluate a field at world position `(x_m, y_m)` with domain `physical_size_m`,
/// optional pixel footprint `footprint_m` (meters), and declared `FilterMode`.
#[must_use]
pub fn evaluate_field_world(
    spec: &FieldSpec,
    seed: u64,
    x_m: f64,
    y_m: f64,
    physical_size_m: [f64; 2],
    footprint_m: [f64; 2],
    filter_mode: FilterMode,
) -> f64 {
    let u = (x_m / physical_size_m[0]).rem_euclid(1.0);
    let v = (y_m / physical_size_m[1]).rem_euclid(1.0);
    let du = (footprint_m[0] / physical_size_m[0]).max(0.0);
    let dv = (footprint_m[1] / physical_size_m[1]).max(0.0);
    evaluate_field_uv(spec, seed, u, v, du, dv, filter_mode)
}

/// Evaluate a field at normalized periodic domain coordinates `(u, v) in [0, 1)^2`
/// with normalized footprint `(du, dv)` and declared `FilterMode`.
#[must_use]
pub fn evaluate_field_uv(
    spec: &FieldSpec,
    seed: u64,
    u: f64,
    v: f64,
    du: f64,
    dv: f64,
    filter_mode: FilterMode,
) -> f64 {
    let u = u.rem_euclid(1.0);
    let v = v.rem_euclid(1.0);
    match spec {
        FieldSpec::PeriodicSine {
            cycles_x,
            cycles_y,
            phase_rad,
        } => {
            let base = libm::sin(2.0 * PI * (cycles_x * u + cycles_y * v) + phase_rad);
            match filter_mode {
                FilterMode::Point => base,
                FilterMode::ExactBox => {
                    base * box_filter_gain(*cycles_x, du) * box_filter_gain(*cycles_y, dv)
                }
            }
        }
        FieldSpec::PeriodicFbm {
            base_period_x,
            base_period_y,
            octaves,
            lacunarity,
            persistence,
            seed_offset,
        } => eval_periodic_fbm(
            seed.wrapping_add(*seed_offset),
            u,
            v,
            du,
            dv,
            *base_period_x,
            *base_period_y,
            *octaves,
            *lacunarity,
            *persistence,
            filter_mode,
        ),
        FieldSpec::Cellular {
            cells_x,
            cells_y,
            jitter,
            output,
            bevel_width,
            seed_offset,
        } => {
            let s = seed.wrapping_add(*seed_offset);
            match filter_mode {
                FilterMode::Point => {
                    eval_cellular_point(s, u, v, *cells_x, *cells_y, *jitter, *output, *bevel_width)
                }
                FilterMode::ExactBox => {
                    if du <= 0.0 && dv <= 0.0 {
                        return eval_cellular_point(
                            s,
                            u,
                            v,
                            *cells_x,
                            *cells_y,
                            *jitter,
                            *output,
                            *bevel_width,
                        );
                    }
                    // 2x2 stratified box average inside the pixel footprint.
                    let mut sum = 0.0;
                    for sy in 0..2 {
                        let ov = ((sy as f64 + 0.5) * 0.5 - 0.5) * dv;
                        for sx in 0..2 {
                            let ou = ((sx as f64 + 0.5) * 0.5 - 0.5) * du;
                            sum += eval_cellular_point(
                                s,
                                (u + ou).rem_euclid(1.0),
                                (v + ov).rem_euclid(1.0),
                                *cells_x,
                                *cells_y,
                                *jitter,
                                *output,
                                *bevel_width,
                            );
                        }
                    }
                    sum * 0.25
                }
            }
        }
    }
}

/// Evaluate exact analytical partial derivatives `(df/du, df/dv)` of a `PeriodicSine` field.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_sine_derivatives_uv(
    cycles_x: f64,
    cycles_y: f64,
    phase_rad: f64,
    u: f64,
    v: f64,
    du: f64,
    dv: f64,
    filter_mode: FilterMode,
) -> (f64, f64) {
    let gain = match filter_mode {
        FilterMode::Point => 1.0,
        FilterMode::ExactBox => box_filter_gain(cycles_x, du) * box_filter_gain(cycles_y, dv),
    };
    let c = libm::cos(2.0 * PI * (cycles_x * u + cycles_y * v) + phase_rad) * gain;
    (2.0 * PI * cycles_x * c, 2.0 * PI * cycles_y * c)
}

/// Detect whether any octave in `spec` exceeds the Nyquist limit for normalized footprint `(du, dv)`.
#[must_use]
pub fn has_aliasing_risk(spec: &FieldSpec, du: f64, dv: f64) -> bool {
    match spec {
        FieldSpec::PeriodicSine {
            cycles_x, cycles_y, ..
        } => (cycles_x.abs() * du > 0.5) || (cycles_y.abs() * dv > 0.5),
        FieldSpec::PeriodicFbm {
            base_period_x,
            base_period_y,
            octaves,
            lacunarity,
            ..
        } => {
            let mut px = *base_period_x as f64;
            let mut py = *base_period_y as f64;
            for _ in 0..*octaves {
                if px * du > 0.5 || py * dv > 0.5 {
                    return true;
                }
                px *= *lacunarity as f64;
                py *= *lacunarity as f64;
            }
            false
        }
        FieldSpec::Cellular {
            cells_x, cells_y, ..
        } => (*cells_x as f64 * du > 0.5) || (*cells_y as f64 * dv > 0.5),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_periodic_fbm(
    seed: u64,
    u: f64,
    v: f64,
    du: f64,
    dv: f64,
    base_period_x: u32,
    base_period_y: u32,
    octaves: u32,
    lacunarity: u32,
    persistence: f64,
    filter_mode: FilterMode,
) -> f64 {
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amp = 1.0;
    let mut px = base_period_x as u64;
    let mut py = base_period_y as u64;

    for octave in 0..octaves {
        let octave_seed = splitmix64(seed ^ (octave as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let filter_gain = match filter_mode {
            FilterMode::Point => 1.0,
            FilterMode::ExactBox => {
                // Smooth sinc-based footprint attenuation per octave frequency.
                let fx = px as f64 * 0.5;
                let fy = py as f64 * 0.5;
                (box_filter_gain(fx, du) * box_filter_gain(fy, dv)).abs()
            }
        };
        if filter_gain > 1e-9 {
            let n = eval_periodic_value_noise(octave_seed, u, v, px, py);
            sum += n * amp * filter_gain;
        }
        norm += amp;
        amp *= persistence;
        px = px.saturating_mul(lacunarity as u64);
        py = py.saturating_mul(lacunarity as u64);
    }

    if norm > 0.0 {
        sum / norm
    } else {
        0.0
    }
}

fn eval_periodic_value_noise(seed: u64, u: f64, v: f64, period_x: u64, period_y: u64) -> f64 {
    let x = u * period_x as f64;
    let y = v * period_y as f64;
    let ix0 = x.floor() as i64;
    let iy0 = y.floor() as i64;
    let fx = x - ix0 as f64;
    let fy = y - iy0 as f64;

    let sx = quintic_fade(fx);
    let sy = quintic_fade(fy);

    let px = period_x as i64;
    let py = period_y as i64;
    let x0 = ix0.rem_euclid(px) as u64;
    let x1 = (ix0 + 1).rem_euclid(px) as u64;
    let y0 = iy0.rem_euclid(py) as u64;
    let y1 = (iy0 + 1).rem_euclid(py) as u64;

    let n00 = hash_to_signed(seed, x0, y0);
    let n10 = hash_to_signed(seed, x1, y0);
    let n01 = hash_to_signed(seed, x0, y1);
    let n11 = hash_to_signed(seed, x1, y1);

    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

#[allow(clippy::too_many_arguments)]
fn eval_cellular_point(
    seed: u64,
    u: f64,
    v: f64,
    cells_x: u32,
    cells_y: u32,
    jitter: f64,
    output: CellularOutput,
    bevel_width: f64,
) -> f64 {
    let cx_f = u * cells_x as f64;
    let cy_f = v * cells_y as f64;
    let ix = cx_f.floor() as i64;
    let iy = cy_f.floor() as i64;
    let px = cells_x as i64;
    let py = cells_y as i64;

    let mut f1_sq = f64::INFINITY;
    let mut f2_sq = f64::INFINITY;

    for dy in -1..=1 {
        let ny = iy + dy;
        let wy = ny.rem_euclid(py) as u64;
        for dx in -1..=1 {
            let nx = ix + dx;
            let wx = nx.rem_euclid(px) as u64;

            let jx = hash_to_unit(seed ^ 0xa24b_aed4_963e_e407, wx, wy);
            let jy = hash_to_unit(seed ^ 0x9fb2_1c65_1e98_df25, wx, wy);

            let feature_x = nx as f64 + 0.5 + (jx - 0.5) * jitter;
            let feature_y = ny as f64 + 0.5 + (jy - 0.5) * jitter;

            let rx = feature_x - cx_f;
            let ry = feature_y - cy_f;
            let d_sq = rx * rx + ry * ry;

            if d_sq < f1_sq {
                f2_sq = f1_sq;
                f1_sq = d_sq;
            } else if d_sq < f2_sq {
                f2_sq = d_sq;
            }
        }
    }

    let f1 = f1_sq.sqrt();
    let f2 = f2_sq.sqrt();
    match output {
        CellularOutput::F1 => f1,
        CellularOutput::F2 => f2,
        CellularOutput::Edge => {
            let edge = (f2 - f1).max(0.0);
            if bevel_width > 0.0 {
                smoothstep(0.0, bevel_width, edge)
            } else {
                edge
            }
        }
    }
}

#[inline]
fn quintic_fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn lattice_hash(seed: u64, x: u64, y: u64) -> u64 {
    let h = seed
        ^ splitmix64(x.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ splitmix64(y.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    splitmix64(h)
}

#[inline]
fn hash_to_unit(seed: u64, x: u64, y: u64) -> f64 {
    // Upper 53 bits for exact uniform mapping in [0, 1).
    ((lattice_hash(seed, x, y) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn hash_to_signed(seed: u64, x: u64, y: u64) -> f64 {
    hash_to_unit(seed, x, y) * 2.0 - 1.0
}
