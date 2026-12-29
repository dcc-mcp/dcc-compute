//! Bounded periodic MAC transport over explicit, editable volume tiles.
//! Only the adapter owns VDB I/O and host scene changes.
mod advection;
mod grid;
mod pressure;
use grid::{Field, Index, Shape};
pub use pressure::Projection;
use serde::{Deserialize, Serialize};

pub type V = [f64; 3];
fn valid_vector(v: V) -> bool {
    v.iter().all(|x| x.is_finite() && x.abs() <= 1e6)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Storage {
    Dense,
    Sparse,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Cell {
    density: f64,
    temperature: f64,
    velocity: V,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Voxel {
    /// Local X-fastest linear offset, x + 4y + 16z.
    pub index: u8,
    pub density_kg_m3: f64,
    pub temperature_delta_k: f64,
    /// MAC face velocities at +X, +Y, +Z relative to the uniform field.
    pub velocity_delta_m_s: V,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Tile {
    pub origin: Index,
    pub cells: Vec<Voxel>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GridState {
    pub revision: String,
    pub time_s: f64,
    pub step_index: u64,
    pub origin_m: V,
    pub resolution: Index,
    pub voxel_m: f64,
    pub background_m_s: V,
    pub tiles: Vec<Tile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub state: GridState,
    pub storage: Storage,
    pub dt_s: f64,
    pub steps: usize,
    pub project: bool,
    pub reference_density_kg_m3: f64,
    pub buoyancy_m_s2_k: f64,
    pub divergence_tolerance_s_inv: f64,
    pub max_pressure_iterations: usize,
}

#[derive(Debug, Serialize)]
pub struct Metrics {
    pub active_cells: usize,
    pub active_tiles: usize,
    pub allocated_cells: usize,
    pub mass_kg: f64,
    pub excess_temperature_k_m3: f64,
    pub kinetic_j: f64,
    pub divergence_max_s_inv: f64,
    pub curl_rms_s_inv: f64,
}

#[derive(Debug, Serialize)]
pub struct Step {
    pub step_index: u64,
    pub time_s: f64,
    pub projection: Option<Projection>,
    pub velocity_visits: usize,
    pub tracer_visits: usize,
    pub maximum_outgoing_fraction: f64,
    pub periodic_transfer_kg: V,
    pub mass_change_kg: f64,
    pub metrics: Metrics,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub algorithm: &'static str,
    pub boundary: &'static str,
    pub storage: Storage,
    pub fields: [&'static str; 3],
    pub initial: Metrics,
    pub samples: Vec<Step>,
    pub state: GridState,
}

fn validate(q: &Request) -> Result<(), String> {
    let s = &q.state;
    if q.schema_version != 1
        || q.revision.trim().is_empty()
        || q.revision.len() > 256
        || q.revision != s.revision
        || !valid_vector(s.origin_m)
        || !valid_vector(s.background_m_s)
        || s.resolution
            .iter()
            .any(|&n| !(4..=128).contains(&n) || n % grid::SIDE != 0)
        || !(1e-6..=1e4).contains(&s.voxel_m)
        || !(0.0..=1e8).contains(&s.time_s)
        || q.steps > 64
        || s.step_index.checked_add(q.steps as u64).is_none()
        || !(1e-9..=1.).contains(&q.dt_s)
        || !(1e-3..=1e4).contains(&q.reference_density_kg_m3)
        || !(0.0..=1e3).contains(&q.buoyancy_m_s2_k)
        || !(1e-12..=1.).contains(&q.divergence_tolerance_s_inv)
        || !(1..=512).contains(&q.max_pressure_iterations)
    {
        return Err("invalid volume dimensions, units, controls or revision".into());
    }
    let count = Shape(s.resolution).count();
    if count > 65536
        || count * q.steps > 1_048_576
        || (q.project && count * q.steps * q.max_pressure_iterations > 64_000_000)
    {
        return Err("volume cell or pressure budget exceeded".into());
    }
    if q.steps > 0 && s.background_m_s.iter().map(|v| v.abs()).sum::<f64>() * q.dt_s > s.voxel_m {
        return Err("background displacement exceeds one cell".into());
    }
    Ok(())
}

fn squared(v: V) -> f64 {
    v.iter().map(|s| s * s).sum()
}

fn metrics(f: &Field, q: &Request) -> Metrics {
    let h = q.state.voxel_m;
    let mut mass = 0.;
    let mut thermal = 0.;
    let mut energy = 0.;
    let mut divergence = 0_f64;
    let mut curl = 0.;
    let mut active = 0;
    let mut tiles = 0;
    for t in f.work(true) {
        let before = active;
        for p in f.shape.points(t) {
            let cell = f.get(p);
            if cell != Cell::default() {
                active += 1;
                mass += cell.density;
                thermal += cell.temperature;
                energy += squared(std::array::from_fn(|i| f.velocity(p, i)));
            }
            divergence = divergence.max(pressure::divergence(f, p, h).abs());
            // Edge-centered curl components from staggered velocities.
            let d = |axis, component| {
                (f.get(f.shape.neighbor(p, axis, 1)).velocity[component] - cell.velocity[component])
                    / h
            };
            curl += squared([d(1, 2) - d(2, 1), d(2, 0) - d(0, 2), d(0, 1) - d(1, 0)]);
        }
        tiles += usize::from(active > before);
    }
    let n = f.shape.count();
    energy += (n - active) as f64 * squared(f.background);
    Metrics {
        active_cells: active,
        active_tiles: tiles,
        allocated_cells: f.allocated(),
        mass_kg: mass * h.powi(3),
        excess_temperature_k_m3: thermal * h.powi(3),
        kinetic_j: 0.5 * q.reference_density_kg_m3 * energy * h.powi(3),
        divergence_max_s_inv: divergence,
        curl_rms_s_inv: (curl / n as f64).sqrt(),
    }
}

/// Advect staggered velocity, optionally project it, then transfer tracers
/// conservatively using the same face fluxes on both sides of a boundary.
pub fn simulate(mut q: Request) -> Result<Report, String> {
    validate(&q)?;
    let mut current = Field::load(&q.state, q.storage)?;
    let initial = metrics(&current, &q);
    let mut mass = initial.mass_kg;
    let mut samples = Vec::with_capacity(q.steps);
    for _ in 0..q.steps {
        let time = q.state.time_s + q.dt_s;
        if time <= q.state.time_s || time > 1e8 {
            return Err("unrepresentable volume time".into());
        }
        let (mut next, velocity_visits) = advection::velocity(&current, &q)?;
        let projection = if q.project {
            Some(pressure::solve(&mut next, &q)?)
        } else {
            None
        };
        let transfer = advection::tracers(&next, &q)?;
        current = transfer.field;
        let summary = metrics(&current, &q);
        let change = summary.mass_kg - mass;
        mass = summary.mass_kg;
        q.state.time_s = time;
        q.state.step_index += 1;
        samples.push(Step {
            step_index: q.state.step_index,
            time_s: time,
            projection,
            velocity_visits,
            tracer_visits: transfer.visits,
            maximum_outgoing_fraction: transfer.courant,
            periodic_transfer_kg: transfer.seam_mass_kg,
            mass_change_kg: change,
            metrics: summary,
        })
    }
    q.state.tiles = current.export();
    Ok(Report {
        schema_version: 1,
        revision: q.revision,
        algorithm: "mac_periodic_v1",
        boundary: "periodic",
        fields: ["density_kg_m3", "temperature_delta_k", "velocity_delta_m_s"],
        storage: q.storage,
        initial,
        samples,
        state: q.state,
    })
}
