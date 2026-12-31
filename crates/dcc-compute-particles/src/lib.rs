//! Deterministic exact-radius indexing and a bounded WCSPH reference solver.
//! Positions and radii use f64 metres. Original particle IDs are preserved.
pub mod checkpoint;
pub mod dynamics;
pub mod gpu;
pub mod sph;

pub use gpu::{
    inspect_neighbors_gpu, probe_gpu_capability, GpuBackendError, GpuCapability,
    GpuNeighborReceipt, GpuNeighborReport,
};

use serde::{Deserialize, Serialize};
use std::mem::size_of;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Particle {
    pub id: u32,
    pub position_m: [f64; 3],
}

type Coord = [i32; 3];
#[derive(Clone, Copy)]
struct Cell {
    coord: Coord,
    start: u32,
}

/// Borrows immutable particle positions; moving particles requires rebuilding the index.
/// Occupied cells only, sorted lexicographically. No dense world-sized grid or stored neighbors.
pub struct NeighborIndex<'a> {
    particles: &'a [Particle],
    origin_m: [f64; 3],
    radius_m: f64,
    width_m: f64,
    cells: Vec<Cell>,
    order: Vec<u32>,
    by_id: Vec<(u32, u32)>,
}

fn cell_of(p: [f64; 3], width: f64) -> Coord {
    p.map(|x| (x / width).floor() as i32)
}

fn rebase(p: [f64; 3], origin: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| p[axis] - origin[axis])
}

impl<'a> NeighborIndex<'a> {
    /// The grid cell is slightly wider than the query radius solely to guard candidate
    /// selection against f64 cell-boundary rounding. The final distance test is unchanged.
    /// Reject coordinates beyond +/-2^30 cell widths; translate to a local origin if needed.
    pub fn new(particles: &'a [Particle], radius_m: f64) -> Result<Self, String> {
        Self::with_origin(particles, radius_m, [0.0; 3])
    }

    fn with_origin(
        particles: &'a [Particle],
        radius_m: f64,
        origin_m: [f64; 3],
    ) -> Result<Self, String> {
        if particles.is_empty() || particles.len() > u32::MAX as usize {
            return Err("particle count must be in 1..=u32::MAX".into());
        }
        if origin_m.iter().any(|x| !x.is_finite()) {
            return Err("coordinate_frame_origin_m must be finite".into());
        }
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !radius_m.powi(2).is_finite()
            || radius_m.powi(2) == 0.0
        {
            return Err("radius_m must be positive, finite and have a representable square".into());
        }
        let width_m = radius_m * 1.000001;
        let mut entries = Vec::with_capacity(particles.len());
        let mut by_id = Vec::with_capacity(particles.len());
        for (i, p) in particles.iter().enumerate() {
            if p.position_m.iter().any(|x| !x.is_finite()) {
                return Err(
                    "particle positions must be finite and within +/-2^30 cell widths".into(),
                );
            }
            let local = rebase(p.position_m, origin_m);
            if local.iter().any(|x| !x.is_finite()) {
                return Err("rebased particle positions must be finite".into());
            }
            if local
                .iter()
                .any(|x| (x / width_m).abs() > (1u64 << 30) as f64)
            {
                return Err(
                    "particle positions must be finite and within +/-2^30 cell widths".into(),
                );
            }
            entries.push((cell_of(local, width_m), i as u32));
            by_id.push((p.id, i as u32));
        }
        by_id.sort_unstable();
        if by_id.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err("duplicate particle id".into());
        }
        entries.sort_unstable();
        let nc = 1 + entries.windows(2).filter(|w| w[0].0 != w[1].0).count();
        let mut cells = Vec::with_capacity(nc);
        let mut order = Vec::with_capacity(particles.len());
        for (coord, i) in entries {
            if cells.last().is_none_or(|c: &Cell| c.coord != coord) {
                cells.push(Cell {
                    coord,
                    start: order.len() as u32,
                });
            }
            order.push(i);
        }
        Ok(Self {
            particles,
            origin_m,
            radius_m,
            width_m,
            cells,
            order,
            by_id,
        })
    }

    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }
    pub fn occupied_cell_count(&self) -> usize {
        self.cells.len()
    }
    /// Actual owned vector capacity bytes, excluding borrowed particles and scratch/allocator overhead.
    pub fn index_capacity_bytes(&self) -> usize {
        self.cells.capacity() * size_of::<Cell>()
            + self.order.capacity() * size_of::<u32>()
            + self.by_id.capacity() * size_of::<(u32, u32)>()
    }

    fn fill_row(&self, i: usize, out: &mut Vec<u32>) {
        out.clear();
        let p = self.particles[i].position_m;
        let c = cell_of(rebase(p, self.origin_m), self.width_m);
        for x in c[0] - 1..=c[0] + 1 {
            for y in c[1] - 1..=c[1] + 1 {
                for z in c[2] - 1..=c[2] + 1 {
                    let Ok(k) = self
                        .cells
                        .binary_search_by_key(&[x, y, z], |cell| cell.coord)
                    else {
                        continue;
                    };
                    let start = self.cells[k].start as usize;
                    let end = self
                        .cells
                        .get(k + 1)
                        .map_or(self.order.len(), |cell| cell.start as usize);
                    for &j in &self.order[start..end] {
                        if j as usize == i {
                            continue;
                        }
                        let q = self.particles[j as usize];
                        // Normalized displacement avoids overflow and underflow in squared SI distances.
                        let d = std::array::from_fn::<_, 3, _>(|axis| {
                            (p[axis] - q.position_m[axis]) / self.radius_m
                        });
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= 1.0 {
                            out.push(q.id);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
    }

    /// Caller-owned scratch is reused. Row index addresses input order; returned IDs are original IDs.
    pub fn query_row(&self, row: usize, out: &mut Vec<u32>) -> Result<(), String> {
        if row >= self.particles.len() {
            return Err("particle row out of range".into());
        }
        self.fill_row(row, out);
        Ok(())
    }

    /// Query by original ID, independent of source ordering. Coincident distinct IDs are neighbors.
    pub fn query_id(&self, id: u32, out: &mut Vec<u32>) -> Result<(), String> {
        let i = self
            .by_id
            .binary_search_by_key(&id, |p| p.0)
            .map_err(|_| "unknown original particle id")?;
        self.fill_row(self.by_id[i].1 as usize, out);
        Ok(())
    }

    /// Optional materialization for repeated sweeps. Row order matches the input slice.
    /// Full directed pairs, no truncation. Budget is checked before allocating the pair array.
    pub fn materialize_csr(&self, max_directed_pairs: u32) -> Result<NeighborCsr, String> {
        let mut offsets = Vec::with_capacity(self.particles.len() + 1);
        let mut scratch = Vec::new();
        let mut count = 0u32;
        offsets.push(count);
        for i in 0..self.particles.len() {
            self.fill_row(i, &mut scratch);
            let row_count =
                u32::try_from(scratch.len()).map_err(|_| "neighbor count exceeds u32")?;
            count = count
                .checked_add(row_count)
                .filter(|&n| n <= max_directed_pairs)
                .ok_or("directed neighbor budget exceeded")?;
            offsets.push(count);
        }
        let mut neighbor_ids = Vec::with_capacity(count as usize);
        for i in 0..self.particles.len() {
            self.fill_row(i, &mut scratch);
            neighbor_ids.extend_from_slice(&scratch);
        }
        Ok(NeighborCsr {
            offsets,
            neighbor_ids,
        })
    }
}

/// Read-only CSR using original neighbor IDs, one directed row per input particle.
pub struct NeighborCsr {
    offsets: Vec<u32>,
    neighbor_ids: Vec<u32>,
}
impl NeighborCsr {
    pub fn row(&self, row: usize) -> Option<&[u32]> {
        let range = self.offsets.get(row..row.checked_add(2)?)?;
        Some(&self.neighbor_ids[range[0] as usize..range[1] as usize])
    }
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }
    pub fn neighbor_ids(&self) -> &[u32] {
        &self.neighbor_ids
    }
    pub fn capacity_bytes(&self) -> usize {
        (self.offsets.capacity() + self.neighbor_ids.capacity()) * size_of::<u32>()
    }
}

/// Execution backend requested for neighbor inspection.
/// GPU requests fail closed when the requested backend is unavailable rather than falling back.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ComputeBackend {
    #[default]
    Cpu,
    GpuWgpu,
}

/// Floating-point precision mode for coordinate and distance evaluation.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionMode {
    #[default]
    F64,
    F32Rebased,
}

/// Bounded inline transport request. One snapshot; no state or filesystem access in MCP.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NeighborRequest {
    pub schema_version: u32,
    pub coordinate_space: String,
    pub unit: String,
    pub revision: String,
    pub radius_m: f64,
    pub particles: Vec<Particle>,
    pub query_ids: Vec<u32>,
    pub max_output_neighbors: u32,
    #[serde(default)]
    pub backend: ComputeBackend,
    #[serde(default)]
    pub precision: PrecisionMode,
    #[serde(default)]
    pub coordinate_frame_origin_m: [f64; 3],
}
#[derive(Serialize, Debug)]
pub struct NeighborRow {
    pub source_id: u32,
    pub neighbor_ids: Vec<u32>,
}
#[derive(Serialize, Debug)]
pub struct NeighborReport {
    pub schema_version: u32,
    pub revision: String,
    pub coordinate_space: String,
    pub unit: String,
    pub backend: ComputeBackend,
    pub precision: PrecisionMode,
    pub coordinate_frame_origin_m: [f64; 3],
    pub radius_m: f64,
    pub particle_count: usize,
    pub occupied_cell_count: usize,
    pub directed_neighbors: usize,
    pub rows: Vec<NeighborRow>,
}

/// SDK/CLI/MCP share the same bounded implementation. Query order preserved, each row sorted by ID.
pub fn inspect_neighbors(r: NeighborRequest) -> Result<NeighborReport, String> {
    if r.schema_version != 1
        || r.coordinate_space != "world"
        || r.unit != "meters"
        || r.revision.is_empty()
    {
        return Err("schema 1, world coordinates in meters, and nonempty revision required".into());
    }
    if r.backend == ComputeBackend::GpuWgpu {
        return inspect_neighbors_gpu(r)
            .map(|out| out.report)
            .map_err(|e| e.to_string());
    }
    if r.precision != PrecisionMode::F64 {
        return Err(
            "f32_rebased precision requires an available GPU backend; refusing silent precision change"
                .into(),
        );
    }
    if r.coordinate_frame_origin_m.iter().any(|x| !x.is_finite()) {
        return Err("coordinate_frame_origin_m must be finite".into());
    }
    if r.query_ids.is_empty() || r.query_ids.len() > 1000 || r.max_output_neighbors > 100_000 {
        return Err(
            "inline queries require 1..=1000 IDs and max_output_neighbors <= 100000".into(),
        );
    }
    let mut sorted = r.query_ids.clone();
    sorted.sort_unstable();
    if sorted.windows(2).any(|x| x[0] == x[1]) {
        return Err("duplicate query id".into());
    }
    let origin = r.coordinate_frame_origin_m;
    let index = NeighborIndex::with_origin(&r.particles, r.radius_m, origin)?;
    let mut rows = Vec::with_capacity(r.query_ids.len());
    let mut directed = 0usize;
    let mut scratch = Vec::new();
    for id in r.query_ids {
        index.query_id(id, &mut scratch)?;
        directed = directed
            .checked_add(scratch.len())
            .filter(|&n| n <= r.max_output_neighbors as usize)
            .ok_or("inline neighbor output budget exceeded")?;
        rows.push(NeighborRow {
            source_id: id,
            neighbor_ids: scratch.clone(),
        });
    }
    Ok(NeighborReport {
        schema_version: 1,
        revision: r.revision,
        coordinate_space: r.coordinate_space,
        unit: r.unit,
        backend: ComputeBackend::Cpu,
        precision: PrecisionMode::F64,
        coordinate_frame_origin_m: origin,
        radius_m: r.radius_m,
        particle_count: index.particle_count(),
        occupied_cell_count: index.occupied_cell_count(),
        directed_neighbors: directed,
        rows,
    })
}
