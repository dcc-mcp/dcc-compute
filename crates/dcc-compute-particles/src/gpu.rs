//! Optional portable GPU neighbor-index backend (`gpu-wgpu` feature).
//!
//! Default builds remain zero-GPU-dependency. When GPU execution is requested
//! without the feature or without a usable adapter, calls fail closed with
//! [`GpuBackendError::Unavailable`] rather than silently falling back to CPU.

use crate::{ComputeBackend, NeighborReport, NeighborRequest, PrecisionMode};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Discovered GPU backend capability and device limits.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuCapability {
    pub feature_enabled: bool,
    pub available: bool,
    pub adapter_name: Option<String>,
    pub backend: Option<String>,
    pub device_type: Option<String>,
    pub driver: Option<String>,
    pub driver_info: Option<String>,
    pub max_storage_buffer_binding_size: u32,
    pub max_buffer_size: u64,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub unavailable_reason: Option<String>,
}

impl GpuCapability {
    pub(crate) fn unavailable(feature_enabled: bool, reason: impl Into<String>) -> Self {
        Self {
            feature_enabled,
            available: false,
            adapter_name: None,
            backend: None,
            device_type: None,
            driver: None,
            driver_info: None,
            max_storage_buffer_binding_size: 0,
            max_buffer_size: 0,
            max_compute_workgroup_size_x: 0,
            max_compute_invocations_per_workgroup: 0,
            max_compute_workgroups_per_dimension: 0,
            unavailable_reason: Some(reason.into()),
        }
    }
}

/// Structured error distinguishing unavailable hardware/features from input or budget failures.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum GpuBackendError {
    Unavailable {
        reason: String,
        capability: Box<GpuCapability>,
    },
    InvalidInput(String),
    PrecisionUnsupported(String),
    BudgetExceeded(String),
    ExecutionFailed(String),
}

impl fmt::Display for GpuBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { reason, .. } => {
                write!(
                    f,
                    "gpu_wgpu backend is unavailable: {reason}; refusing silent CPU fallback"
                )
            }
            Self::InvalidInput(msg) => write!(f, "{msg}"),
            Self::PrecisionUnsupported(msg) => write!(f, "{msg}"),
            Self::BudgetExceeded(msg) => write!(f, "{msg}"),
            Self::ExecutionFailed(msg) => write!(f, "gpu_wgpu execution failed: {msg}"),
        }
    }
}

impl std::error::Error for GpuBackendError {}

/// Explicit precision, origin, timing, memory, and device evidence for a GPU neighbor query.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GpuNeighborReceipt {
    pub schema_version: u32,
    pub revision: String,
    pub coordinate_space: String,
    pub unit: String,
    pub requested_backend: ComputeBackend,
    pub actual_backend: ComputeBackend,
    pub precision_mode: PrecisionMode,
    pub coordinate_frame_origin_m: [f64; 3],
    pub radius_m: f64,
    pub cell_width_m: f64,
    pub max_rebase_quantization_error_m: f64,
    pub particle_count: usize,
    pub query_count: usize,
    pub occupied_cell_count: usize,
    pub directed_neighbors: usize,
    pub upload_ms: f64,
    pub dispatch_ms: f64,
    pub readback_ms: f64,
    pub end_to_end_ms: f64,
    pub host_staging_bytes: usize,
    pub device_buffer_bytes: u64,
    pub capability: GpuCapability,
}

/// GPU neighbor report paired with its execution and precision receipt.
#[derive(Debug, Serialize)]
pub struct GpuNeighborReport {
    pub report: NeighborReport,
    pub receipt: GpuNeighborReceipt,
}

#[cfg(not(feature = "gpu-wgpu"))]
pub fn probe_gpu_capability() -> GpuCapability {
    GpuCapability::unavailable(false, "built without gpu-wgpu feature")
}

#[cfg(not(feature = "gpu-wgpu"))]
pub fn inspect_neighbors_gpu(_req: NeighborRequest) -> Result<GpuNeighborReport, GpuBackendError> {
    let capability = probe_gpu_capability();
    Err(GpuBackendError::Unavailable {
        reason: "built without gpu-wgpu feature".into(),
        capability: Box::new(capability),
    })
}

#[cfg(feature = "gpu-wgpu")]
mod wgpu_backend {
    use super::*;
    use crate::{cell_of, rebase, NeighborRow};
    use bytemuck::{Pod, Zeroable};
    use std::mem::size_of;
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::Instant;

    const SHADER_SOURCE: &str = include_str!("neighbor_index.wgsl");
    const WORKGROUP_SIZE: u32 = 64;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuParams {
        radius_m: f32,
        cell_count: u32,
        query_count: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuParticle {
        x: f32,
        y: f32,
        z: f32,
        id: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuCell {
        cx: i32,
        cy: i32,
        cz: i32,
        start: u32,
        end: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct GpuQuery {
        particle_idx: u32,
        cx: i32,
        cy: i32,
        cz: i32,
    }

    fn request_adapter() -> Option<wgpu::Adapter> {
        let instance = wgpu::Instance::default();
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
    }

    fn capability_from_adapter(adapter: &wgpu::Adapter) -> GpuCapability {
        let info = adapter.get_info();
        let limits = adapter.limits();
        GpuCapability {
            feature_enabled: true,
            available: true,
            adapter_name: Some(info.name),
            backend: Some(format!("{:?}", info.backend)),
            device_type: Some(format!("{:?}", info.device_type)),
            driver: (!info.driver.is_empty()).then_some(info.driver),
            driver_info: (!info.driver_info.is_empty()).then_some(info.driver_info),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            unavailable_reason: None,
        }
    }

    pub fn probe_gpu_capability() -> GpuCapability {
        match request_adapter() {
            Some(adapter) => capability_from_adapter(&adapter),
            None => GpuCapability::unavailable(true, "no compatible wgpu adapter found"),
        }
    }

    fn take_device_error(first_error: &Arc<Mutex<Option<String>>>) -> Result<(), GpuBackendError> {
        let maybe_err = first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(msg) = maybe_err {
            return Err(GpuBackendError::ExecutionFailed(msg));
        }
        Ok(())
    }

    fn create_initialized_buffer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        usage: wgpu::BufferUsages,
        contents: &[u8],
        first_error: &Arc<Mutex<Option<String>>>,
    ) -> Result<wgpu::Buffer, GpuBackendError> {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: contents.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        take_device_error(first_error)?;
        queue.write_buffer(&buf, 0, contents);
        take_device_error(first_error)?;
        Ok(buf)
    }

    fn readback_u32_vec(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &wgpu::Buffer,
        count: usize,
        first_error: &Arc<Mutex<Option<String>>>,
    ) -> Result<Vec<u32>, GpuBackendError> {
        let byte_len = (count * size_of::<u32>()) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neighbor-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        take_device_error(first_error)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("neighbor-copy"),
        });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        take_device_error(first_error)?;
        match rx.recv() {
            Ok(Ok(())) => {
                let data = slice.get_mapped_range();
                let out: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
                drop(data);
                staging.unmap();
                Ok(out)
            }
            Ok(Err(e)) => Err(GpuBackendError::ExecutionFailed(format!(
                "buffer map failed: {e}"
            ))),
            Err(e) => Err(GpuBackendError::ExecutionFailed(format!(
                "buffer map channel closed: {e}"
            ))),
        }
    }

    fn check_buffer_limit(
        label: &str,
        bytes: u64,
        limits: &wgpu::Limits,
    ) -> Result<(), GpuBackendError> {
        if bytes > limits.max_storage_buffer_binding_size as u64 || bytes > limits.max_buffer_size {
            return Err(GpuBackendError::BudgetExceeded(format!(
                "{label} buffer ({bytes} bytes) exceeds device limit"
            )));
        }
        Ok(())
    }

    pub fn inspect_neighbors_gpu(
        req: NeighborRequest,
    ) -> Result<GpuNeighborReport, GpuBackendError> {
        let total_start = Instant::now();

        if req.schema_version != 1
            || req.coordinate_space != "world"
            || req.unit != "meters"
            || req.revision.is_empty()
        {
            return Err(GpuBackendError::InvalidInput(
                "schema 1, world coordinates in meters, and nonempty revision required".into(),
            ));
        }
        if req.precision != PrecisionMode::F32Rebased {
            return Err(GpuBackendError::PrecisionUnsupported(
                "gpu_wgpu neighbor kernel supports f32_rebased precision only; refusing silent precision downgrade"
                    .into(),
            ));
        }
        if req.coordinate_frame_origin_m.iter().any(|x| !x.is_finite()) {
            return Err(GpuBackendError::InvalidInput(
                "coordinate_frame_origin_m must be finite".into(),
            ));
        }
        if req.query_ids.is_empty()
            || req.query_ids.len() > 1000
            || req.max_output_neighbors > 100_000
        {
            return Err(GpuBackendError::InvalidInput(
                "inline queries require 1..=1000 IDs and max_output_neighbors <= 100000".into(),
            ));
        }
        if req.particles.is_empty() || req.particles.len() > u32::MAX as usize {
            return Err(GpuBackendError::InvalidInput(
                "particle count must be in 1..=u32::MAX".into(),
            ));
        }
        if !req.radius_m.is_finite()
            || req.radius_m <= 0.0
            || !req.radius_m.powi(2).is_finite()
            || req.radius_m.powi(2) == 0.0
        {
            return Err(GpuBackendError::InvalidInput(
                "radius_m must be positive, finite and have a representable square".into(),
            ));
        }
        let radius_f32 = req.radius_m as f32;
        if !radius_f32.is_finite() || radius_f32 <= 0.0 || (radius_f32 * radius_f32) == 0.0 {
            return Err(GpuBackendError::InvalidInput(
                "radius_m must be representable as a positive finite f32 with a nonzero square"
                    .into(),
            ));
        }
        let mut sorted_q = req.query_ids.clone();
        sorted_q.sort_unstable();
        if sorted_q.windows(2).any(|w| w[0] == w[1]) {
            return Err(GpuBackendError::InvalidInput("duplicate query id".into()));
        }

        let origin = req.coordinate_frame_origin_m;
        let width_m = req.radius_m * 1.000001;
        let mut gpu_particles = Vec::with_capacity(req.particles.len());
        let mut entries = Vec::with_capacity(req.particles.len());
        let mut by_id = Vec::with_capacity(req.particles.len());
        let mut coords = Vec::with_capacity(req.particles.len());
        let mut max_rebase_err = 0.0f64;

        for (i, p) in req.particles.iter().enumerate() {
            if p.position_m.iter().any(|x| !x.is_finite()) {
                return Err(GpuBackendError::InvalidInput(
                    "particle positions must be finite and within +/-2^30 cell widths".into(),
                ));
            }
            let local = rebase(p.position_m, origin);
            if local.iter().any(|x| !x.is_finite()) {
                return Err(GpuBackendError::InvalidInput(
                    "rebased particle positions must be finite".into(),
                ));
            }
            if local
                .iter()
                .any(|x| (x / width_m).abs() > (1u64 << 30) as f64)
            {
                return Err(GpuBackendError::InvalidInput(
                    "particle positions must be finite and within +/-2^30 cell widths".into(),
                ));
            }
            let lf32 = local.map(|v| v as f32);
            if lf32.iter().any(|v| !v.is_finite()) {
                return Err(GpuBackendError::InvalidInput(
                    "rebased particle positions overflow f32".into(),
                ));
            }
            for axis in 0..3 {
                let err = (lf32[axis] as f64 - local[axis]).abs();
                if err > max_rebase_err {
                    max_rebase_err = err;
                }
            }
            let coord = cell_of(local, width_m);
            coords.push(coord);
            entries.push((coord, i as u32));
            by_id.push((p.id, i as u32));
            gpu_particles.push(GpuParticle {
                x: lf32[0],
                y: lf32[1],
                z: lf32[2],
                id: p.id,
            });
        }

        by_id.sort_unstable();
        if by_id.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(GpuBackendError::InvalidInput(
                "duplicate particle id".into(),
            ));
        }

        let mut gpu_queries = Vec::with_capacity(req.query_ids.len());
        for &qid in &req.query_ids {
            let pos = by_id
                .binary_search_by_key(&qid, |entry| entry.0)
                .map_err(|_| {
                    GpuBackendError::InvalidInput("unknown original particle id".into())
                })?;
            let idx = by_id[pos].1;
            let coord = coords[idx as usize];
            gpu_queries.push(GpuQuery {
                particle_idx: idx,
                cx: coord[0],
                cy: coord[1],
                cz: coord[2],
            });
        }

        entries.sort_unstable();
        let mut gpu_cells: Vec<GpuCell> = Vec::new();
        let mut order = Vec::with_capacity(req.particles.len());
        for (coord, i) in entries {
            if let Some(last) = gpu_cells.last_mut() {
                if [last.cx, last.cy, last.cz] == coord {
                    order.push(i);
                    last.end = order.len() as u32;
                    continue;
                }
            }
            let start = order.len() as u32;
            order.push(i);
            gpu_cells.push(GpuCell {
                cx: coord[0],
                cy: coord[1],
                cz: coord[2],
                start,
                end: order.len() as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
        }

        let adapter = request_adapter().ok_or_else(|| {
            let capability = GpuCapability::unavailable(true, "no compatible wgpu adapter found");
            GpuBackendError::Unavailable {
                reason: "no compatible wgpu adapter found".into(),
                capability: Box::new(capability),
            }
        })?;
        let capability = capability_from_adapter(&adapter);
        let limits = adapter.limits();

        let particles_bytes = (gpu_particles.len() * size_of::<GpuParticle>()) as u64;
        let cells_bytes = (gpu_cells.len() * size_of::<GpuCell>()) as u64;
        let order_bytes = (order.len() * size_of::<u32>()) as u64;
        let queries_bytes = (gpu_queries.len() * size_of::<GpuQuery>()) as u64;
        let counts_bytes = (gpu_queries.len() * size_of::<u32>()) as u64;
        let offsets_bytes = ((gpu_queries.len() + 1) * size_of::<u32>()) as u64;

        check_buffer_limit("particles", particles_bytes, &limits)?;
        check_buffer_limit("cells", cells_bytes, &limits)?;
        check_buffer_limit("order", order_bytes, &limits)?;
        check_buffer_limit("queries", queries_bytes, &limits)?;
        check_buffer_limit("counts", counts_bytes, &limits)?;
        check_buffer_limit("offsets", offsets_bytes, &limits)?;

        let workgroups = (gpu_queries.len() as u32).div_ceil(WORKGROUP_SIZE);
        if workgroups > limits.max_compute_workgroups_per_dimension {
            return Err(GpuBackendError::BudgetExceeded(format!(
                "dispatch workgroups ({workgroups}) exceed device limit ({})",
                limits.max_compute_workgroups_per_dimension
            )));
        }
        const REQUIRED_STORAGE_BUFFERS: u32 = 7;
        if limits.max_storage_buffers_per_shader_stage < REQUIRED_STORAGE_BUFFERS {
            return Err(GpuBackendError::BudgetExceeded(format!(
                "device supports {} storage buffers per shader stage; {REQUIRED_STORAGE_BUFFERS} required",
                limits.max_storage_buffers_per_shader_stage
            )));
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("dcc-compute-particles-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| GpuBackendError::ExecutionFailed(format!("request_device failed: {e}")))?;

        let first_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let err_sink = Arc::clone(&first_error);
        device.on_uncaptured_error(Box::new(move |err| {
            let mut slot = err_sink.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(err.to_string());
            }
        }));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neighbor-index-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neighbor-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("neighbor-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let count_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("neighbor-count-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("count_neighbors"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let write_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("neighbor-write-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("write_neighbors"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        take_device_error(&first_error)?;

        let upload_start = Instant::now();
        let params = GpuParams {
            radius_m: radius_f32,
            cell_count: gpu_cells.len() as u32,
            query_count: gpu_queries.len() as u32,
            _pad: 0,
        };
        let params_buf = create_initialized_buffer(
            &device,
            &queue,
            "neighbor-params",
            wgpu::BufferUsages::UNIFORM,
            bytemuck::bytes_of(&params),
            &first_error,
        )?;
        let particles_buf = create_initialized_buffer(
            &device,
            &queue,
            "neighbor-particles",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&gpu_particles),
            &first_error,
        )?;
        let cells_buf = create_initialized_buffer(
            &device,
            &queue,
            "neighbor-cells",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&gpu_cells),
            &first_error,
        )?;
        let order_buf = create_initialized_buffer(
            &device,
            &queue,
            "neighbor-order",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&order),
            &first_error,
        )?;
        let queries_buf = create_initialized_buffer(
            &device,
            &queue,
            "neighbor-queries",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&gpu_queries),
            &first_error,
        )?;
        let counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neighbor-counts"),
            size: counts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        take_device_error(&first_error)?;
        let init_offsets = vec![0u32; gpu_queries.len() + 1];
        let offsets_buf = create_initialized_buffer(
            &device,
            &queue,
            "neighbor-offsets",
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&init_offsets),
            &first_error,
        )?;
        let placeholder_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("neighbor-out-placeholder"),
            size: size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        take_device_error(&first_error)?;
        let count_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("neighbor-count-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cells_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: order_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: queries_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: offsets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: placeholder_out_buf.as_entire_binding(),
                },
            ],
        });
        let mut upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;

        let dispatch_start = Instant::now();
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("neighbor-count-encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("neighbor-count-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&count_pipeline);
                pass.set_bind_group(0, &count_bg, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::Maintain::Wait);
            take_device_error(&first_error)?;
        }
        let mut dispatch_ms = dispatch_start.elapsed().as_secs_f64() * 1000.0;

        let read_start = Instant::now();
        let counts = readback_u32_vec(
            &device,
            &queue,
            &counts_buf,
            gpu_queries.len(),
            &first_error,
        )?;
        let mut readback_ms = read_start.elapsed().as_secs_f64() * 1000.0;

        let mut offsets = Vec::with_capacity(gpu_queries.len() + 1);
        let mut total_neighbors = 0u32;
        offsets.push(0u32);
        for &c in &counts {
            total_neighbors = total_neighbors
                .checked_add(c)
                .filter(|&n| n <= req.max_output_neighbors)
                .ok_or_else(|| {
                    GpuBackendError::BudgetExceeded("inline neighbor output budget exceeded".into())
                })?;
            offsets.push(total_neighbors);
        }

        let mut device_buffer_bytes = size_of::<GpuParams>() as u64
            + particles_bytes
            + cells_bytes
            + order_bytes
            + queries_bytes
            + counts_bytes
            + offsets_bytes;
        let mut host_staging_bytes = gpu_particles.len() * size_of::<GpuParticle>()
            + gpu_cells.len() * size_of::<GpuCell>()
            + order.len() * size_of::<u32>()
            + gpu_queries.len() * size_of::<GpuQuery>()
            + offsets.len() * size_of::<u32>()
            + counts.len() * size_of::<u32>();

        let out_ids = if total_neighbors == 0 {
            device_buffer_bytes += size_of::<u32>() as u64;
            Vec::new()
        } else {
            let out_bytes = (total_neighbors as usize * size_of::<u32>()) as u64;
            check_buffer_limit("out_ids", out_bytes, &limits)?;
            device_buffer_bytes += out_bytes;
            host_staging_bytes += out_bytes as usize;

            let up2 = Instant::now();
            queue.write_buffer(&offsets_buf, 0, bytemuck::cast_slice(&offsets));
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("neighbor-out-ids"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            take_device_error(&first_error)?;
            let write_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("neighbor-write-bg"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: particles_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cells_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: order_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: queries_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: counts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: offsets_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            upload_ms += up2.elapsed().as_secs_f64() * 1000.0;

            let disp2 = Instant::now();
            {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("neighbor-write-encoder"),
                });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("neighbor-write-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&write_pipeline);
                    pass.set_bind_group(0, &write_bg, &[]);
                    pass.dispatch_workgroups(workgroups, 1, 1);
                }
                queue.submit(Some(encoder.finish()));
                device.poll(wgpu::Maintain::Wait);
                take_device_error(&first_error)?;
            }
            dispatch_ms += disp2.elapsed().as_secs_f64() * 1000.0;

            let rd2 = Instant::now();
            let ids = readback_u32_vec(
                &device,
                &queue,
                &out_buf,
                total_neighbors as usize,
                &first_error,
            )?;
            readback_ms += rd2.elapsed().as_secs_f64() * 1000.0;
            ids
        };

        let mut rows = Vec::with_capacity(req.query_ids.len());
        for (qi, &source_id) in req.query_ids.iter().enumerate() {
            let start = offsets[qi] as usize;
            let end = offsets[qi + 1] as usize;
            let mut neighbor_ids = out_ids[start..end].to_vec();
            neighbor_ids.sort_unstable();
            rows.push(NeighborRow {
                source_id,
                neighbor_ids,
            });
        }

        let end_to_end_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let report = NeighborReport {
            schema_version: 1,
            revision: req.revision.clone(),
            coordinate_space: req.coordinate_space.clone(),
            unit: req.unit.clone(),
            backend: ComputeBackend::GpuWgpu,
            precision: PrecisionMode::F32Rebased,
            coordinate_frame_origin_m: origin,
            radius_m: req.radius_m,
            particle_count: req.particles.len(),
            occupied_cell_count: gpu_cells.len(),
            directed_neighbors: total_neighbors as usize,
            rows,
        };
        let receipt = GpuNeighborReceipt {
            schema_version: 1,
            revision: req.revision,
            coordinate_space: req.coordinate_space,
            unit: req.unit,
            requested_backend: req.backend,
            actual_backend: ComputeBackend::GpuWgpu,
            precision_mode: PrecisionMode::F32Rebased,
            coordinate_frame_origin_m: origin,
            radius_m: req.radius_m,
            cell_width_m: width_m,
            max_rebase_quantization_error_m: max_rebase_err,
            particle_count: req.particles.len(),
            query_count: req.query_ids.len(),
            occupied_cell_count: gpu_cells.len(),
            directed_neighbors: total_neighbors as usize,
            upload_ms,
            dispatch_ms,
            readback_ms,
            end_to_end_ms,
            host_staging_bytes,
            device_buffer_bytes,
            capability,
        };
        Ok(GpuNeighborReport { report, receipt })
    }
}

#[cfg(feature = "gpu-wgpu")]
pub use wgpu_backend::{inspect_neighbors_gpu, probe_gpu_capability};
