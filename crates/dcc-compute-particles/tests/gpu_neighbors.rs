use dcc_compute_particles::{
    inspect_neighbors, inspect_neighbors_gpu, probe_gpu_capability, ComputeBackend,
    GpuBackendError, NeighborRequest, Particle, PrecisionMode,
};

fn p(id: u32, x: f64, y: f64, z: f64) -> Particle {
    Particle {
        id,
        position_m: [x, y, z],
    }
}

#[cfg(feature = "gpu-wgpu")]
fn brute_f64(points: &[Particle], i: usize, r: f64) -> Vec<u32> {
    let a = points[i].position_m;
    let mut row = Vec::new();
    for (j, q) in points.iter().enumerate() {
        if i == j {
            continue;
        }
        let d = [
            (a[0] - q.position_m[0]) / r,
            (a[1] - q.position_m[1]) / r,
            (a[2] - q.position_m[2]) / r,
        ];
        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= 1.0 {
            row.push(q.id);
        }
    }
    row.sort_unstable();
    row
}

fn base_req(
    particles: Vec<Particle>,
    query_ids: Vec<u32>,
    radius_m: f64,
    origin: [f64; 3],
    max_output_neighbors: u32,
) -> NeighborRequest {
    NeighborRequest {
        schema_version: 1,
        coordinate_space: "world".into(),
        unit: "meters".into(),
        revision: "gpu-neighbor-test".into(),
        radius_m,
        particles,
        query_ids,
        max_output_neighbors,
        backend: ComputeBackend::GpuWgpu,
        precision: PrecisionMode::F32Rebased,
        coordinate_frame_origin_m: origin,
    }
}

#[cfg(not(feature = "gpu-wgpu"))]
#[test]
fn without_gpu_feature_reports_unavailable_distinct_from_success() {
    let cap = probe_gpu_capability();
    assert!(!cap.feature_enabled);
    assert!(!cap.available);
    assert!(cap
        .unavailable_reason
        .as_deref()
        .is_some_and(|s| s.contains("gpu-wgpu")));

    let req = base_req(vec![p(1, 0.0, 0.0, 0.0)], vec![1], 1.0, [0.0; 3], 10);
    let err = inspect_neighbors_gpu(req).unwrap_err();
    match err {
        GpuBackendError::Unavailable { capability, reason } => {
            assert!(!capability.available);
            assert!(!reason.is_empty());
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }

    let req = base_req(vec![p(1, 0.0, 0.0, 0.0)], vec![1], 1.0, [0.0; 3], 10);
    let msg = inspect_neighbors(req).unwrap_err();
    assert!(msg.contains("refusing silent CPU fallback"), "{msg}");
}

#[cfg(feature = "gpu-wgpu")]
mod gpu_enabled {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct BoundaryFixture {
        radius_m: f64,
        cases: Vec<BoundaryCase>,
    }

    #[derive(Deserialize)]
    struct BoundaryCase {
        name: String,
        coordinate_frame_origin_m: [f64; 3],
        pairs: Vec<BoundaryPair>,
    }

    #[derive(Deserialize)]
    struct BoundaryPair {
        a: Particle,
        b: Particle,
    }

    fn require_capability() -> Option<dcc_compute_particles::GpuCapability> {
        let cap = probe_gpu_capability();
        assert!(cap.feature_enabled);
        if !cap.available {
            eprintln!(
                "GPU_UNAVAILABLE: {}",
                cap.unavailable_reason.as_deref().unwrap_or("unknown")
            );
            return None;
        }
        Some(cap)
    }

    #[test]
    fn gpu_validation_precision_and_budget_negatives() {
        // Empty particles.
        let err = inspect_neighbors_gpu(base_req(vec![], vec![1], 1.0, [0.0; 3], 10)).unwrap_err();
        assert!(matches!(err, GpuBackendError::InvalidInput(_)), "{err:?}");

        // Empty queries.
        let err = inspect_neighbors_gpu(base_req(
            vec![p(1, 0.0, 0.0, 0.0)],
            vec![],
            1.0,
            [0.0; 3],
            10,
        ))
        .unwrap_err();
        assert!(matches!(err, GpuBackendError::InvalidInput(_)), "{err:?}");

        // Duplicate particle IDs.
        let err = inspect_neighbors_gpu(base_req(
            vec![p(7, 0.0, 0.0, 0.0), p(7, 0.5, 0.0, 0.0)],
            vec![7],
            1.0,
            [0.0; 3],
            10,
        ))
        .unwrap_err();
        assert!(matches!(err, GpuBackendError::InvalidInput(_)), "{err:?}");

        // Non-finite origin and overflowing rebase.
        let err = inspect_neighbors_gpu(base_req(
            vec![p(1, 0.0, 0.0, 0.0)],
            vec![1],
            1.0,
            [f64::NAN, 0.0, 0.0],
            10,
        ))
        .unwrap_err();
        assert!(matches!(err, GpuBackendError::InvalidInput(_)), "{err:?}");

        let err = inspect_neighbors_gpu(base_req(
            vec![p(1, 1e308, 0.0, 0.0)],
            vec![1],
            1.0,
            [-1e308, 0.0, 0.0],
            10,
        ))
        .unwrap_err();
        assert!(matches!(err, GpuBackendError::InvalidInput(_)), "{err:?}");

        // Requesting f64 on GPU fails closed instead of downgrading silently.
        let mut f64_req = base_req(vec![p(1, 0.0, 0.0, 0.0)], vec![1], 1.0, [0.0; 3], 10);
        f64_req.precision = PrecisionMode::F64;
        let err = inspect_neighbors_gpu(f64_req).unwrap_err();
        assert!(
            matches!(err, GpuBackendError::PrecisionUnsupported(_)),
            "{err:?}"
        );

        let Some(_cap) = require_capability() else {
            return;
        };

        // Coincident overlapping particles: 2 directed pairs; budget 1 must fail closed without truncation.
        let err = inspect_neighbors_gpu(base_req(
            vec![p(42, 0.0, 0.0, 0.0), p(9, 0.0, 0.0, 0.0)],
            vec![42, 9],
            1.0,
            [0.0; 3],
            1,
        ))
        .unwrap_err();
        assert!(matches!(err, GpuBackendError::BudgetExceeded(_)), "{err:?}");
    }

    #[test]
    fn gpu_matches_cpu_and_f64_oracle_on_jittered_overlap_and_sparse() {
        let Some(_cap) = require_capability() else {
            return;
        };

        // Deterministic jittered 8x8x8 dyadic-friendly grid + overlapping distinct IDs + sparse outlier.
        let mut seed = 0xabcdef98u64;
        let mut jitter = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 48) as i32 - 32768) as f64) / 65536.0 * 0.25
        };
        let mut particles = Vec::new();
        for x in -4..4 {
            for y in -4..4 {
                for z in -4..4 {
                    particles.push(p(
                        10_000 - (particles.len() as u32) * 11,
                        x as f64 + jitter(),
                        y as f64 + jitter(),
                        z as f64 + jitter(),
                    ));
                }
            }
        }
        // Coincident distinct IDs at origin and isolated far particle.
        particles.push(p(50_001, 0.0, 0.0, 0.0));
        particles.push(p(50_002, 0.0, 0.0, 0.0));
        particles.push(p(99_999, 1_000.0, -1_000.0, 2.0));
        particles.reverse();

        let query_ids: Vec<u32> = particles.iter().map(|pt| pt.id).collect();
        let radius_m = 1.75;

        let gpu_out = inspect_neighbors_gpu(base_req(
            particles.clone(),
            query_ids.clone(),
            radius_m,
            [0.0; 3],
            100_000,
        ))
        .unwrap();

        let cpu_out = inspect_neighbors(NeighborRequest {
            schema_version: 1,
            coordinate_space: "world".into(),
            unit: "meters".into(),
            revision: "gpu-neighbor-test".into(),
            radius_m,
            particles: particles.clone(),
            query_ids: query_ids.clone(),
            max_output_neighbors: 100_000,
            backend: ComputeBackend::Cpu,
            precision: PrecisionMode::F64,
            coordinate_frame_origin_m: [0.0; 3],
        })
        .unwrap();

        assert_eq!(gpu_out.report.backend, ComputeBackend::GpuWgpu);
        assert_eq!(gpu_out.report.precision, PrecisionMode::F32Rebased);
        assert_eq!(
            gpu_out.report.directed_neighbors,
            cpu_out.directed_neighbors
        );
        assert_eq!(gpu_out.receipt.actual_backend, ComputeBackend::GpuWgpu);
        assert!(gpu_out.receipt.end_to_end_ms >= 0.0);
        assert!(gpu_out.receipt.device_buffer_bytes > 0);
        assert!(gpu_out.receipt.host_staging_bytes > 0);
        assert!(gpu_out.receipt.capability.adapter_name.is_some());

        for (i, gpu_row) in gpu_out.report.rows.iter().enumerate() {
            assert_eq!(gpu_row.source_id, particles[i].id);
            assert_eq!(gpu_row.neighbor_ids, cpu_out.rows[i].neighbor_ids);
            assert_eq!(gpu_row.neighbor_ids, brute_f64(&particles, i, radius_m));
        }

        // Empty-neighbor query on isolated particle hits zero-output path cleanly.
        let empty_out =
            inspect_neighbors_gpu(base_req(particles, vec![99_999], radius_m, [0.0; 3], 0))
                .unwrap();
        assert_eq!(empty_out.report.directed_neighbors, 0);
        assert!(empty_out.report.rows[0].neighbor_ids.is_empty());

        eprintln!(
            "GPU_BENCHMARK={}",
            serde_json::json!({
                "adapter": gpu_out.receipt.capability.adapter_name,
                "backend": gpu_out.receipt.capability.backend,
                "device_type": gpu_out.receipt.capability.device_type,
                "particles": gpu_out.receipt.particle_count,
                "queries": gpu_out.receipt.query_count,
                "directed_neighbors": gpu_out.receipt.directed_neighbors,
                "upload_ms": gpu_out.receipt.upload_ms,
                "dispatch_ms": gpu_out.receipt.dispatch_ms,
                "readback_ms": gpu_out.receipt.readback_ms,
                "end_to_end_ms": gpu_out.receipt.end_to_end_ms,
                "host_staging_bytes": gpu_out.receipt.host_staging_bytes,
                "device_buffer_bytes": gpu_out.receipt.device_buffer_bytes,
                "max_rebase_quantization_error_m": gpu_out.receipt.max_rebase_quantization_error_m,
            })
        );
    }

    #[test]
    fn gpu_large_coord_fixture_rebased_matches_oracle_and_raw_origin_collapses() {
        let Some(_cap) = require_capability() else {
            return;
        };

        let fixture: BoundaryFixture =
            serde_json::from_str(include_str!("fixtures/large_coord_neighbor_boundary.json"))
                .unwrap();
        for case in &fixture.cases {
            let mut particles = Vec::with_capacity(case.pairs.len() * 2);
            for pair in &case.pairs {
                particles.push(pair.a);
                particles.push(pair.b);
            }
            let query_ids: Vec<u32> = particles.iter().map(|pt| pt.id).collect();

            // Rebased to local origin: exact match with f64 oracle and zero quantization error.
            let rebased_out = inspect_neighbors_gpu(base_req(
                particles.clone(),
                query_ids.clone(),
                fixture.radius_m,
                case.coordinate_frame_origin_m,
                100,
            ))
            .unwrap();
            assert_eq!(rebased_out.receipt.max_rebase_quantization_error_m, 0.0);
            for (i, row) in rebased_out.report.rows.iter().enumerate() {
                assert_eq!(
                    row.neighbor_ids,
                    brute_f64(&particles, i, fixture.radius_m),
                    "case={} id={}",
                    case.name,
                    row.source_id
                );
            }

            // Negative control: at X = 16384 m with origin = [0, 0, 0], raw f32 collapses all pairs to r.
            if case.name == "large_x16384" {
                let raw_out = inspect_neighbors_gpu(base_req(
                    particles,
                    query_ids,
                    fixture.radius_m,
                    [0.0; 3],
                    100,
                ))
                .unwrap();
                assert!(raw_out.receipt.max_rebase_quantization_error_m > 0.0);
                assert_eq!(raw_out.report.directed_neighbors, 6);
            }
        }
    }
}
