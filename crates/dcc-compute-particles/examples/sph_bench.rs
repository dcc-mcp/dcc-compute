//! Synthetic WCSPH end-to-end step benchmark (never DCC host timing).
//! Usage: sph_bench stream|csr <1000|10000> [steps] [baseline|continuity]
use dcc_compute_particles::{
    sph::{DensityEstimationMode, DomainBounds, NeighborStorageMode, SphParams, SphState},
    Particle,
};
use std::{env, time::Instant};

#[derive(Default)]
struct Mem {
    peak_private: usize,
    peak_rss: usize,
    available: bool,
}

#[cfg(windows)]
fn memory() -> Mem {
    use std::mem::size_of;
    #[repr(C)]
    #[derive(Default)]
    struct Counts {
        cb: u32,
        page_fault: u32,
        peak_ws: usize,
        ws: usize,
        peak_paged: usize,
        paged: usize,
        peak_nonpaged: usize,
        nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
        private: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counts: *mut Counts,
            size: u32,
        ) -> i32;
    }
    let mut m = Counts {
        cb: size_of::<Counts>() as u32,
        ..Default::default()
    };
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut m, size_of::<Counts>() as u32) } == 0
    {
        return Mem::default();
    }
    Mem {
        peak_private: m.peak_pagefile,
        peak_rss: m.peak_ws,
        available: true,
    }
}

#[cfg(not(windows))]
fn memory() -> Mem {
    Mem::default()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3 || !matches!(args[1].as_str(), "stream" | "csr") {
        return Err("usage: sph_bench stream|csr <1000|10000> [steps]".into());
    }
    let mode = match args[1].as_str() {
        "stream" => NeighborStorageMode::Stream,
        "csr" => NeighborStorageMode::Csr,
        _ => unreachable!(),
    };
    let n: usize = args[2].parse()?;
    let steps: usize = args.get(3).map_or(Ok(10), |s| s.parse())?;
    if steps < 1 {
        return Err("steps must be >= 1".into());
    }
    let density_mode_str = args.get(4).map(String::as_str).unwrap_or("baseline");
    let density_mode = match density_mode_str {
        "baseline" => DensityEstimationMode::Baseline,
        "continuity" => DensityEstimationMode::Continuity,
        _ => return Err("supported density modes: baseline, continuity".into()),
    };
    let shape = match n {
        1000 => [10, 10, 10],
        10000 => [20, 20, 25],
        _ => return Err("supported sizes: 1000, 10000".into()),
    };
    let spacing = 0.05;
    let mut particles = Vec::with_capacity(n);
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            for z in 0..shape[2] {
                let id = (particles.len() as u32) * 3 + 7;
                particles.push(Particle {
                    id,
                    position_m: [
                        (x as f64 + 0.5) * spacing,
                        (y as f64 + 0.5) * spacing,
                        (z as f64 + 0.5) * spacing,
                    ],
                });
            }
        }
    }
    let velocities = vec![[0.0; 3]; n];
    let rho0 = 1000.0;
    let params = SphParams {
        smoothing_length_m: 1.2 * spacing,
        rest_density_kg_m3: rho0,
        particle_mass_kg: rho0 * spacing * spacing * spacing,
        eos_stiffness_pa: 1000.0,
        eos_gamma: 7.0,
        speed_of_sound_m_s: 20.0,
        viscosity_alpha: 0.1,
        gravity_m_s2: [0.0, -9.81, 0.0],
        dt_s: 0.001,
        wall_restitution: 0.2,
        max_directed_pairs: 2_000_000,
    };
    let bounds = DomainBounds {
        min_m: [0.0, 0.0, 0.0],
        max_m: [2.0, 2.0, 2.0],
    };

    let mut state = SphState::new(particles, velocities, &params)?.with_density_mode(density_mode);
    let mut timings = Vec::with_capacity(steps);
    let mut last = None;
    for _ in 0..steps {
        let t = Instant::now();
        let report = state.step(&params, Some(bounds), mode)?;
        timings.push(t.elapsed().as_secs_f64() * 1000.0);
        last = Some(report);
    }
    timings.sort_by(|a, b| a.total_cmp(b));
    let p50_ms = percentile(&timings, 0.50);
    let p95_ms = percentile(&timings, 0.95);
    let mem = memory();
    let r = last.unwrap();

    println!(
        "mode,density_mode,n,steps,step_p50_ms,step_p95_ms,occupied_cells,directed_neighbors,index_capacity_bytes,csr_capacity_bytes,density_rel_err_mean,density_rel_err_max,boundary_density_rel_err_max,max_penetration_m,all_finite,peak_private_bytes,peak_rss_bytes,mem_available"
    );
    println!(
        "{},{},{},{},{:.3},{:.3},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{},{},{},{}",
        args[1],
        density_mode_str,
        r.active_particles,
        steps,
        p50_ms,
        p95_ms,
        r.occupied_cells,
        r.directed_neighbors,
        r.index_capacity_bytes,
        r.csr_capacity_bytes,
        r.density_rel_error_mean,
        r.density_rel_error_max,
        r.boundary_density_rel_error_max,
        r.max_boundary_penetration_m,
        r.all_finite,
        mem.peak_private,
        mem.peak_rss,
        mem.available
    );
    Ok(())
}
