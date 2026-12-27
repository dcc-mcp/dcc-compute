//! Synthetic index-only benchmark. Optional CSV receipt, never solver or DCC timing.
use dcc_compute_particles::{NeighborIndex, Particle};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    mem::size_of,
    time::Instant,
};
const SEED: u64 = 0xa3129bcedefe32e1;
#[derive(Default)]
struct Mem {
    private: usize,
    peak_private: usize,
    peak_rss: usize,
    available: bool,
}
#[cfg(windows)]
fn memory() -> Mem {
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
        private: m.private,
        peak_private: m.peak_pagefile,
        peak_rss: m.peak_ws,
        available: true,
    }
}
#[cfg(not(windows))]
fn memory() -> Mem {
    Mem::default()
}
fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
fn jitter(s: &mut u64) -> f64 {
    ((rnd(s) >> 40) as f64 / (1u32 << 24) as f64 - 0.5) * 0.2
}
fn hash_row(row: &[u32], mut h: u64) -> u64 {
    h = (h ^ row.len() as u64).wrapping_mul(1099511628211);
    for &i in row {
        h = (h ^ i as u64).wrapping_mul(1099511628211);
    }
    h
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().collect();
    if a.len() != 4 || !matches!(a[1].as_str(), "csr" | "stream") {
        return Err("usage: neighbor_bench csr|stream 10000|100000|1000000 output.rows".into());
    }
    let mode = &a[1];
    let n: usize = a[2].parse()?;
    let shape = match n {
        10000 => [20, 20, 25],
        100000 => [40, 50, 50],
        1000000 => [100, 100, 100],
        _ => return Err("unsupported fixture size".into()),
    };
    let start = memory();
    let t = Instant::now();
    let mut points = Vec::with_capacity(n);
    let mut seed = SEED;
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            for z in 0..shape[2] {
                points.push(Particle {
                    id: (points.len() as u32) * 3 + 7,
                    position_m: [
                        x as f64 + 0.5 + jitter(&mut seed),
                        y as f64 + 0.5 + jitter(&mut seed),
                        z as f64 + 0.5 + jitter(&mut seed),
                    ],
                });
            }
        }
    }
    for i in (1..n).rev() {
        points.swap(i, (rnd(&mut seed) % (i as u64 + 1)) as usize);
    }
    let gen = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let idx = NeighborIndex::new(&points, 2.0)?;
    let index = t.elapsed().as_secs_f64();
    let after_index = memory();
    let t = Instant::now();
    let csr = if mode == "csr" {
        Some(idx.materialize_csr(100_000_000)?)
    } else {
        None
    };
    let adj = t.elapsed().as_secs_f64();
    let after_adj = memory();
    let mut scratch = Vec::with_capacity(64);
    let mut sweeps = [0.0; 3];
    let mut fingerprint = 0;
    let mut directed = 0;
    for (k, sweep) in sweeps.iter_mut().enumerate() {
        let t = Instant::now();
        let mut h = 14695981039346656037u64;
        let mut pairs = 0usize;
        for i in 0..n {
            let row = if let Some(ref csr) = csr {
                csr.row(i).unwrap()
            } else {
                idx.query_row(i, &mut scratch)?;
                &scratch
            };
            h = hash_row(row, h);
            pairs += row.len();
        }
        *sweep = t.elapsed().as_secs_f64();
        if k == 0 {
            fingerprint = h;
            directed = pairs;
        } else {
            assert_eq!(fingerprint, h);
            assert_eq!(directed, pairs);
        }
    }
    let after_sweeps = memory();
    let mut f = BufWriter::new(File::create(&a[3])?);
    let t = Instant::now();
    for i in 0..n {
        let row = if let Some(ref csr) = csr {
            csr.row(i).unwrap()
        } else {
            idx.query_row(i, &mut scratch)?;
            &scratch
        };
        f.write_all(&(row.len() as u32).to_le_bytes())?;
        for &j in row {
            f.write_all(&j.to_le_bytes())?;
        }
    }
    f.flush()?;
    let export = t.elapsed().as_secs_f64();
    let end = memory();
    if mode == "csr" {
        let mut pf = BufWriter::new(File::create(format!("{}.points", a[3]))?);
        for p in &points {
            pf.write_all(&p.id.to_le_bytes())?;
            for x in p.position_m {
                pf.write_all(&x.to_le_bytes())?;
            }
        }
        pf.flush()?;
    }
    println!("mode,n,seed,cell_count,directed_neighbors,fingerprint,particle_capacity_bytes,index_capacity_bytes,csr_capacity_bytes,gen_s,index_s,adj_s,sweep1_s,sweep2_s,sweep3_s,export_s,start_private,index_private,adj_private,sweep_private,peak_private_before_export,peak_rss_before_export,end_peak_private,end_peak_rss,memory_available");
    println!(
        "{},{},{:x},{},{},{:x},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        mode,
        n,
        SEED,
        idx.occupied_cell_count(),
        directed,
        fingerprint,
        points.capacity() * size_of::<Particle>(),
        idx.index_capacity_bytes(),
        csr.as_ref().map_or(0, |c| c.capacity_bytes()),
        gen,
        index,
        adj,
        sweeps[0],
        sweeps[1],
        sweeps[2],
        export,
        start.private,
        after_index.private,
        after_adj.private,
        after_sweeps.private,
        after_sweeps.peak_private,
        after_sweeps.peak_rss,
        end.peak_private,
        end.peak_rss,
        after_sweeps.available
    );
    Ok(())
}
