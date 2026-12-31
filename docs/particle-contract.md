# Particle neighbor contract (experimental)

The transported particle neighbor operation in `dcc-compute-particles` is a host-neutral fixed-position radius index. It is not a fluid solver, contact response, a mesh broad phase, a physical-force model, or a cache format. Caller selects/reads a scene and provides an immutable revision. No host access or writes occur.

The SDK accepts `Particle { id: u32, position_m: [f64;3] }`, a positive finite radius in metres, and a borrowed immutable slice. Original IDs must be unique; coincident distinct particles are valid neighbors. On the CPU reference path (`ComputeBackend::Cpu`, `PrecisionMode::F64`), Euclidean radius inclusion is closed (`<= radius`, evaluated in f64 normalized distance from the original positions); the source particle itself is excluded by row identity. Candidate cells are a compact sorted sparse uniform grid containing only occupied cells. Cell width is radius × 1.000001 (broad-phase only) so bits near a grid boundary do not alter the exact-distance inclusion rule in the supported coordinate range. Coordinates must be finite and no more than +/-2^30 cell widths from the local origin; translate a snapshot if necessary. No quantization, approximate search, periodic boundary or multi-radius inference is supported on the CPU path.

`NeighborIndex::query_row` uses input order; `query_id` uses original ID. Both reuse caller-owned `Vec<u32>` scratch, sorted original IDs, no persistent neighbor table. `materialize_csr(max_directed_pairs)` explicitly opts into a reusable directed CSR table, with row order matching input and original neighbor IDs; pair budget checked before the pair allocation, no partial result/truncation. Offsets and IDs are u32. Positions are borrowed, not duplicated; rebuild after any change. Arbitrarily sparse occupied cells are supported without a dense coordinate-domain allocation; query cost depends on cell occupancy, not just particle count.

CLI: `dcc-compute particles neighbors examples/particles/neighbor-query.json`.

MCP tool: `compute_particle_ops__inspect_neighbors`, inline snapshot only. Request schema 1 has `coordinate_space: "world"`, `unit: "meters"`, nonempty `revision`, `radius_m`, particles, explicit query IDs (1..1000), and `max_output_neighbors` (0..100000). Queries preserve requested order; each row sorts original IDs; unknown/duplicate IDs, invalid units or exhausted output budgets error with no partial report. The SDK's CSR and repeated on-demand queries are the bulk path; the bounded transport is not intended to ship million-particle JSON frames. `directed_neighbors` is the total across explicitly requested rows, not unique undirected pairs or physical contacts. No hidden host/default source is selected.

Tests: `cargo test --workspace --locked`; generated positive/negative fixtures cover original IDs, distinct coincident points, exact radius, distant sparse points, 3D jitter and input permutation, CSR vs on-demand rows, independent brute force, budget/invalid input refusal, and direct SDK/CLI/actual MCP stdio parity. Optional `cargo run --release --locked -p dcc-compute-particles --example neighbor_bench -- csr 100000 local.rows` or `stream` uses deterministic synthetic f64 points and emits a verification row file. These are index microbenchmarks only, not fluid simulation, rendering, or native DCC throughput. No published optimization claims are based on different backends/machines.

## Optional GPU neighbor index (`gpu-wgpu`)

The optional `gpu-wgpu` feature on `dcc-compute-particles` exposes `probe_gpu_capability()` and `inspect_neighbors_gpu(req)` backed by a single WGSL compute shader (`neighbor_index.wgsl`, count-then-fill passes). Default builds and `dcc-compute-cli` remain zero-GPU-dependency.

Unlike the CPU reference path, the GPU kernel requires `PrecisionMode::F32Rebased`: particle coordinates are subtracted from `coordinate_frame_origin_m` in `f64` before casting to `f32` for GPU buffers. If the caller supplies a distant origin (such as `[0, 0, 0]` for particles near `X = 16384 m`), `f32` quantization can collapse boundary separations and admit extra neighbors relative to the `f64` oracle (see the negative control in `tests/gpu_neighbors.rs`). `GpuNeighborReceipt` records `requested_backend`, `actual_backend`, `precision_mode`, `coordinate_frame_origin_m`, `max_rebase_quantization_error_m`, per-stage timings (`upload_ms`, `dispatch_ms`, `readback_ms`, `end_to_end_ms`), buffer byte counts, and the discovered `GpuCapability`.

Requests for `ComputeBackend::GpuWgpu` fail closed with `GpuBackendError::Unavailable` (no silent CPU fallback), `PrecisionUnsupported` (refusing silent downgrade from `F64` to `F32Rebased`), `BudgetExceeded` (no silent truncation and device-limit checks), or `ExecutionFailed` (captured `wgpu` device errors without panicking).

## WCSPH and checkpoints

The native `sph` module adds an experimental WCSPH density/pressure and
symplectic Euler reference. The [dynamics operation](dynamics.md) makes a
bounded profile available to the CLI, MCP and ABI. Construct
`SphState::new(particles, velocities_m_s, &SphParams)`, optionally select
`DensityEstimationMode::Continuity` (default is `Baseline`), then call
`state.evaluate(&params, bounds, NeighborStorageMode::Stream)` or
`state.step(&params, bounds, NeighborStorageMode::Csr)` on caller-owned state.
Both storage modes use the exact-radius index; CSR obeys `max_directed_pairs`.
Use SI parameters, explicit bounds, timestep and wall restitution; the step
updates state in memory and returns `SphStepReport`. Density/neighbor metrics
reflect start-of-step evaluation; momentum, energy and wall penetration reflect
post-integration state. Boundary density error, finiteness and conservation
are evidence to assess, not a universal stability guarantee. Baseline exposes
free-surface density deficit; continuity integrates density from rest state,
not a proof of all boundary conditions or production fluid fidelity.

`checkpoint::SphCheckpoint::new(time_s, params, bounds, state)` validates a
caller-owned state. `to_text` / `from_text` use bit-exact IEEE-754 text and SI
unit metadata; explicit `write_to_path` / `read_from_path` belong only to the
library caller, not MCP. Parsing is bounded at 10,000,000 particle rows.
Checkpoint identity, files and output ownership remain the caller's; no
implicit host cache authoring or application. Use `cargo test --locked -p
dcc-compute-particles --test sph` for the native tests. Checkpoint file access remains caller-owned.

The [agent cookbook](agent-cookbook.md) exercises both operations.
Compile the `particles` feature for `neighbors` and `dynamics`. Choose
the Rust API for larger batches or arbitrary checkpoint management.
A valid diagnostic can contain a failed boundary-density gate.

## Synthetic index-only benchmark (measured reference)

Single process on Windows, optimized Rust 1.98.1, final candidate run per mode/size (an earlier independent run produced the same neighbor hashes); median of three repeated whole-list sweeps (hash/count only). Deterministic shuffled f64 points with original numeric IDs, spacing 1 m and radius 2 m. All modes use the identical sparse index and radius predicate. MB below means 1,000,000 bytes. Peak RSS is Windows `PeakWorkingSetSize`; peak commit is `PeakPagefileUsage` (not private working set). Payload is vector capacity for borrowed-source storage + owned index + optional CSR; OS peaks include allocator and process overhead and are measured before export.

| Particles | Directed neighbors | Vector payload MB CSR / on-demand | Peak RSS MB CSR / on-demand | CSR build s | Median sweep s CSR / on-demand |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 261,954 | 1.549 / 0.461 | 8.495 / 9.966 | 0.03496 | 0.000211 / 0.01735 |
| 100,000 | 2,762,820 | 16.051 / 4.600 | 25.543 / 14.107 | 0.47600 | 0.002208 / 0.25926 |
| 1,000,000 | 28,310,752 | 163.243 / 46.000 | 172.741 / 71.500 | 9.55239 | 0.021815 / 4.69681 |

For one million points, peak commit was 166.072 / 64.651 MB. Actual index construction was 0.08014 / 0.07160 s; on-demand has no CSR build. The entire 117,243,008-byte canonical neighbor-row export was identical across both modes (SHA-256 `60778b0229a59e557510e53b424b6b9f4716bc84d3f53ed13b3c788d936d9735`) and an independent brute-force check matched 32 fixed original IDs at each size. The 10k working-set result shows OS/process overhead is not necessarily monotonic; it is not a blanket memory claim. The 1M measured trade-off suggests on-demand for low-memory/few sweeps and CSR when repeatedly traversing; the one-fixture break-even estimate is between two and three sweeps. CSR stores every directed neighbor, so pair budget is important. These numbers are not a comparison with other languages, DCCs, GPUs or a full fluid solver; no physics, pressure, rendering or dynamic scene gate is implied.

Reproduce from an empty output directory with explicit files (example paths may be changed):

```sh
cargo run --release --locked -p dcc-compute-particles --example neighbor_bench -- csr 1000000 1000000-csr.rows
cargo run --release --locked -p dcc-compute-particles --example neighbor_bench -- stream 1000000 1000000-stream.rows
python crates/dcc-compute-particles/examples/verify_neighbor_bench.py 1000000 .
```

The optional independent verifier needs existing NumPy, not a runtime SDK dependency. It checks full row SHA equality and exact brute-force samples against saved f64 coordinates/original IDs without any host data. Delete or move previous result files yourself before rerunning, or choose a new directory; the benchmark is a local test tool, not an MCP writer.
