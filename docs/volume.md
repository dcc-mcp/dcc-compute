# Periodic gas transport and pressure projection

Build the standalone `volume` feature to use `volume step`, MCP tool
`compute_volume_ops__step` or the Rust function `dcc_compute_volume::simulate`.
The kernel depends only on Serde. The [tiny example](../examples/volume/step.json)
translates two active samples across a tile boundary. The
[plume experiment](../examples/volume/plume.py) compares dense and tiled
storage, validates mass balance, restarts mid-run and prints a canonical
state hash.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features volume -- volume step examples/volume/step.json
vx cargo test --locked -p dcc-compute-volume
vx python examples/volume/plume.py LIBRARY
```

## State format

The grid is axis-aligned, uniformly spaced and periodic on all three axes.
`origin_m` is the lower corner of voxel (0,0,0). Each tile begins at
a multiple of four and contains 4×4×4 voxels. Local indices use
`x + 4y + 16z`. Coordinates refer to the declared resolution. Omitted
samples have zero tracer values and the uniform background velocity.
Duplicate tiles or cell indices are refused. Output tiles and cells are
ordered deterministically. An empty tile has no output entry. Only exact
zeros can be omitted.

| Quantity | Units and location |
| --- | --- |
| `density_kg_m3` | Nonnegative smoke tracer density at the cell center |
| `temperature_delta_k` | Excess temperature in kelvin at the center |
| `background_m_s` | Uniform flow in m/s |
| `velocity_delta_m_s` | Three component deviations from background, sampled at the positive X, Y and Z faces respectively |
| `reference_density_kg_m3` | Positive constant carrier density for pressure and kinetic energy |

Retain the original recipe, field names, source revision and computational
parameters. To continue, pass the returned `state` back as input. A
zero-step request validates and canonicalizes it. Use the
[versioned cache contract](node-ports.md) and record the state hash
alongside each checkpoint. Keep the full f64 JSON state for continuation.

## Numerical method

1. Backtrace face-centered velocities with trilinear interpolation on each
   component's staggered lattice. Sample the other two velocity components
   at that face by averaging their four incident values. Add buoyancy in
   positive Y from the adjacent temperature values.
2. Optionally project velocity onto the divergence-free subspace. A
   mean-free conjugate gradient solve uses the periodic six-neighbor
   pressure stencil. Reapply the operator to verify the residual in Pa,
   then check the actual maximum absolute divergence in inverse seconds.
   An inadequate iteration budget produces an error.
3. Transfer density and excess temperature conservatively using the same
   signed face flux for both adjacent cells. First-order upwind transport
   introduces numerical diffusion. A signed `periodic_transfer_kg` counts
   mass crossing from the high to low side minus the reverse transfer on
   each axis. Wrapped mass remains inside the domain.
4. Report mass, temperature integral, kinetic energy, RMS vorticity,
   maximum divergence, active cells, allocated cells and stencil visits.
   Kinetic energy uses staggered velocities and carrier density. The heat
   indicator is a temperature-volume integral in K·m³.

Sparse traversal uses the complete neighboring tile halo, including corners
and periodic wrap. Pressure remains a global solve. Its separate
`scratch_values` counts full-grid f64 work arrays. No pressure support is
truncated to make the sparse path smaller. This CPU reference excludes fire,
combustion, liquid surfaces, vorticity confinement and obstacle coupling.
See [Visual Simulation of Smoke](https://graphics.stanford.edu/papers/smoke/)
for background on the wider simulation problem.

Each dimension must be a multiple of four in [4, 128]. The maximum
resolution product is 65,536. A request accepts up to 64 steps and 512
pressure iterations, with limits of 1,048,576 cell steps and 64 million
cell-iterations for pressure. The step must be between 1 ns and 1 s.
A backtrace over one cell per axis or outgoing tracer fraction above one
requires a smaller time step. The uniform background uses the same sum of
scaled face fluxes even for empty tiles. The bound is strict in f64, so a
rounded result just above one is refused in both storage modes.
The reported maximum counts background flow only for unvisited cells.
When each pair of opposite face speeds agrees, the tracer update is a
convex combination. Round-off at the density and temperature bounds is
limited to the valid interval in that case. Input and compressive overflow
checks remain strict. No cell or neighbor is dropped on overflow.
Use Rust when the inline byte limits are smaller than a valid state.

## OpenVDB host adapter

The [optional adapter](../examples/volume/openvdb_adapter.py) uses the
host's NumPy and OpenVDB modules. `write(path, state)` creates a new file
and refuses existing paths. `verify(path, state)` independently reloads all
five float grids and compares their transforms, metadata, occupancy and
sample values after conversion to f32. The separate velocity grids carry
the correct half-voxel offsets. Apply the background vector from metadata
to recover absolute face velocities.

Blender 5.2 reopened a 25-file native volume sequence, including the first,
intermediate and last file references. The final frame matched the
independent plume state hash. A second run changed background speed and a
third evaluated the buoyant pressure case. Both additional files passed
field readback. Scrubbing the saved sequence plays recorded data. Change
the original recipe and call the kernel again to simulate a new result.

## Measurements

The same 48×32×16 translating plume was run in each storage mode. Over
24 steps, mass remained 0.01673016159 kg to within 1e-11 kg. The sparse
field grew from 28 to 181 allocated tiles. The smaller 24×24×12 buoyancy
fixture used a full-domain projection. On step four the solver used 62
iterations. Maximum divergence decreased from 0.281928 to 6.65e-9 per
second. All 6,912 cells were then active. In both experiments the full
dense and sparse output states agreed and JSON restarts reproduced them.

Windows x64 release, 30 calls after warm-up per row, Python 3.7.9 ABI
including serialization. Peak memory includes a fresh interpreter per
case. Compare rows only within the same fixture and step count.

| Workload | Storage | Final allocated cells | P50 ms | P95 ms | Peak process bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Translation, 8 steps | Dense | 24,576 | 74.96 | 85.73 | 29,966,336 |
| Translation, 8 steps | Sparse | 4,544 | 32.12 | 37.99 | 30,130,176 |
| Buoyant, 4 steps | Dense | 6,912 | 69.59 | 81.15 | 46,129,152 |
| Buoyant, 4 steps | Sparse | 6,912 | 69.78 | 78.71 | 46,481,408 |
