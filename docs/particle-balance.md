# Particle volume, pressure and momentum diagnostics

Use [particles dynamics](dynamics.md) to inspect or advance the same
WCSPH state. Select `baseline` for raw kernel summation, `continuity`
for the original nonnegative pressure response or
`continuity_signed_tait` to opt into an experimental two-sided pressure
law. Both continuity modes use the same density rate and integrator.
The signed variant uses `B ((rho / rho0)^gamma - 1)` even below the
reference density. Negative pressures can attract particles and cause
tensile pairing. Inspect the spacing, density and volume together.
This mode is serialized in the checkpoint. Older readers should refuse
an unknown mode.

## Interpreting a step

- The density and pressure pass precedes position integration. Continuity
  advances density once per step. A zero-step inspection retains the stored
  density. `volume_m3` estimates volume as the sum of particle mass divided
  by density. `relative_volume_change` compares that estimate to mass divided
  by rest density, with sign. It cannot measure the occupied spatial hull.
- `closest_neighbor_m` is the smallest pre-integration distance among
  in-support pairs. It is null for a completely isolated set. Coincident
  particles have zero spacing.
- `wall_impulse_kg_m_s` is the impulse on particles due to the restitution
  rule. `wall_energy_loss_j` measures only the associated kinetic energy loss.
  `momentum_residual_kg_m_s` subtracts initial momentum, gravity impulse
  and wall impulse from the final momentum. For inspection these three
  fields are zero. Penetration is measured before clamping.
- `gate_passed` evaluates the requested boundary-density tolerance over
  every sample of that request. This layer is selected from the initial
  particle bounds. A resumed run needs the conjunction of every batch.
  Checkpoint parity alone cannot establish physical accuracy.
- The Rust step validates the staged state before replacing the caller's
  state. Invalid array shapes, counter overflow and nonfinite steps fail
  without advancing it. Staging costs linear extra storage. CSR storage
  is additional and obeys the caller's directed-pair budget.

## Controlled wall drop

Run the [reproducible drop](../examples/particles/wall_drop.py) with a
release library containing `particles`. The script uses Python's standard
library, checks both storage paths after every 24 steps, and independently
sums volume from the returned densities.

```sh
vx python examples/particles/wall_drop.py LIBRARY
```

The same 60-particle block falls under gravity for 0.36 s. The original
control uses a 0.5 ms step and 6,500 Pa stiffness. Both matched runs use
0.125 ms, 40 m/s viscosity sound speed, rest density 1,000 kg/m³, exponent
7 and `B = rho0 * c² / gamma`. Positions, velocity, wall restitution,
kernel, particle mass and boundary gate are identical. Only the signed
pressure switch differs between the two matched rows.

| Configuration | Steps | Peak boundary error | Final volume change | Minimum spacing | Peak pre-clamp penetration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original continuity | 720 | 51.734% | +36.525% | 0.425 mm | 0.898 mm |
| Matched continuity | 2,880 | 49.356% | +35.517% | 4.779 mm | 0.239 mm |
| Matched signed Tait | 2,880 | 4.412% | +0.085% | 17.602 mm | 0.162 mm |

The signed run passed this fixture's 5% density gate. All three retained
the same 7.5 kg and produced identical stream and CSR checkpoints at
each restart. The initial lattice spacing is 50 mm. A fall to 17.6 mm
still warrants a pairing check. These short runs do not certify a
production liquid, surface tension, general wall model or long-time
hydrostatic stability.

## End-to-end scaling

Windows x64 release, fresh process per row, 20 complete 1 ms steps with
fixed 5 cm spacing. The grid dimensions grow with particle count. These
continuity runs remain in uniform free fall, so final density and volume
residuals round to zero. The separate drop above exercises wall contact.
Timing includes index construction, both neighbor passes, density,
pressure, integration and diagnostics. Memory is peak process working
set. Counts are for the final step. No render, DCC, JSON or checkpoint
cost is included.

| Particles | Storage | Directed neighbors | P50 ms | P95 ms | Peak bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,000 | Stream | 43,032 | 5.251 | 6.678 | 10,473,472 |
| 1,000 | CSR | 43,032 | 5.575 | 9.117 | 12,619,776 |
| 10,000 | Stream | 497,412 | 101.714 | 152.779 | 14,364,672 |
| 10,000 | CSR | 497,412 | 89.402 | 128.024 | 16,400,384 |
| 100,000 | Stream | 5,304,912 | 1,015.337 | 1,145.866 | 34,758,656 |
| 100,000 | CSR | 5,304,912 | 793.266 | 899.093 | 56,115,200 |
| 1,000,000 | Stream | 54,628,392 | 8,453.727 | 9,999.394 | 235,343,872 |
| 1,000,000 | CSR | 54,628,392 | 7,780.806 | 9,227.158 | 457,883,648 |

```sh
vx cargo run --locked --release -p dcc-compute-particles --example sph_bench -- stream 100000 20 continuity
vx cargo run --locked --release -p dcc-compute-particles --example sph_bench -- csr 100000 20 continuity
```

Choose 1000, 10000, 100000 or 1000000 for the example. Large jobs use
the native Rust API. The inline operation keeps its smaller request
limits. The example reports whether native memory counters are available.
