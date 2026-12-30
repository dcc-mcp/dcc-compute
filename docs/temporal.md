# render reproject

See [scene-linear conventions](scene-linear.md) for decoded channel
and signed window semantics. Supply a strictly increasing frame pair
with distinct IDs and a single matching scene revision. Camera identity,
projection, view, windows, channel layout, exposure and configuration
must agree. The caller supplies an absolute integer coordinate in the
previous frame, visibility and the current sample's expected depth in
that previous camera. Positive object IDs and positive depth in metres
are required for matched support. A missing visibility declaration fails.

Invalid current samples, out-of-bounds coordinates, unknown or occluded
visibility, invalid previous evidence and depth/ID disagreement are
classified in that order. Occluded and newly exposed surfaces count as
disoccluded. Only matched pairs are compared. Residual unknown count
covers all excluded samples. There is no subpixel filtering, inferred motion,
temporal synthesis or assumption about missing intermediate frames.

Provide an optional half-open tile for a subset of current pixels.
The full previous frame remains available. This still validates both
full frames and the mapping. The 16-pixel fixture has 15 exact matches
and one newly visible pixel. Swapping frames is an error. A second test
exercises a shifted 2D camera mapping with a nonzero window origin.

A 160×100 Cycles pair used depth 8 m and 10 m, IDs 77 and 1 and an
8-pixel horizontal shift. The 320 newly exposed pixels exactly matched an
independent mask. 15,680 full-frame pixels and 3,880 tile pixels matched.
Twelve calls through Python 3.12 including transport gave full P50/P95
102.8/152.1 ms and 70×60 tile P50/P95 95.2/127.3 ms. These are small
samples for a fixed pair, without a streaming or frame-drop claim.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features render -- render reproject examples/render/reproject.json
```

Rust callers use `dcc_compute_render::temporal::reproject`. The corresponding MCP tool
`compute_render_ops__reproject` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 16 pixels, 200 calls.
P50 64.0 µs, P95 84.3 µs, peak process working set 20.14 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY render reproject examples/render/reproject.json
```

## render refine-temporal

`render refine-temporal` extends the `#46` structured-frame temporal contract with motion-compensated refinement for straight alpha, depth, and optional normal fields. Model inference and frame transport remain outside this kernel.

- **Subpixel sampling & validation**: bilinear sampling over `current_to_previous` displacements in `current_to_previous_xy_down` coordinates with strict bounds checks (no clamping/extrapolation), optional `previous_to_current` forward-backward cycle consistency (`fb_consistency_px`), photometric confidence weighting, and object-ID / visibility occlusion rejection.
- **Depth units**: `calibrated_metric_m` depths are never rescaled or shifted. `relative_unitless` depths support optional robust median/MAD scale-and-shift alignment on matched valid support when `align_relative_depth` is enabled, reporting alignment parameters and before/after residual MAE.
- **Scene-cut reset**: explicit `params.reset` or automatic `scene_cut_threshold` bypasses blending and returns current observations verbatim to prevent ghosting.
- **Protected region constraints**: optional per-pixel `protection` cells carry a stable `region_id`, classification (`unprotected`, `protected_opaque`, `true_hole`, `uncertain_edge`), and `confidence`. Tracked `protected_opaque` interiors recover abrupt dropouts and bound agreeing updates to `protected_max_update`, while `true_hole` and `uncertain_edge` regions remain free to change.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features render -- render refine-temporal examples/render/refine-temporal.json
```

Rust callers use `dcc_compute_render::temporal::refine`. The MCP tool is `compute_render_ops__refine_temporal`.
