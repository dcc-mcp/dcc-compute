# render compare

Input channels are named, decoded scene-linear floats, not display RGB.
The caller declares opaque alpha. For RGBA a decoder must check that assertion.
No exposure or color transform, transfer function, clipping or reconstruction
occurs. Both frames must agree on view, calibration, projection, exposure,
configuration, time, channel names and windows. Windows are signed integer
[x0,y0,x1,y1) rectangles, row-major. The data window lies inside the display
window. Every channel and mask covers the full data window. The reference
allows 262,144 pixels, 32 channels and 1,048,576 channel values per frame.
Finite magnitudes up to 1e100 are accepted.

Only pixels valid in both frames contribute to MAE, RMSE, nearest-rank P95
and maximum absolute residuals. Unknown pixels are null, including the
change mask. An empty common support gives null statistics. Optional named
sums combine supplied additive channels inside each frame before differencing.
No implicit beauty decomposition is attempted. Thresholds use strict greater
than on the largest channel error. The reported half-open box encloses
all flagged pixels. It does not classify a cause.

The fixture changes one known channel by 2 and masks a larger change.
Change the candidate time or exposure for a refusal. The Blender check
compared two 320×200 opaque Cycles renders with identical camera, sampling
and exposure. Raising a key light from 670 W to 1050 W changed 25,067
pixels above 0.1. A second EXR reader verified all per-pixel maxima against
double-precision array differences. The reference peak exceeded 19.5.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features render -- render compare examples/render/compare.json
```

Rust callers use `dcc_compute_render::compare`. The corresponding MCP tool
`compute_render_ops__compare` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, four pixels and two channels.
200 calls gave P50 30.4 µs, P95 34.6 µs and 19.93 MiB peak working set.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY render compare examples/render/compare.json
```
