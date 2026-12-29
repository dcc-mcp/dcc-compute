# media denoise-plan

Compute supplies a typed **plan**. It never reads media, launches a child
or advertises a denoiser in the MCP process. The separate trusted
[media application](https://github.com/dcc-mcp/dcc-media-enhance/tree/eac244309d60aa4bd18eab6aadb36115f0514bd4)
owns backend selection, EXR IO, limits, execution, cancellation and output
verification. No binaries, weights, third-party implementation or assets
are included in the kernel.

The fixture declares an example digest for planning only. For a live
check, place the request alongside a reviewed, opaque, single-part
float32 EXR with matching zero-origin display/data windows. Fill in the
actual input SHA-256, dimensions and distinct real beauty, denoising
albedo and denoising normal socket names. Choose a fresh derivative
basename. The backend is the installed Blender CPU compositor with
accurate HDR prefiltering. Border behavior is that backend's default.
No custom padding, synthetic passes, alpha reconstruction or tone mapping
is requested. The caller is responsible for input claims including opacity.
A header probe alone cannot establish them.

```sh
vx python examples/media/check_provider.py LIBRARY MEDIA_APPLICATION REQUEST_FILE
```

The integration probe compares the installed application's plan and
digest before running. It verifies source preservation and a decoded,
same-size linear float RGBA beauty derivative. Any other input channels
remain in the source. Do not promote a failed derivative. The probe assumes
a trusted local working directory and reviewed executables. A missing
provider, unsupported pass or invalid output is an error.

## Native compatibility check

Windows x64, Blender 5.2.3, dcc-media-enhance 0.2.0 at the revision above.
A synthetic 320×200 two-sample Cycles frame had 20 float channels. An
external OpenEXR step assembled an equivalent single-part file and checked
all 20 decoded planes against the original. Independent direct and planned
runs produced identical decoded RGBA values. The outputs' container hashes
need not match. The existing application reported 1,515 ms and 283,372 KiB
sampled peak RSS directly and 1,718 ms and 285,800 KiB for the planned job.
These are individual observations with four threads.

Compared with a separate 48-sample render, RGB RMSE decreased from 0.37332
to 0.09448. For horizontal pixel pairs whose reference maximum channel
difference exceeded 0.25, RGB MAE on the left sample decreased from 0.74110
to 0.22479. The higher-sample render still has sampling noise. No general
quality or speed advantage follows from this scene.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features media -- media denoise-plan examples/media/denoise-plan.json
```

Rust callers use `dcc_compute_media::plan`. The corresponding MCP tool
`compute_media_ops__plan_render_denoise` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Planning only, Windows x64 release, Python 3.7.9, 200 calls.
P50 29.0 µs, P95 51.9 µs and 19.82 MiB peak working set.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY media denoise-plan examples/media/denoise-plan.json
```
