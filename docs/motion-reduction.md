# motion reduce

The rigid hierarchy uses parent-first joint order, seconds, metres,
unit XYZW quaternions and optional opaque inverse-bind matrices retained
verbatim. A joint accepts at most one translation, one rotation and one
unitless scalar channel. Times increase strictly. Values hold before
the first and after the last key. The scalar track is independent of
the rigid pose. Cubic interpolation, scale and time warps are refused.

The greedy pass never removes endpoints, protected keys or STEP changes.
Translation and scalar differences are bounded at the original knots.
Shortest-arc rotations have constant body angular velocity on each interval.
The angle bound adds half the interval's relative rotation travel to the
larger endpoint error. A parent angle error contributes at most the chord
of that angle at the child's maximum local radius. These conservative
bounds are propagated through the full hierarchy for every proposed
deletion. The dense recheck additionally measures per-joint positional
and angular P95 and maximum errors across the global union of key times
and their subdivisions. Bounds concern rigid joint origins. They do not
certify skinning, deformation or arbitrary host interpolation.

Use `dcc_compute_motion::evaluate` for a separate Rust pose check.
Keep the same joint order for correspondence. The input limit is
256 joints, 256 tracks, 1,024 keys and 1 million dense joint samples.
The example reduces 14 keys to 6 with zero measured error. Duplicate times
or an unknown parent are refused. Bytes count compact typed JSON for
the clip only, including defaults.

## Run the fixture

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features motion -- motion reduce examples/motion/reduce.json
```

Rust callers use `dcc_compute_motion::reduce`. The corresponding MCP tool
`compute_motion_ops__reduce_keys` accepts the file contents as inline arguments.
Use the same domain, command and payload with the [language clients](../bindings/README.md).
Changing `schema_version` to 99 must fail. The shared fixture test checks
positive and negative dispatch and feature exclusion.

## Measurement

Windows x64 release, Python 3.7.9, 200 calls on the 14-key fixture.
P50 was 77.7 µs, P95 133.5 µs and peak process working set 20.11 MiB.

To repeat the measurement, run the following against a release library.
The harness performs one warm-up and checks each response against it.
The timing includes Python JSON conversion, native execution and result
copy. Peak process memory includes interpreter overhead. Neither metric
measures viewport performance.

```sh
vx python bindings/tests/benchmark.py LIBRARY motion reduce examples/motion/reduce.json
```
