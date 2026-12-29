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

## Interval checks

A deletion can introduce floating-point differences even on a linear ramp
that matches at all original knots. Each trial now checks intermediate
local samples in the affected interval, including scalar values. Preserve
the earlier bound outside it. There is no additive tolerance. A limit of
four million trial units bounds the extra work. Each interior time
counts one unit plus the number of tracks and joints. Every trial within
the analytic and local limits also checks the sampled world poses. If exhausted, the
report says `dense_trial_budget` and retains untested keys. If the final
world check still exceeds a limit, return the unmodified clip with
`restored_for_world_precision`.

The [near-half-turn example](../examples/motion/half-turn.json) turns a
one-metre marker around the Z axis. Dropping the middle key at 0.001 s
would change the sampled rotation there by 0.3799°. At 0.5005 s the two
shortest arcs differ by 179.81005° and the marker positions are almost
2 m apart. The 0.5° budget retains the key. The test also verifies a
same-arc control with a negated quaternion and a 32-joint lever.

`rejected_removals` records the track and key IDs, the time and units
of the largest sampled local difference on the changed interval, and
the conservative trial bounds. A sampled witness need not equal the
continuous bound. The final report metrics refer to accepted edits only.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features motion -- motion reduce examples/motion/half-turn.json
```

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

## Clip decode and evaluation

Release profile on one Windows x64 machine. Each test runs 2,000
single-clip JSON deserializations followed by validated pose evaluations
at identical timestamps. Clip preparation is outside both timers.
Peak working set includes the test harness and clip preparation, sampled
from the OS while each test process ran. Short runs can miss the peak.

| Version | Keys | JSON bytes | Decode P50 / P95 µs | Evaluate P50 / P95 µs | Observed peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input | 14 | 1,337 | 3.7 / 5.2 | 0.6 / 1.0 | 11,976,704 |
| Reduced | 6 | 811 | 2.1 / 3.2 | 0.5 / 0.9 | 8,728,576 |

```sh
vx cargo test --locked --release -p dcc-compute-motion --test intervals source_profile -- --ignored --nocapture
vx cargo test --locked --release -p dcc-compute-motion --test intervals reduced_profile -- --ignored --nocapture
```
