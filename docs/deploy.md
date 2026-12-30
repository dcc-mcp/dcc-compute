# Local deployment

Build on each host for the intended OS, architecture and toolchain.
Use a clean target directory per profile so the executable and shared
library are from the same checkout and build. Keep the checkout at that
revision while collecting the headers and source clients.

## Build a mesh deployment

```sh
vx cargo build --locked --release -p dcc-compute-cli --no-default-features --features mesh --target-dir target/mesh
vx cargo tree --locked -p dcc-compute-cli --no-default-features --features mesh -e normal
vx python bindings/bundle.py build target/mesh/release target/sdk-mesh --revision "$(git rev-parse HEAD)" --features mesh
vx python bindings/bundle.py verify target/sdk-mesh
```

The mesh feature includes the geometry-based rig, hair and scatter
operations. It has no particle, material, render or DCC runtime dependency.
For a smaller **client** installation, choose the clients independently of
the compiled **kernel** profile. Each build command needs a new destination.

```sh
vx python bindings/bundle.py build target/mesh/release target/sdk-native --clients cpp --features mesh --revision "$(git rev-parse HEAD)"
vx python bindings/bundle.py build target/mesh/release target/sdk-python --clients python --features mesh --revision "$(git rev-parse HEAD)"
vx python bindings/bundle.py build target/mesh/release target/sdk-node --clients node --features mesh --revision "$(git rev-parse HEAD)"
```

Build everything with the following commands.

```sh
vx cargo build -p dcc-compute-cli --locked --release --all-features --target-dir target/full
vx python bindings/bundle.py build target/full/release target/sdk-full --revision "$(git rev-parse HEAD)" --features mesh particles texture scene motion render media cloth soft-body rigid volume
vx python bindings/tests/bundle_contract.py target/full/release "$(git rev-parse HEAD)"
```

Assembly loads the trusted local library and executes the CLI. It checks
that capability catalogues and expected feature names match and writes
a new directory. A caller-supplied source revision is provenance metadata.
It cannot independently prove that a binary came from that commit. File
sizes and SHA-256 digests detect changes relative to a trusted manifest.
No binary or plugin is downloaded, registered or published.

| Client | Deploy | Required at runtime |
| --- | --- | --- |
| C11 / C++17 | `include`, `lib` and CMake config | Platform library, MSVC import library at Windows link time |
| Python | `python`, `lib` | Matching Python architecture, standard library ctypes |
| Node.js | `node`, `bin` | Node.js and the selected CLI executable |
| CLI or MCP | `bin` | The selected CLI executable, `mcp-serve` for stdio |
| Rust | Selected workspace crate sources | Link the desired domain crate in the application |

See [the installed usage guide](../bindings/USAGE.md) for exact calls,
[the ABI](../crates/dcc-compute-cli/include/dcc_compute.h) for ownership,
[node ports](node-ports.md) for host integration and
[the extension contract](../examples/extensions/README.md) for trusted
out-of-process plugins. External image providers are separately installed.
The SDK contains the job planner only. Use these local developer packages
on the tested host profile. They do not constitute a published release.

## Typed Rust access

The [Rust example](../crates/dcc-compute-cli/examples/typed-distance.rs)
uses the domain crate directly, keeping implementation and fixtures shared.
For a separate Cargo checkout use a path dependency on the desired crate
under `crates/` and pin the repository revision. The crates are unpublished.

```sh
vx cargo run --locked -p dcc-compute-cli --no-default-features --features mesh --example typed-distance
```

## Offline Rust source kit

Use [the source builder](../bindings/source_kit.py) to export the
**committed HEAD** without any worktree edits, user files or compiled
binaries. The export overrides local Git line-ending settings for that
command only. The archive check compares every tracked source with the
corresponding Git blob. Entry order follows portable relative names.
The builder requires Git, Python and Cargo on PATH, with the
locked dependencies already in Cargo's local cache. On a connected build
machine, fetch the dependencies first if needed.

```sh
vx cargo fetch --locked
vx python bindings/source_kit.py target/dcc-compute-source.zip
vx python bindings/tests/source_contract.py
```

Supply a new destination. The archive contains the workspace, tests,
examples, bindings, documentation, license and Cargo's versioned vendor
directories. It also includes the [CI configuration](../.github/workflows/checks.yml)
referenced by the client documentation. Review the workflow before copying
it to a different repository. The kit records the source revision, license paths
and file hashes in `source-kit.json`. Check the **archive digest** against
a trusted build record before extracting. The internal file list checks
integrity relative to that manifest. It cannot authenticate a release.

Unpack on the target machine and change into the extracted
`dcc-compute` directory. Keep its `.cargo/config.toml` and `vendor`
together. Install Rust and the native linker separately. The extracted
workspace can run the following commands with an empty Cargo cache.

```sh
cargo run --frozen -p dcc-compute-cli --no-default-features --features mesh --example typed-distance
cargo build --frozen --release -p dcc-compute-cli --all-features
```

Cargo looks for local configuration from the current working directory.
An application outside this tree that consumes a path dependency must
select the same vendor configuration or manage its own dependency source.
Always recompile the native library for the target operating system,
architecture and selected features.

A single ZIP was extracted on Windows x64 and in a Linux x86-64 container
with networking disabled. Both used empty Cargo homes, ran the typed mesh
example, built the full CLI and checked the compiled operation examples
and MCP responses. The mesh example's normal dependency tree contained
only the mesh and CLI workspace crates plus their registry dependencies.

## SDK releases

The [Releases page](https://github.com/dcc-mcp/dcc-compute/releases)
provides five archives and `SHA256SUMS` per stable tag. Files start with
`dcc-compute-sdk-vMAJOR.MINOR.PATCH-`.

| Suffix | Contents |
| --- | --- |
| `windows-x86_64-full.tar.gz` or `linux-x86_64-full.tar.gz` | All compiled domains |
| `windows-x86_64-mesh.tar.gz` or `linux-x86_64-mesh.tar.gz` | Geometry, rig and strand operations |
| `source-offline.zip` | Committed Rust source, locked dependencies, licenses and offline Cargo configuration |

For offline use choose the dedicated source kit. The automatically generated
GitHub source archives omit vendored dependencies. The native archives
include the CLI, C/C++ headers, Python and Node.js clients, mesh worker and
host examples. Use `tar -xzf ARCHIVE` to unpack one into a fresh directory.
Read `USAGE.md` and `capabilities.json` in the extracted bundle.

When downloading all five archives with the GitHub CLI, run these commands
in an empty directory. Replace the example tag with the required version.

```sh
gh release download v0.1.0 --repo dcc-mcp/dcc-compute
sha256sum -c SHA256SUMS
```

PowerShell users can compare the SHA-256 values from
`Get-FileHash -Algorithm SHA256 *.tar.gz,*.zip` with `SHA256SUMS`.
The tag supplies the SDK version in the package manifests and the MCP
handshake. The offline Cargo configuration preserves it on rebuild.
Workspace crate versions and the JSON ABI have separate compatibility rules.

### Publishing from a tag

Push a new stable `vMAJOR.MINOR.PATCH` tag on a commit already in `main`.
The [release workflow](../.github/workflows/release.yml) resolves the tag,
builds and checks both native profiles and the offline kit, then verifies
the exact files in a draft before publication. The workflow downloads the
public assets on Windows and Linux, builds offline, links C and C++
consumers, and tests the installed clients and mesh worker. macOS regression
checks run separately on `main`, manual runs and opted-in pull requests.
Only the publish job has write access. The crates remain unpublished on
package registries.

If upload is interrupted, rerun failed jobs on the original tag. A retry
resumes a matching draft after verifying existing files. A conflicting
asset or a moved tag stops publication. Published assets are never
replaced. Check the download tests before announcing the release.

## Verify native development archives

On pull requests and pushes to `main`, **Compute checks** builds both the
full and mesh-only SDK on Linux and Windows x64. Download the matching
`dcc-compute-sdk-<OS>-X64-<revision>` artifact and the optional
`dcc-compute-sdk-source-<revision>` offline Rust kit from the same run.
The revision identifies the checkout that was tested. On a pull request
this is the test merge commit. These development artifacts expire after
one day. The workflow creates no release tag.

The `sdk-delivery` job downloads all three artifacts. It checks archive
completeness, sizes, SHA-256 hashes, platform, ABI, features, executable
permissions and the source revision. It matches each operation and example
to its recorded checks, then compares the synthetic result fingerprints
and simulation traces across Linux and Windows. The comparison is exact
for these controls. It reads the packaged files without launching the downloaded
executables. To repeat this verification, unpack each Actions artifact
under its original artifact name, then run
`python -B bindings/tests/verify_delivery.py DIRECTORY --revision COMMIT`.
Use a trusted workflow run to obtain checksums. A manifest alone provides
no proof of origin.

Before upload, both native archives are unpacked in a fresh location.
The checks use their own fixtures, Python and Node.js modules, executables,
headers and libraries. The panel test compares a reviewed file job with
the CLI, Python, Node.js, C++ and stdio MCP. It covers skinning, two UV
sets, a morph, adaptive sampling, an unreachable budget, invalid inputs,
overwrite protection, worker timeouts and a request larger than the CLI input limit.
The source kit is compiled and tested offline with an empty Cargo home.

### Optional host checks

For local file jobs, build the worker with the same toolchain and revision
as the SDK. Add `--lod-worker WORKER` to `bindings/bundle.py build` for
a mesh-enabled package that includes Python. The regular CI archives
include the worker and the three host examples. Minimal client packages
can omit them.

When the hosts are installed, run both examples in fresh batch processes
with the root of an unpacked trusted SDK. Each test compares the returned
mesh report against the installed library and checks the scene inventory.
The Maya test also creates a synthetic skinned panel in a temporary scene,
exports both triangles and editable quads, then reloads both FBX files.
It requires the Maya FBX plugin. Only use a new batch process.

```sh
mayapy -B bindings/tests/host_lod.py -- maya SDK_DIRECTORY
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python bindings/tests/host_lod.py -- blender SDK_DIRECTORY
```

With both hosts installed, pass the Blender executable to the Maya test
to check the same two FBX files in a second host before temporary cleanup.

```sh
mayapy -B bindings/tests/host_lod.py -- maya SDK_DIRECTORY --blender BLENDER_EXECUTABLE
```

For this panel the test checks polygon boundaries and winding, two UV sets,
skin weights, one morph and all 25 frames. The position limit is 0.001 mm
and the absolute UV and weight limits are 1e-6. Runtime triangles must
match exactly. Editable quads may use different internal diagonals in
each host. The test reports the number of source triangles changed by
that tessellation. Use the triangle export when exact diagonals matter.

### Optional macOS build

For macOS, run **Compute checks** manually with `macos_sdk` enabled.
Choose `arm64` for Apple Silicon or `x86_64` for Intel in `macos_arch`.
Each run targets one architecture. Each target has its own concurrency
group, separate from ordinary pull request and main branch checks.
Ordinary pull requests retain the Linux and Windows checks.

The workflow checks the host, Python interpreter, CLI, library and both
compiled example guests against the requested CPU before uploading the
corresponding archives. Artifact names include the CPU and commit.
The optional step uses a native macOS runner and Python 3.12, builds both
profiles in separate directories and checks that the library uses an
`@rpath` install name. The development binaries use ad hoc signatures
and have no Developer ID signature or notarization.

The resulting Actions artifact expires after one day. It contains two
tar archives, a machine and revision receipt, generated motion inputs and
per-call digests. Retain file permissions when extracting a tar archive.
Use `bundle.json` to confirm the build architecture. A native build does
not imply support for a second CPU architecture.

To test two trusted local builds with the same checks, run this command
with Python 3.12, Node.js, CMake and a C/C++ compiler. Supply a fresh output
path and the full commit that produced both builds.

```sh
vx cargo build --locked --release -p dcc-compute-mesh --example lod_worker --target-dir target/mesh
python -B bindings/tests/archive_profiles.py target/full/release target/mesh/release target/verified-sdk \
  --revision "$(git rev-parse HEAD)" --features mesh particles texture scene motion render media cloth soft-body rigid volume \
  --lod-worker target/mesh/release/examples/lod_worker
```

Append `.exe` to the worker name on Windows. Omit `--lod-worker` to
test a library and CLI bundle without the optional file-job client.

The check extracts each archive into a new directory, verifies the manifest,
compiles C and C++ consumers and exercises the CLI, stdio tools, Python
and Node.js. The archives appear in the requested output directory only
after the common operations agree and the simulation controls run.
The `results` digest covers only the canonical per-operation records from
`platform_results.py`. To compare simulations on another host, record a
trace using the same `owner-motion.json` as described below.

## Locating a difference from a verification receipt

For the same source revision and profile, compare a local result file
with the archive's `verification.json`. This requires a receipt that
includes per-operation checks.

```sh
python bindings/tests/platform_results.py record UNPACKED_FULL local.json
python bindings/tests/platform_results.py compare-archive local.json verification.json full
```

Use `mesh` for a mesh-only pair. A nonzero exit indicates a mismatch or
an incompatible record. The `changed` mapping identifies operations and
top-level fields, including the fixture, error reply and report fields.
Only fingerprints of the public controls are retained in the receipt.
The complete aggregate must also match. To measure the magnitude of any
numerical difference, use the two full local records as described below.

## Comparing two platforms

From the same committed checkout, run the
[comparison tool](../bindings/tests/platform_results.py) once per target
on an extracted, trusted bundle with the CLI. Transfer only the generated
reports to the comparison machine. Do not commit local output files.

```sh
python bindings/tests/platform_results.py record SDK_DIRECTORY RESULT.json
python bindings/tests/platform_results.py compare linux.json windows.json
python bindings/tests/platform_results.py compare mesh.json full.json --subset
```

The tool checks the installed inventory, source revision, ABI, feature
selection, operation catalogue, input fixture fingerprints, positive
results and refusal envelopes. It removes only manifest-declared volatile
timings. Exact comparison is the default. An explicit `--absolute` or
`--relative` threshold affects floating point values only. It cannot
make different IDs, array order, errors, value types or geometry digests
match. A nonzero exit means the comparison failed. With `--subset`, the first
profile must be contained in the second. All of its operation descriptors,
fixture hashes, results and refusal envelopes are still compared.

A Windows/Linux comparison found three operations with small numerical
differences in a previous build. The largest was about 3.25e-13. The
circular sweep's raw geometry digest differed even at a 1e-12 comparison
threshold. The mesh crate now uses a pinned software math implementation
for the observed curve profile, bend and twist angles, and ribbon damping.
On Intel macOS the periodic field example also produced a different
sample digest from the same input on Windows and Linux. The
[texture kernel](texture-contract.md#portable-wave-samples) uses the same
pinned math for sine samples, analytic slopes and footprint attenuation.
JSON decimal decoding also uses `float_roundtrip` at the workspace level.
Selecting an unrelated solver used to change decoding for fractional
strand and ribbon coordinates through Cargo feature unification.
The geometry digest still covers the actual output. A regression test
freezes the circular example. Rebuild caches when changing backends.
These controls cannot guarantee identical floating point results for
arbitrary inputs, architectures, compiler settings or untested operations.

## Comparing multi-step simulations

The [trajectory check](../bindings/tests/trajectory_results.py) exercises
22 longer scenarios through the existing [fabric](../examples/cloth/drape.py),
[solid](../examples/soft-body/block.py), [rigid](../examples/rigid/chain.py),
[volume](../examples/volume/plume.py) and [ribbon](../examples/hair/ribbon_control.py)
controls. Supply full libraries built from the same source commit. Run
`prepare` **once**. Copy the resulting input to both machines. Run
`record` on each machine and bring the two records together for comparison.

```sh
python bindings/tests/trajectory_results.py prepare motion.json
python bindings/tests/trajectory_results.py record LIBRARY motion.json HOST.json
python bindings/tests/trajectory_results.py compare windows.json linux.json
```

A record contains the catalogue fingerprint and a pair of SHA-256
fingerprints per call, computed over sorted, compact UTF-8 JSON. Input and
output are checked separately so an inconsistent initial condition cannot
be mistaken for a solver change. Neither timings nor presentation rounding
are used in this comparison. Retain the original inputs for diagnosis.

Independent runners can differ in the last bits of trigonometric functions.
Only `prepare` rounds its synthetic owner transforms to 11 decimal places
and writes zero with a consistent sign. A fixture digest checks these
generated inputs across platforms. The recorder uses the supplied file as
written. It never rounds requests or responses for comparison.

The cloth bend readout, rigid spin update
and deformable damping use the same software math as the short controls.
The soft-body example uses an accurate sum for its reported mean height.
The example's averaging step is outside the simulation kernel.

## Local measurements

Historical measurements at the 29-operation baseline. Two clean Windows x64 release target directories with a warm dependency
cache, one build each. Timing includes the tool launcher. A fresh Python
3.7.9 process called the same [12-point fold](../examples/mesh/distance.json)
500 times per library after warm-up. Times include input encoding,
dispatch, result copy and decoding. Bytes exclude headers and examples.

| Feature profile | Operations | Build | CLI bytes | Library bytes | P50 / P95 | Peak process bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mesh | 15 | 25.450 s | 2,251,776 | 2,128,384 | 57.3 / 72.6 µs | 21,123,072 |
| all at the baseline | 29 | 26.912 s | 3,602,432 | 3,478,528 | 56.3 / 75.1 µs | 21,118,976 |

Use `vx python bindings/tests/benchmark.py LIBRARY mesh distance examples/mesh/distance.json 500`
to repeat the call measurement. These local values are descriptive.
The relocation test uses an independent CMake consumer, exercises the
bundled Python and Node.js snippets, checks a changed file and a mismatched
profile, and refuses to replace an existing bundle. Linux and Windows run
in the ordinary PR pipeline. macOS remains opt-in on pull requests.
