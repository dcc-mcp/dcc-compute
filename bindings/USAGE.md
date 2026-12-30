# Compute SDK

Start with `bundle.json` for the build identity, included clients and native
library names. `capabilities.json` lists the operations, examples and input
schemas for this exact profile. A Node client uses the CLI. Python and C++
use the shared library. Only the selected clients are present. Keep the
bundle immutable and choose trusted binary paths explicitly.

## Call an operation

Choose an operation from the catalogue, read `examples/<example>` and
pass its contents without a wrapper to the CLI or a language client.
For a bundle containing the mesh feature and CLI, run the following
from the bundle directory. Use the executable named in `bundle.json`
on your platform.

```sh
bin/dcc-compute capabilities
bin/dcc-compute mesh distance examples/mesh/distance.json
```

For a Python client, use a matching interpreter architecture.

```python
import json
from pathlib import Path
import sys

bundle = Path.cwd()
sys.path.insert(0, str(bundle / "python"))
from dcc_compute import Compute

info = json.loads((bundle / "bundle.json").read_bytes())
runtime = Compute(bundle / info["library"])
op = runtime.capabilities()["operations"][0]
args = json.loads((bundle / "examples" / op["example"]).read_bytes())
answer = runtime.invoke(op["domain"], op["command"], args)
print(json.dumps(answer, ensure_ascii=True))
```

For Node.js, run this as an ES module at the package root.

```js
import { readFileSync } from "node:fs";
import { capabilities, invokeRaw } from "./node/dcc_compute.mjs";

const { cli } = JSON.parse(readFileSync("bundle.json", "utf8"));
const op = capabilities(cli).operations[0];
const args = readFileSync("examples/" + op.example, "utf8");
console.log(invokeRaw(cli, op.domain, op.command, args));
```

For C or C++, add the bundle root to `CMAKE_PREFIX_PATH`, use
`find_package(DccCompute CONFIG REQUIRED)` and link your target against
`DccCompute::runtime` for C or `DccCompute::cpp` for C++17. Arrange the
application's runtime library search path or copy the shared library
beside the Windows application. The Rust implementation is behind a
counted UTF-8 C interface. The C++ header copies and releases every
owned result. A C caller must use the matched free function, including
on operation errors. Never pass a Rust struct across the boundary.

```cpp
#include "dcc_compute.hpp"
#include <iostream>

int main() {
    const auto result = dcc_compute::invoke(R"({"command":"capabilities"})");
    std::cout << result.json << '\n';
    return result.status;
}
```

Inspect `ok` before reading the report. Reported uncertainty, limits and
partial coverage still apply on success. For 64-bit integer IDs use the raw
JSON API in JavaScript with a lossless parser. Run subprocess calls off
the UI thread. No plugin launches by default. Explicit approval of a
pinned extension and its executable belongs to the embedding application.

## Optional extension host

When the Python client is selected, `python/extension.py` also provides
the out-of-process plugin host. Inspect a caller-approved package with
`python python/extension.py MANIFEST PIN`. To invoke, append the operation
and supply one JSON object on stdin. For a version 2 Node guest also
append `--node ABSOLUTE_NODE_EXECUTABLE`. For a version 2 native guest use
`--native`. Only explicitly reviewed code should run. The host does not
sandbox a guest or install an executable. Source examples and the pin
format are in `examples/extensions/README.md` in the full repository.

## Reviewed mesh file jobs

When `bundle.json` lists `lod_worker`, the package includes the file worker,
`python/dcc_lod_job.py` and host examples under `examples/maya` and
`examples/blender`. Use the same Python search path as in the client example.
Run a trusted worker with a review-enabled request and a new report path
outside the SDK directory.

```python
from dcc_lod_job import execute

receipt = execute(bundle / info["lod_worker"], request_path, report_path)
```

A failed review can leave a diagnostic report. Treat the job as successful
only when the call returns an accepted receipt. Keep executable selection
under the control of the host application. The examples do not install
plug-ins or provide the host applications.
