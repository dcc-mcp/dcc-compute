// Node.js 18+ consumer using the stable CLI JSON contract.
// This keeps Node deployment independent of a platform-specific native addon.
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";

if (process.argv.length !== 4) {
  console.error("usage: node consumer.mjs <dcc-compute-path> <fixture-json-path>");
  process.exit(2);
}

const [binary, fixture] = process.argv.slice(2);
const result = spawnSync(binary, ["mesh", "inspect", fixture], {
  encoding: "utf8",
  windowsHide: true,
});

if (result.error) {
  console.error(result.error.message);
  process.exit(3);
}

const output = (result.stdout || "").trim();
if (output.length === 0) {
  process.stderr.write(result.stderr || "dcc-compute returned no JSON\n");
  process.exit(result.status || 4);
}

// Parse and re-emit the typed envelope so callers get a JSON value rather than
// a shell-specific text stream. The kernel remains the Rust implementation
// behind the CLI.
process.stdout.write(`${JSON.stringify(JSON.parse(output))}\n`);
process.exit(result.status ?? 0);
