import { spawnSync } from "node:child_process";
import { resolve } from "node:path";

// The raw form preserves decimal integer strings in JSON beyond 2^53.
// Do not pass untrusted executable paths. No shell or PATH search is used.
export function invokeRaw(binary, domain, command, json) {
  if (typeof domain !== "string" || typeof command !== "string" ||
      !/^[a-z][a-z0-9-]*$/.test(domain) || !/^[a-z][a-z0-9-]*$/.test(command))
    throw new TypeError("Expected a domain and operation");
  if (typeof json !== "string" || Buffer.byteLength(json) > 16 * 1024 * 1024)
    throw new RangeError("Expected at most 16 MiB of JSON");
  return run(binary, [domain, command, "-"], json);
}

function run(binary, args, input) {
  const child = spawnSync(resolve(binary), args, {
    input, encoding: "utf8", windowsHide: true, timeout: 30000,
    maxBuffer: 64 * 1024 * 1024,
  });
  if (child.error) throw child.error;
  if (![0, 2].includes(child.status))
    throw new Error(`Compute terminated (${child.signal ?? child.status})`);
  const raw = (child.status === 0 ? child.stdout : child.stderr).trim();
  if (JSON.parse(raw).ok !== (child.status === 0)) throw new Error("Invalid Compute response");
  return raw;
}

export function capabilities(binary) {
  return JSON.parse(run(binary, ["capabilities"], "")).report;
}

export function invoke(binary, domain, command, args) {
  const payload = JSON.stringify(args, (_, value) => {
    if (typeof value === "number" && (!Number.isFinite(value) ||
        (Number.isInteger(value) && !Number.isSafeInteger(value))))
      throw new RangeError("Invalid or unsafe numeric input. Use invokeRaw for 64-bit IDs.");
    return value;
  });
  return JSON.parse(invokeRaw(binary, domain, command, payload));
}
