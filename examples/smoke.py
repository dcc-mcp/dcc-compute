"""Run compiled examples through the local CLI and an actual MCP child."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

PROTOCOL = "2025-11-25"
EXAMPLES = Path(__file__).resolve().parent


def cli(binary, command, args=None):
    data = None if args is None else json.dumps(args, allow_nan=False).encode()
    p = subprocess.run([binary] + command, input=data, timeout=60,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode not in (0, 2):
        raise RuntimeError(p.stderr)
    receipt = json.loads(p.stdout if p.returncode == 0 else p.stderr)
    if receipt["ok"] != (p.returncode == 0):
        raise ValueError("CLI status disagrees with receipt")
    return receipt


def call(method, params, request_id=None):
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        message["id"] = request_id
    return json.dumps(message, allow_nan=False).encode() + b"\n"


def stable(response, op):
    if response["ok"]:
        for pointer in op["node"]["cache_exclude"]:
            if pointer != "/report/timings_ms":
                raise ValueError("Unexpected volatile field")
            timings = response["report"].pop("timings_ms")
            if any(value < 0 for value in timings.values()):
                raise ValueError("Invalid measurement")
    return response


def smoke(executable, expected, examples=EXAMPLES):
    examples = examples.resolve(strict=True)
    if sys.platform == "win32" and not executable.suffix:
        executable = executable.with_suffix(".exe")
    binary = str(executable.resolve(strict=True))
    entries = cli(binary, ["capabilities"])["report"]["operations"]
    features = {op["feature"] for op in entries}
    if expected is not None and features != set(expected):
        raise ValueError("Unexpected features: {}".format(sorted(features)))
    frames = [call("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                  "clientInfo": {"name": "cookbook", "version": "1"}}, 1),
              call("notifications/initialized", {}), call("tools/list", {}, 2)]
    checks = {}
    for op in entries:
        fixture = (examples / op["example"]).resolve(strict=True)
        fixture.relative_to(examples)
        before = fixture.read_bytes()
        for payload, ok in [(json.loads(before), True), ({}, False)]:
            result = cli(binary, [op["domain"], op["command"], "-"], payload)
            if result["ok"] != ok or (not ok and result["error_code"] != op["node"]["refusal"]["error_code"]):
                raise ValueError((op["command"], result))
            if op["tool"] is None:
                continue
            number = len(checks) + 3
            checks[number] = (op, stable(result, op))
            frames.append(call("tools/call", {"name": op["tool"], "arguments": payload}, number))
        if before != fixture.read_bytes():
            raise ValueError("Input changed")
    frames.append(call("tools/call", {"name": "not_registered", "arguments": {}}, 0))
    output = subprocess.run([binary, "mcp-serve"], input=b"".join(frames), timeout=90,
                            stdout=subprocess.PIPE, check=True).stdout
    replies = [json.loads(line) for line in output.splitlines()]
    answers = {reply["id"]: reply for reply in replies}
    if len(answers) != len(replies) or set(answers) != {0, 1, 2, *checks}:
        raise ValueError("Missing, extra or duplicate responses")
    if (answers[1]["result"]["protocolVersion"] != PROTOCOL
            or answers[0]["error"]["code"] != -32602):
        raise ValueError("Initialization or refusal mismatch")
    tools = answers[2]["result"]["tools"]
    actual = {t["name"]: t for t in tools}
    if len(actual) != len(tools) or set(actual) != {op["tool"] for op in entries if op["tool"]}:
        raise ValueError("MCP discovery disagrees with the compiled registry")
    for number, (op, expected_result) in checks.items():
        tool = actual[op["tool"]]
        result = answers[number]["result"]
        transport = result["structuredContent"]
        if (not tool["annotations"]["readOnlyHint"]
                or tool["inputSchema"] != op["input_schema"]
                or tool["_meta"]["dcc-compute/node"] != op["node"]
                or result["isError"] != (not expected_result["ok"])
                or json.loads(result["content"][0]["text"]) != transport
                or stable(transport, op) != expected_result):
            raise ValueError("Transport mismatch for " + op["command"])
    print(json.dumps({"features": sorted(features), "operations": len(entries),
                      "mcp_tools": len(tools), "checked_mcp_calls": len(checks)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--features", nargs="*")
    parser.add_argument("--examples", type=Path, default=EXAMPLES)
    args = parser.parse_args()
    smoke(args.binary, args.features, args.examples)
