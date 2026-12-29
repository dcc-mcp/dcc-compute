"""Measure a trusted JSON fixture through the compiled ABI in a fresh process."""
import ctypes
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from dcc_compute import Compute


def peak_bytes():
    if sys.platform == "win32":
        from ctypes import wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = w.HANDLE
        read = ctypes.windll.psapi.GetProcessMemoryInfo
        read.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
        result = Counters()
        result.cb = ctypes.sizeof(result)
        if not read(current(), ctypes.byref(result), result.cb):
            raise ctypes.WinError()
        return result.peak
    import resource
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size if sys.platform == "darwin" else size * 1024


def main(library, domain, command, fixture, count="200"):
    n = int(count)
    if not 1 <= n <= 10000:
        raise ValueError("Expected 1 to 10000 samples")
    sdk = Compute(library)
    request = json.loads(Path(fixture).read_text(encoding="utf-8"))
    first = sdk.invoke(domain, command, request)
    if not first["ok"]:
        raise ValueError(first)
    ticks = []
    for _ in range(n):
        start = time.perf_counter_ns()
        result = sdk.invoke(domain, command, request)
        ticks.append((time.perf_counter_ns() - start) / 1000)
        if result != first:
            raise ValueError("Non-identical result. Use a kernel-specific benchmark.")
    ticks.sort()
    print(json.dumps(dict(domain=domain, command=command, samples=n,
                          p50_us=ticks[math.ceil(n * .5) - 1],
                          p95_us=ticks[math.ceil(n * .95) - 1],
                          peak_process_bytes=peak_bytes())))


if __name__ == "__main__":
    main(*sys.argv[1:])
