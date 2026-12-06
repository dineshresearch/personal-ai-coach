from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import time
import uuid
from pathlib import Path

import httpx


def summary(values):
    ordered = sorted(values)
    return {"n": len(values), "p50_ms": round(statistics.median(values), 2),
            "p95_ms": round(ordered[math.ceil(len(ordered) * .95) - 1], 2),
            "max_ms": round(max(values), 2)}


def peak_memory(pid):
    if os.name != "nt" or not pid:
        return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    handle = kernel.OpenProcess(0x410, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), "Cannot read server process memory")
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "Cannot read memory counters")
        return {"peak_working_set_mib": round(counters.PeakWorkingSetSize / 2**20, 2),
                "working_set_mib": round(counters.WorkingSetSize / 2**20, 2), "scope": "API server process lifetime; excludes browser"}
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--out", default="out/interactive-performance.json")
    args = parser.parse_args()
    reads, activity, completion = {}, [], []
    with httpx.Client(base_url=args.base, trust_env=False, timeout=60, headers={"X-Coach-Client": "local-ui"}) as client:
        day = client.get("/api/v1/capabilities").json()["default_date"]
        if not client.get("/api/v1/context", params={"date": day}).json()["quality"]["simulated"]:
            raise ValueError("Performance runs require an isolated synthetic demo")
        for endpoint in ("/capabilities", "/context?date=" + day, "/reports/weekly?date=" + day):
            times = []
            for _ in range(30):
                start = time.perf_counter()
                response = client.get("/api/v1" + endpoint)
                response.raise_for_status()
                times.append((time.perf_counter() - start) * 1000)
            reads[endpoint] = summary(times)
        for mode in ("instant", "thinking"):
            first, end = [], []
            for _ in range(20):
                started = time.perf_counter()
                response = client.post("/api/v1/runs", headers={"Idempotency-Key": uuid.uuid4().hex},
                                       json={"message": "Create a balanced plan", "task": "plan", "date": day, "mode": mode})
                response.raise_for_status()
                run_id = response.json()["id"]
                seqs = []
                with client.stream("GET", "/api/v1/runs/" + run_id + "/events") as stream:
                    stream.raise_for_status()
                    for line in stream.iter_lines():
                        if line.startswith("data: "):
                            event = json.loads(line[6:])
                            if not seqs:
                                first.append((time.perf_counter() - started) * 1000)
                            seqs.append(event["seq"])
                result = client.get("/api/v1/runs/" + run_id).json()
                assert result["status"] == "completed", result["error"]
                assert seqs == list(range(1, max(seqs) + 1))
                end.append((time.perf_counter() - started) * 1000)
            activity.append({"mode": mode, **summary(first)})
            completion.append({"mode": mode, **summary(end)})
    report = {"environment": platform.platform(), "python": platform.python_version(), "logical_cpus": os.cpu_count(),
              "load": "one sequential HTTP client; warm local server; no concurrent pytest/eval/sim/browser",
              "read_latency": reads, "first_durable_activity": activity, "completion": completion,
              "memory": peak_memory(args.pid), "cost_kind": "simulated", "billed_usd": 0,
              "ttft": "not applicable: no token streaming or live provider"}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
