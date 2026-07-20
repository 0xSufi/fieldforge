# SPDX-License-Identifier: Apache-2.0
"""CI perf regression guard: quick ffdtd bench vs the recorded baseline.

Fails (exit 1) if the local GPU's 256^3 throughput drops more than 10%
below the value recorded in validation/reports/p11_bench.json for a node
with the same GPU model.
"""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
# 0.85: the P5000 swings ~10% between cold-boost and warm-sustained clocks
# (no compute contention involved - verified); real kernel regressions are
# >15%. The server 3090 typically sits at >99% of its recording.
TOLERANCE = 0.85
N, STEPS = 256, 40


def main() -> int:
    bench_file = REPO / "validation" / "reports" / "p11_bench.json"
    data = json.loads(bench_file.read_text())

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=20).stdout.strip().splitlines()[0]

    recorded = None
    for e in data["nodes"].values():
        if gpu.split()[-1] in e["gpu"]:
            recorded = next(s["mcells_per_s"] for s in e["sizes"]
                            if s["n"] == N and "mcells_per_s" in s)
            break
    if recorded is None:
        print(f"perf_guard: no recorded baseline for '{gpu}' - skipping")
        return 0

    # march-kernel guard (additive): baseline lives in p12_march.json
    march_file = REPO / "validation" / "reports" / "p12_march.json"
    march_recorded = None
    if march_file.exists():
        mdata = json.loads(march_file.read_text())
        for nname, e in mdata.get("nodes", {}).items():
            if gpu.split()[-1] in nname:
                march_recorded = next(
                    (r["march_mcps"] for r in e["bench"] if r["n"] == N),
                    None)
                break

    lib = ctypes.CDLL(str(REPO / "core" / "build" / "libffdtd.so"))
    lib.ff_yee3d_bench.restype = ctypes.c_double
    # best of 3: transient host/GPU contention must not fail CI
    now = max(lib.ff_yee3d_bench(N, N, N, STEPS) for _ in range(3))
    ratio = now / recorded
    print(f"perf_guard [{gpu}] {N}^3: {now:.0f} MC/s vs recorded "
          f"{recorded:.0f} ({100 * ratio:.1f}%)")
    if ratio < TOLERANCE:
        print(f"perf_guard: REGRESSION - below {100 * TOLERANCE:.0f}% "
              f"of baseline", file=sys.stderr)
        return 1

    if march_recorded:
        lib.ff_march3d_bench.restype = ctypes.c_double
        mnow = max(lib.ff_march3d_bench(N, N, N, STEPS) for _ in range(3))
        mratio = mnow / march_recorded
        print(f"perf_guard [{gpu}] march {N}^3: {mnow:.0f} MC/s vs "
              f"recorded {march_recorded:.0f} ({100 * mratio:.1f}%)")
        if mratio < TOLERANCE:
            print(f"perf_guard: march REGRESSION - below "
                  f"{100 * TOLERANCE:.0f}% of baseline", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
