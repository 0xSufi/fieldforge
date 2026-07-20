# SPDX-License-Identifier: Apache-2.0
"""P1.1 benchmark suite: ffdtd cells/s vs grid size + graded penalty.

Run on each node (benches the LOCAL GPU) - results merge into one report:
    python validation/report_ffdtd_bench.py --label "RTX 3090 (sm_86)"
    python validation/report_ffdtd_bench.py --label "P5000 (sm_61)"
    python validation/report_ffdtd_bench.py --plot     # render + verdict

Gates (ROADMAP P1.1): >=2200 MC/s on one RTX 3090 at >=100M cells;
graded-grid penalty <=20%.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))
OUT = REPO / "validation" / "reports" / "p11_bench.json"
PNG = REPO / "validation" / "reports" / "p11_bench.png"

SIZES = [(96, 50), (128, 100), (192, 60), (256, 40), (384, 20), (512, 10)]
TARGET_MCPS = 2200.0
BW_MODEL_B_PER_CELL = 36.0


def gpu_name() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        return "unknown GPU"


def bench_local(label: str) -> dict:
    lib = ctypes.CDLL(str(REPO / "core" / "build" / "libffdtd.so"))
    lib.ff_yee3d_bench.restype = ctypes.c_double
    lib.ff_yee3d_create.restype = ctypes.c_int
    lib.ff_yee3d_set_dt.restype = ctypes.c_int
    lib.ff_yee3d_set_graded.restype = ctypes.c_int
    lib.ff_yee3d_step.restype = ctypes.c_int

    entry = {"label": label, "gpu": gpu_name(),
             "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "kernel": "naive grid-stride (update_h + update_e per step)",
             "sizes": []}
    mem_free = 0
    try:
        import re
        sm = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                             "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=20)
        mem_free = int(sm.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        pass

    for n, steps in SIZES:
        need_mb = 6 * (n ** 3) * 4 / 1e6 * 1.1
        if mem_free and need_mb > mem_free:
            entry["sizes"].append({"n": n, "cells": n ** 3, "skipped": "VRAM"})
            continue
        mcps = lib.ff_yee3d_bench(n, n, n, steps)
        entry["sizes"].append({"n": n, "cells": n ** 3,
                               "mcells_per_s": round(mcps, 1),
                               "eff_bytes_per_cell": None})
        print(f"{label}: {n}^3 ({n ** 3 / 1e6:.0f}M) -> {mcps:.0f} MC/s")

    # graded penalty at ~the largest size that fits, through the REAL
    # SimSpec pathway: pyff.mesh graded lines (smoothness<=1.5) ->
    # grid_tables_from_lines -> kernel tables (the P1.1 DoD case)
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.mesh import smooth_mesh_lines

    n_target = max(s["n"] for s in entry["sizes"] if "mcells_per_s" in s)

    def graded_axis(n_goal):
        # fine clusters (trace-edge-like) inside a large span; length tuned
        # by scaling the domain until the line count is close to n_goal
        span = n_goal * 0.7
        for _ in range(20):
            fixed = [0.0, 0.02 * span, 0.021 * span, 0.5 * span,
                     0.502 * span, span]
            lines = smooth_mesh_lines(fixed, max_res=1.0, ratio=1.5)
            if len(lines) >= n_goal:
                return np.asarray(lines[:n_goal], dtype=float)
            span *= 1.15
        raise RuntimeError("axis generation failed")

    lx = graded_axis(n_target)
    ly = graded_axis(n_target)
    lz = graded_axis(n_target)
    t = grid_tables_from_lines(lx, ly, lz, courant=0.9)
    n = n_target
    steps = dict(SIZES)[n]
    ctx = ctypes.c_void_p()
    assert lib.ff_yee3d_create(ctypes.byref(ctx), n, n, n,
                               ctypes.c_float(0.9), 0, 0, 0) == 0
    assert lib.ff_yee3d_set_dt(ctx, ctypes.c_float(t.dt_norm)) == 0

    def arr(a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    assert lib.ff_yee3d_set_graded(
        ctx, arr(t.x.dual), arr(t.y.dual), arr(t.z.dual),
        arr(t.x.primal), arr(t.y.primal), arr(t.z.primal)) == 0
    lib.ff_yee3d_step(ctx, 8, -1, -1, -1, -1, None)
    t0 = time.perf_counter()
    lib.ff_yee3d_step(ctx, steps, -1, -1, -1, -1, None)
    dtw = time.perf_counter() - t0
    lib.ff_yee3d_destroy(ctx)
    graded = n ** 3 * steps / dtw / 1e6
    uniform = next(s["mcells_per_s"] for s in entry["sizes"] if s["n"] == n)
    entry["graded"] = {"n": n, "cells": n ** 3,
                       "pathway": "pyff.mesh smooth_mesh_lines -> "
                                  "grid_tables_from_lines (SimSpec pathway)",
                       "mcells_per_s": round(graded, 1),
                       "penalty_pct": round(100 * (1 - graded / uniform), 1)}
    print(f"{label}: graded(simspec-pathway) {n}^3 -> {graded:.0f} MC/s "
          f"(penalty {entry['graded']['penalty_pct']}%)")
    return entry


def merge(entry: dict) -> dict:
    data = json.loads(OUT.read_text()) if OUT.exists() else {
        "report": "p11_bench", "target_mcells_per_s": TARGET_MCPS,
        "cpu_baseline_mcells_per_s": 219.3,
        "bandwidth_model_bytes_per_cell": BW_MODEL_B_PER_CELL, "nodes": {}}
    data["nodes"][entry["label"]] = entry
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    return data


def plot() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(OUT.read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    bw = {"3090": 936.0, "P5000": 288.0}
    verdict = {}
    for label, e in data["nodes"].items():
        pts = [(s["cells"], s["mcells_per_s"]) for s in e["sizes"]
               if "mcells_per_s" in s]
        cells, mcps = zip(*pts)
        ax1.plot(np.array(cells) / 1e6, mcps, "o-", label=f"{label}")
        peak_bw = next((v for k, v in bw.items() if k in e["gpu"] or k in label), None)
        if peak_bw:
            eff = [peak_bw * 1e3 / m for m in mcps]  # bytes/cell achieved
            ax2.plot(np.array(cells) / 1e6, eff, "o-", label=label)
        big = [m for c, m in pts if c >= 100e6]
        if big and ("3090" in e["gpu"] or "3090" in label):
            verdict["mcps_3090_100M"] = max(big)
    ax1.axhline(data["target_mcells_per_s"], color="r", ls="--",
                label=f"target {data['target_mcells_per_s']:.0f}")
    ax1.axhline(data["cpu_baseline_mcells_per_s"], color="gray", ls=":",
                label="CPU baseline (EPYC 8t)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("cells (M)")
    ax1.set_ylabel("MCells/s")
    ax1.set_title("ffdtd throughput")
    ax1.legend(fontsize=8)
    ax2.axhline(BW_MODEL_B_PER_CELL, color="g", ls="--",
                label="36 B/cell tuned-kernel model")
    ax2.set_xscale("log")
    ax2.set_xlabel("cells (M)")
    ax2.set_ylabel("achieved bytes/cell-update")
    ax2.set_title("effective memory traffic (peak-BW / throughput)")
    ax2.legend(fontsize=8)
    for a in (ax1, ax2):
        a.grid(alpha=0.3, which="both")
    fig.suptitle("P1.1 ffdtd benchmark (naive kernel)")
    fig.tight_layout()
    fig.savefig(PNG, dpi=140)

    ok = verdict.get("mcps_3090_100M", 0) >= data["target_mcells_per_s"]
    graded_ok = all(e.get("graded", {}).get("penalty_pct", 0) <= 20
                    for e in data["nodes"].values())
    data["verdict"] = {
        **verdict,
        "target_met_3090_100M": bool(ok),
        "speedup_vs_cpu_baseline": round(
            verdict.get("mcps_3090_100M", 0) / data["cpu_baseline_mcells_per_s"], 1),
        "graded_penalty_le_20pct": bool(graded_ok),
        "pass": bool(ok and graded_ok),
        "plot": PNG.name,
    }
    OUT.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["verdict"], indent=1))
    return 0 if data["verdict"]["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if args.label:
        merge(bench_local(args.label))
    if args.plot:
        return plot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
