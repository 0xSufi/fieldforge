# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_march.{json,png} — z-march fused kernel.

Benches the LOCAL GPU (naive vs march, 256^3 and 512^3 when memory
allows) and runs the float64-reference correctness arbitration. Merges
into an existing report so dev-box and server runs accumulate per-node
entries.

Usage: python3 validation/gen_p12_march.py
"""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))

OUT = Path(__file__).resolve().parent / "reports"
REPORT = OUT / "p12_march.json"


def gpu_name():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                           "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip().splitlines()[0]


def correctness():
    from pyff.ffdtd import FF3D
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_march import FFMarch
    from pyff.yee_ref import yee_reference64

    def lines(n, at, f=1.25, cap=3.0):
        d, w = [], 1.0
        for i in range(n - 1):
            if i > at:
                w = min(w * f, cap)
            d.append(w)
        return np.concatenate([[0.0], np.cumsum(d)])

    nx, ny, nz, ns = 48, 40, 32, 120
    tab = grid_tables_from_lines(lines(nx, 30), lines(ny, 26), lines(nz, 20))
    wave = (np.sin(np.arange(ns) / 7.0) * np.hanning(ns)).astype(np.float32)
    src = (FF3D.EZ, 15, 13, 10, wave)
    m3 = np.zeros((nx, ny, nz), dtype=np.uint8)
    m3[20:34, 15:26, 8:14] = 1
    m3[10:14, 26:33, 18:24] = 2
    eps = np.array([1.0, 4.2, -1.0], dtype=np.float32)
    kap = np.array([0.0, 0.02, 0.0], dtype=np.float32)

    ref = yee_reference64(nx, ny, nz, tab, ns, src, m3, eps, kap)
    scale = max(float(np.abs(r).max()) for r in ref)
    out = {}
    for Eng, name in ((FF3D, "naive"), (FFMarch, "march")):
        s = Eng(nx, ny, nz)
        s.set_dt(tab.dt_norm)
        s.set_graded(tab.x.dual, tab.y.dual, tab.z.dual,
                     tab.x.primal, tab.y.primal, tab.z.primal)
        s.set_materials(np.ascontiguousarray(m3.transpose(2, 1, 0)).ravel(),
                        eps, kap)
        s.step(ns, src=src)
        w = max(float(np.max(np.abs(s.read(c).astype(np.float64) - ref[c])))
                for c in range(6)) / scale
        s.close()
        out[name] = w
    return out


def bench():
    from pyff.ffdtd import BUILD
    lib = ctypes.CDLL(str(BUILD / "libffdtd.so"))
    lib.ff_yee3d_bench.restype = ctypes.c_double
    lib.ff_march3d_bench.restype = ctypes.c_double
    free = int(subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"], capture_output=True,
        text=True).stdout.strip().splitlines()[0])
    sizes = [256] + ([512] if free > 9000 else [])
    rows = []
    for n in sizes:
        naive = max(float(lib.ff_yee3d_bench(n, n, n, 30)) for _ in range(3))
        march = max(float(lib.ff_march3d_bench(n, n, n, 30))
                    for _ in range(3))
        rows.append({"n": n, "naive_mcps": round(naive),
                     "march_mcps": round(march),
                     "ratio": round(march / naive, 3)})
    return rows


def main():
    from pyff.ffdtd import FfdtdUnavailable, load_lib
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1

    node = gpu_name()
    report = (json.loads(REPORT.read_text()) if REPORT.exists()
              else {"id": "p12_march",
                    "title": "P1.2 z-march fused kernel",
                    "gate": "3090: march >= 1.08x naive AND >= 10500 MC/s "
                            "@512^3 (measured-traffic ceiling 14.9 Gc/s at "
                            "63 B/cell; see docs/bandwidth-model.md)",
                    "traffic_ncu": {"bytes_per_cell": 63,
                                    "node": "RTX 3090, 256^3"},
                    "nodes": {}})
    report["nodes"][node] = {"correctness_vs_float64_ref": correctness(),
                             "bench": bench()}
    OUT.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels, naive_v, march_v = [], [], []
    for nname, e in report["nodes"].items():
        for row in e["bench"]:
            labels.append(f"{nname.split(',')[0]}\n{row['n']}^3")
            naive_v.append(row["naive_mcps"] / 1000)
            march_v.append(row["march_mcps"] / 1000)
    x = np.arange(len(labels))
    ax.bar(x - 0.2, naive_v, 0.4, label="naive pair")
    ax.bar(x + 0.2, march_v, 0.4, label="fused march")
    ax.axhline(14.9, color="r", ls="--", lw=1,
               label="traffic ceiling (3090)")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("Gcells/s")
    ax.legend(fontsize=7)
    ax.set_title("p12_march: fused z-march vs naive two-kernel", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "p12_march.png", dpi=110)
    print(json.dumps(report["nodes"][node], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
