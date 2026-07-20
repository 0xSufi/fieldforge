# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_fullphys.json — full-physics throughput.

P1.2 item 6: the naive engine with EVERYTHING on — CPML(10) on all six
faces, materials, two wave-sampling ports with 401-frequency on-device
DFT — on a >=100 Mcell graded board-like grid. Gates:
  >= 60% of the bare naive kernel on the same node/size class, AND
  >= 10x the honest CPU baseline (openEMS EPYC sweep, 670 MC/s).

Per-step cost is measured marginally: wall(T(n1) - T(n0))/(n1 - n0)
across two solves, so grid setup/rasterization is excluded.

Usage: python3 validation/gen_p12_fullphys.py
"""
import ctypes
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pyff"))

OUT = REPO / "validation" / "reports"
REPORT = OUT / "p12_fullphys.json"
CPU_BASELINE_MCPS = 670.0     # validation/baselines.json openems-epyc-53M


def gpu_name():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                           "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip().splitlines()[0]


def graded(n_fine, d_fine, n_coarse, d_coarse, ratio=1.3):
    """Symmetric graded axis: coarse - transition - fine - transition."""
    trans = []
    d = d_fine
    while d < d_coarse * 0.999:
        d = min(d * ratio, d_coarse)
        trans.append(d)
    half = [d_coarse] * (n_coarse // 2) + trans[::-1] + [d_fine] * n_fine
    d_all = half + half[::-1]
    return np.concatenate([[0.0], np.cumsum(d_all)])


def big_board(target_mcells=100.0):
    """Wide microstrip on a large board, meshed to >=target_mcells."""
    from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort
    from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                            Polygon, Stackup, StackupLayer)

    NM = 1_000_000
    w, h, er, L = 3.0, 1.6, 4.3, 56.0
    t_cu = 0.035

    def rect(x0, y0, x1, y1):
        return Polygon(outline=((int(x0 * NM), int(y0 * NM)),
                                (int(x1 * NM), int(y0 * NM)),
                                (int(x1 * NM), int(y1 * NM)),
                                (int(x0 * NM), int(y1 * NM))))

    stack = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=er, loss_tangent=0.0, material="bench"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(t_cu * NM),
                     kicad_layer=34)))
    g = BoardGeometry(
        source="bench://fullphys", stackup=stack,
        copper=(CopperLayerGeometry("F.Cu",
                                    (rect(-L / 2, -w / 2, L / 2, w / 2),),
                                    net="SIG"),
                CopperLayerGeometry("B.Cu", (rect(-34, -26, 34, 26),),
                                    net="GND")),
        nets=("SIG", "GND"))

    # counts are per HALF-axis (the builder mirrors); ~647 x 518 x 322
    # = 108 Mcells, graded in every axis
    lx = graded(280, 0.1, 80, 0.3)
    lx -= lx[-1] / 2
    ly = graded(200, 0.1, 112, 0.3)
    ly -= ly[-1] / 2
    lz = graded(136, 0.05, 48, 0.3)
    lz -= lz[np.argmin(np.abs(lz - lz[-1] / 2))] - t_cu   # strip z on a line
    ports = [GpuPort(1, lx[0] + 4.0, 0.0, t_cu, t_cu + h, direction="+x",
                     width_mm=w),
             GpuPort(2, -(lx[0] + 4.0), 0.0, t_cu, t_cu + h, direction="-x",
                     width_mm=w)]
    # snap port x to the strip ends actually painted
    ports[0].x_mm, ports[1].x_mm = -L / 2, L / 2
    return FfdtdBoardSolver(g, list(lx), list(ly), list(lz), ports,
                            fmax_hz=6e9)


def main():
    subprocess.run(["cmake", "--build", str(REPO / "core" / "build"), "-j"],
                   check=True, capture_output=True)
    solver = big_board()
    nx, ny, nz = len(solver.lx), len(solver.ly), len(solver.lz)
    mcells = nx * ny * nz / 1e6
    print(f"grid {nx}x{ny}x{nz} = {mcells:.1f} Mcells", flush=True)
    assert mcells >= 100.0, "item-6 gate demands >=100 Mcells"

    timings = {}
    for n in (40, 240):
        t0 = time.perf_counter()
        solver.solve(excite=1, nsteps=n)
        timings[n] = time.perf_counter() - t0
        print(f"nsteps={n}: {timings[n]:.2f}s", flush=True)
    per_step = (timings[240] - timings[40]) / 200.0
    fullphys_mcps = mcells / per_step

    lib = ctypes.CDLL(str(REPO / "core" / "build" / "libffdtd.so"))
    lib.ff_yee3d_bench.restype = ctypes.c_double
    bare = max(lib.ff_yee3d_bench(nx, ny, nz, 30) for _ in range(2))

    entry = {
        "grid": [nx, ny, nz],
        "mcells": round(mcells, 1),
        "fullphys_mcps": round(fullphys_mcps, 0),
        "bare_naive_mcps_same_size": round(bare, 0),
        "fraction_of_bare": round(fullphys_mcps / bare, 3),
        "vs_cpu_baseline_670": round(fullphys_mcps / CPU_BASELINE_MCPS, 1),
        "pass_60pct_of_bare": bool(fullphys_mcps >= 0.6 * bare),
        "pass_10x_cpu": bool(fullphys_mcps >= 10 * CPU_BASELINE_MCPS),
        "physics": "CPML10 x6 faces + materials + 2 ports + 401-freq DFT",
        "generated_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
    }
    node = f"{gpu_name()} / {platform.node()}"
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {
        "id": "p12-fullphys",
        "title": "P1.2 full-physics throughput (naive engine, all features)",
        "gate": (">=60% of bare naive kernel at same size AND >=10x the "
                 "honest 670 MC/s CPU baseline, >=100 Mcell graded grid"),
        "nodes": {},
    }
    report["nodes"][node] = entry
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
