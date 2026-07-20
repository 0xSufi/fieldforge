# SPDX-License-Identifier: Apache-2.0
"""P1.5 V2 gate: live render fps during a >=5 Mcell solve.

Usage: python3 validation/gen_p15_live.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"


def main():
    from pyff.cpml import apply_cpml
    from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.liveview import bench_live
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1

    nx, ny, nz = 1000, 160, 40            # 6.4 Mcells
    lines = [np.arange(n, dtype=float) * 0.1 for n in (nx, ny, nz)]
    tab = grid_tables_from_lines(*lines)
    sim = FF3D(nx, ny, nz)
    sim.set_dt(tab.dt_norm)
    mat = np.zeros((nz, ny, nx), np.uint8)
    mat[3:8, :, :] = 1
    mat[8, 74:86, :] = 2
    sim.set_materials(mat.ravel(), np.array([1.0, 4.3, -1.0], np.float32))
    apply_cpml(sim, tab, depths=(12, 12, 12, 12, 0, 12))
    ns = 6000
    tt = np.arange(ns)
    dt = tab.dt_norm
    tu = 0.1 / 299792458000.0
    fcn, bwn = 1.05e10 * tu, 1.9e10 * tu
    t0 = 3.2 / bwn
    src = (np.exp(-(((tt * dt - t0) * bwn / 2) ** 2))
           * np.sin(2 * np.pi * fcn * tt * dt)).astype(np.float32)
    state = {"t": 0}

    def step_fn(n):
        w = src[state["t"]:state["t"] + n]
        if len(w) < n:
            w = np.zeros(n, dtype=np.float32)
        sim.step(n, src=(FF3D.EZ, 200, 80, 5, w))
        state["t"] += n

    fps_total, fps_render = bench_live(sim, step_fn, nframes=60,
                                       steps_per_frame=50, w=960, h=640,
                                       pec_id=2, elev=28.0, dist=1.5,
                                       emax=0.03)
    sim.close()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()[0]
    report = {
        "id": "p15_live",
        "title": "P1.5 V2 live viewer - CUDA raymarch during solve",
        "hardware": gpu,
        "cells": nx * ny * nz,
        "steps_per_frame": 50,
        "fps_solve_plus_render": round(fps_total, 1),
        "fps_render_only": round(fps_render, 1),
        "gate": {"min_fps": 10.0,
                 "pass": bool(fps_total >= 10.0)},
        "design": "no GL interop: raymarch |E| + opaque copper straight "
                  "from live device fields; only w*h*4 B RGBA copies "
                  "out per frame",
        "all_pass": bool(fps_total >= 10.0),
    }
    (R / "p15_live.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
