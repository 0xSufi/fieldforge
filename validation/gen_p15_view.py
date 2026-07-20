# SPDX-License-Identifier: Apache-2.0
"""P1.5 V1 demo + report: MSL pulse propagation dumped and rendered.

Runs the msl_sibc microstrip (SIBC v2 hybrid copper, CPML) for ~3000
steps, snapshots every 150, renders a still + a time-scrub GIF with
ff-view, and writes validation/reports/p15_view.json.

Usage: python3 validation/gen_p15_view.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))

R = Path(__file__).resolve().parent / "reports"
FRAMES = R / "p15_view_demo"


def main():
    import ctypes

    from pyff.cpml import apply_cpml
    from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib, _fp
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_sibc import Sibc2GPU, SibcGPU
    from pyff.fielddump import SeriesDumper
    from pyff.sibc import fit_sibc
    import pyff.msl_sibc as MM

    try:
        lib = load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1

    nx = 700  # shorter than the alpha harness - this is a viz demo
    NY, NZ = MM.NY, MM.NZ
    lines = [np.arange(n, dtype=float) * MM.SCALE for n in (nx, NY, NZ)]
    tab = grid_tables_from_lines(*lines)
    sim = FF3D(nx, NY, NZ)
    sim.set_dt(tab.dt_norm)
    yc = NY // 2
    y0, y1 = yc - MM.W_CELLS // 2, yc + MM.W_CELLS // 2
    mat = np.zeros((NZ, NY, nx), dtype=np.uint8)
    mat[MM.K_GND + 1:MM.K_STRIP, :, :] = 1
    sim.set_materials(mat.ravel(), np.array([1.0, MM.EPS_R], np.float32))
    apply_cpml(sim, tab, depths=(12, 12, 12, 12, 0, 12))
    mask = np.zeros((nx, NY, NZ), dtype=bool)
    mask[:, :, MM.K_GND] = True
    mask[:, y0:y1, MM.K_STRIP] = True
    pin = SibcGPU(sim, tab, fit_sibc(MM.SIGMA * 1e12, 5e8, 3e10,
                                     MM.SCALE, 8), mask)
    damp = Sibc2GPU(sim, tab, fit_sibc(MM.SIGMA, 5e8, 3e10, MM.SCALE, 8),
                    mask)

    strip_mask = np.zeros((nx, NY), dtype=bool)
    strip_mask[:, y0:y1] = True
    gnd_mask = np.ones((nx, NY), dtype=bool)
    sheets = [{"name": "strip", "k": MM.K_STRIP, "mask": strip_mask},
              {"name": "gnd", "k": MM.K_GND, "mask": gnd_mask}]
    dumper = SeriesDumper(sim, tab, FRAMES, every=150, sheets=sheets,
                          meta={"case": "msl_sibc_demo", "pec_id": 2})

    ns, every = 3000, 150
    dt = tab.dt_norm
    tu = MM.SCALE / MM.C0
    tt = np.arange(ns)
    fcn, bwn = 1.05e10 * tu, 1.9e10 * tu
    t0 = 3.2 / bwn
    src = (np.exp(-(((tt * dt - t0) * bwn / 2) ** 2))
           * np.sin(2 * np.pi * fcn * tt * dt)).astype(np.float32)
    t_start = time.time()
    for blk in range(ns // every):
        w = np.ascontiguousarray(src[blk * every:(blk + 1) * every])
        for q in range(every):
            sim.step(1, src=(FF3D.EZ, 150, yc, MM.K_GND + 3, w[q:q + 1]))
            assert lib.ff_sibc2_apply(damp.ctx) == 0
            assert lib.ff_sibc_apply(pin.ctx) == 0
        dumper.snap()
    t_run = time.time() - t_start
    sim.close()
    pin.close()
    damp.close()

    env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent
                             / "pyff")}
    import os
    env = {**os.environ, **env}
    t0v = time.time()
    subprocess.run([sys.executable, "-m", "pyff.ffview",
                    str(FRAMES / "frame_00010.h5"), "--screenshot",
                    str(R / "p15_view.png")], check=True, env=env)
    subprocess.run([sys.executable, "-m", "pyff.ffview", str(FRAMES),
                    "--gif", str(R / "p15_view.gif"),
                    "--frame-every", "1"], check=True, env=env)
    t_render = time.time() - t0v

    report = {
        "id": "p15_view",
        "title": "P1.5 V1 field viewer - MSL pulse demo",
        "frames": dumper.n,
        "cells": nx * NY * NZ,
        "wallclock_s": {"solve+dump": round(t_run, 1),
                        "render": round(t_render, 1)},
        "views": ["Emag slice", "Emag isosurface", "Poynting streamlines",
                  "Js heatmap on strip+ground (SIBC)", "time-scrub GIF"],
        "one_command": "python3 -m pyff.ffview "
                       "validation/reports/p15_view_demo/",
        "all_pass": bool((R / "p15_view.png").exists()
                         and (R / "p15_view.gif").exists()
                         and dumper.n >= 15),
    }
    (R / "p15_view.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
