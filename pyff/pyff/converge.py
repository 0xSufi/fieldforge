# SPDX-License-Identifier: Apache-2.0
"""Auto-convergence loop (P2 kickoff - the crown-jewel primitive).

Solve a case at successive mesh refinements (res_scale *= 1.5) until
the |S| dB column changes by less than tol between levels; report the
achieved bound. This is what the GPU speedup is FOR: each level is
seconds, so convergence-to-tolerance becomes a default workflow instead
of a luxury.

The reported bound = 2x the last level-to-level delta (documented
safety factor: the true remaining error of a first-order-converging
quantity is ~ the last delta; 2x keeps the claim conservative).
"""

from __future__ import annotations

import time

import numpy as np


def s_column_db(solver, excites, nsteps):
    """|S| dB matrix column(s) from excitation 1 (representative and
    cheap; full-matrix convergence tracks the column in practice)."""
    from .ffdtd_solver import s_matrix
    results = [solver.solve(excite=e, nsteps=nsteps) for e in excites]
    freq, s = s_matrix(results)
    return freq, 20 * np.log10(np.abs(s[:, :, 0]) + 1e-15)


def converge(case_fn, tol_db=0.1, max_levels=4, band=(0.5e9, 3e9),
             live_floor_db=-40.0, progress=print):
    """case_fn(res_scale) -> CanonCase. Returns a result dict."""
    levels = []
    prev = None
    t_start = time.time()
    for lvl in range(max_levels):
        scale = 1.5 ** lvl
        t0 = time.time()
        case = case_fn(res_scale=scale)
        nx, ny, nz = (len(case.spec.grid_x), len(case.spec.grid_y),
                      len(case.spec.grid_z))
        freq, sdb = s_column_db(case.solver, case.excites, case.nsteps)
        wall = time.time() - t0
        sel = (freq >= band[0]) & (freq <= band[1])
        entry = {"level": lvl, "res_scale": round(scale, 3),
                 "grid": [nx, ny, nz], "cells": nx * ny * nz,
                 "wall_s": round(wall, 1)}
        if prev is not None:
            live = (sdb[sel] > live_floor_db) & (prev[sel] > live_floor_db)
            delta = (float(np.max(np.abs(sdb[sel][live]
                                         - prev[sel][live])))
                     if live.any() else 0.0)
            entry["delta_db"] = round(delta, 4)
            progress(f"  L{lvl}: {nx}x{ny}x{nz} "
                     f"delta {delta:.3f} dB ({wall:.0f}s)")
        else:
            progress(f"  L0: {nx}x{ny}x{nz} ({wall:.0f}s)")
        levels.append(entry)
        if prev is not None and entry["delta_db"] < tol_db:
            return {"converged": True, "levels": levels,
                    "bound_db": round(2 * entry["delta_db"], 4),
                    "tol_db": tol_db,
                    "total_wall_s": round(time.time() - t_start, 1)}
        prev = sdb
    return {"converged": False, "levels": levels,
            "bound_db": None, "tol_db": tol_db,
            "total_wall_s": round(time.time() - t_start, 1),
            "diagnostic": "did not converge within max_levels; last "
                          f"delta {levels[-1].get('delta_db')} dB - "
                          "inspect the geometry feature driving it "
                          "(ff-view the finest level)"}
