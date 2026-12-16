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


def s_column_lin(solver, excites, nsteps):
    """|S| LINEAR column from excitation 1. Linear, not dB: near nulls
    and matched-port S11, dB deltas explode on sub-percent frequency
    shifts between meshes (measured 15-48 dB fake deltas in v0) while
    linear values move by ~the feature depth."""
    from .ffdtd_solver import s_matrix
    results = [solver.solve(excite=e, nsteps=nsteps) for e in excites]
    freq, s = s_matrix(results)
    return freq, np.abs(s[:, :, 0])


def _dt_s(spec):
    from .ffdtd_driver import grid_tables_from_lines
    return grid_tables_from_lines(spec.grid_x, spec.grid_y,
                                  spec.grid_z).dt_seconds


def ladder(eval_level, n_levels, tol_lin=0.03, band=(0.5e9, 3e9),
           escalate_max=None, escalate_if_below=None, progress=print):
    """THE shared refinement-ladder core (single source of truth - the
    gauntlet's inline copy of this logic bit twice: the dB/fixed-nsteps
    bugs and a stale-collector re-read both hid inside it).

    eval_level(lvl) -> {"freq": array, "slin": column array, **meta};
    meta keys are copied into the level record. Stops when the banded
    max |delta| drops below tol_lin (bound = 2x last delta), optionally
    gating the DEEPEST level behind escalate_if_below: slow tails
    escalate, garbage does not.
    """
    levels = []
    prev = None
    t_start = time.time()
    for lvl in range(n_levels):
        t0 = time.time()
        out = eval_level(lvl)
        freq, slin = out.pop("freq"), out.pop("slin")
        wall = time.time() - t0
        sel = (np.asarray(freq) >= band[0]) & (np.asarray(freq) <= band[1])
        entry = {"level": lvl, "wall_s": round(wall, 1), **out}
        if prev is not None:
            delta = float(np.max(np.abs(slin[sel] - prev[sel])))
            entry["delta_lin"] = round(delta, 5)
            progress(f"  L{lvl}: delta {delta:.4f} ({wall:.0f}s)")
        else:
            progress(f"  L0 ({wall:.0f}s)")
        levels.append(entry)
        if prev is not None and entry["delta_lin"] < tol_lin:
            return {"converged": True, "levels": levels,
                    "bound_lin": round(2 * entry["delta_lin"], 5),
                    "tol_lin": tol_lin,
                    "total_wall_s": round(time.time() - t_start, 1)}
        if (escalate_max is not None and lvl == escalate_max - 1
                and prev is not None
                and entry["delta_lin"] >= escalate_if_below):
            break                       # deepest level is not worth it
        prev = slin
    return {"converged": False, "levels": levels,
            "bound_lin": None, "tol_lin": tol_lin,
            "total_wall_s": round(time.time() - t_start, 1),
            "diagnostic": "did not converge within max_levels; last "
                          f"delta {levels[-1].get('delta_lin')} - "
                          "inspect the driving feature "
                          "(ff-view the finest level)"}


def converge(case_fn, tol_lin=0.03, max_levels=4, band=(0.5e9, 3e9),
             progress=print):
    """case_fn(res_scale) -> CanonCase. Returns a result dict.

    nsteps is PHYSICAL-TIME matched across levels (finer mesh -> finer
    dt -> more steps): comparing an under-settled fine solve against a
    settled coarse one measured fake 15-48 dB deltas in v0."""
    dt0 = [None]

    def eval_level(lvl):
        case = case_fn(res_scale=1.5 ** lvl)
        dts = _dt_s(case.spec)
        if dt0[0] is None:
            dt0[0] = dts
        nsteps = int(case.nsteps * dt0[0] / dts + 0.5)
        nx, ny, nz = (len(case.spec.grid_x), len(case.spec.grid_y),
                      len(case.spec.grid_z))
        freq, slin = s_column_lin(case.solver, case.excites, nsteps)
        return {"freq": freq, "slin": slin,
                "res_scale": round(1.5 ** lvl, 3), "grid": [nx, ny, nz],
                "cells": nx * ny * nz, "nsteps": nsteps}

    return ladder(eval_level, max_levels, tol_lin=tol_lin, band=band,
                  progress=progress)
