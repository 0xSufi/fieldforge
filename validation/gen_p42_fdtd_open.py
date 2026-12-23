# SPDX-License-Identifier: Apache-2.0
"""GPU FDTD on the board path: an absorber that absorbs
-> reports/p42_fdtd_open.json.

The board path reported S-parameters 3-6 % non-passive in band. Causes,
largest first:
 1. The CPML's CFS corner was fixed per smallest cell (alpha_max = 0.2):
    270 GHz on a 0.035 mm cell. In band the slab stretched space instead
    of absorbing - reflection -0.3 dB at 1.2 GHz (tests/
    test_cpml_params.py). Every board sat in a metal box and rang.
 2. The CPML took its 10 cells from inside the board mesh, starting
    0.12 mm from the trace below and covering the ground plane's rim.
 3. A fixed 40000 steps cut the ringing off mid-way. That truncation is
    what showed up as non-passivity; the error was there regardless.

Two lossless ~50 ohm microstrips (20 and 40 mm), each solved as
  old        as shipped until 2026-12
  old_long   same, 400000 steps: looks passive, still wrong
  corner     cause 1 fixed alone (board mesh as it was)
  product    the board path's grid and stop rule as they are now
  reference  one wavelength of air at f_max, 12-cell absorber
compared over 0.2-1.0 f_max (the band the quality block judges). All
of them read V and I two cells from the feed, so that only the absorber
differs; where the product measures is p43's subject.

Gates: product passive (sv <= 1.005), within 0.005 of the reference,
rung down. Not gated, recorded: recip (0.013 in every case, from that
port plane - see p43).
NVIDIA GPU, a few minutes."""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from pyff import cpml  # noqa: E402
from pyff.board_sim import (build_board_simspec,  # noqa: E402
                            ports_from_geometry)
from pyff.ffdtd_solver import FfdtdBoardSolver, s_matrix  # noqa: E402
from pyff.run_board_ffdtd import (ABSORBER_CELLS,  # noqa: E402
                                  AIR_WAVELENGTHS, END_DB,
                                  MAX_STEPS, gpu_ports_from_spec,
                                  open_grid)
from test_run_request import microstrip_board  # noqa: E402

R = ROOT / "validation" / "reports"
FMAX = 6e9


@contextlib.contextmanager
def per_cell_corner():
    """The absorber parameters the board solver used until 2026-12."""
    keep = cpml.CpmlParams.for_band
    cpml.CpmlParams.for_band = classmethod(lambda cls, *a, **k: cls())
    try:
        yield
    finally:
        cpml.CpmlParams.for_band = keep


def solve(g, lines, spec, nsteps, depth=10, end_db=None):
    sv = FfdtdBoardSolver(g, *lines, gpu_ports_from_spec(spec),
                          fmax_hz=FMAX, cpml_depth=depth)
    return s_matrix([sv.solve(excite=p.number, nsteps=nsteps,
                              end_db=end_db) for p in spec.ports])


def judge(freq, s, ref=None):
    b = freq >= 0.2 * FMAX
    out = {"passivity_sv": round(float(max(
        np.linalg.svd(m, compute_uv=False)[0] for m in s[b])), 5),
        "recip": round(float(np.max(np.abs(
            s[b, 0, 1] - s[b, 1, 0]))), 5)}
    if ref is not None:
        d = np.abs(s - ref)[b]
        out["ds_max"] = round(float(d.max()), 5)
        out["ds_p95"] = round(float(np.percentile(d, 95)), 5)
    return out


def case(length):
    g = microstrip_board(length=length)
    ports = ports_from_geometry(g, nets=["SIG"])
    spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=FMAX,
                               name="p42", refine_nets=["SIG"],
                               pin_edges=False)
    raw = [np.asarray(a) for a in (spec.grid_x, spec.grid_y, spec.grid_z)]
    f, ref = solve(g, open_grid(spec, 1.0, 12), spec, 600_000, 12, -80)
    with per_cell_corner():
        _, old = solve(g, raw, spec, 40_000)
        _, old_long = solve(g, raw, spec, 400_000)
    _, corner = solve(g, raw, spec, 600_000, end_db=END_DB)
    grid = open_grid(spec)
    sv = FfdtdBoardSolver(g, *grid, gpu_ports_from_spec(spec),
                          fmax_hz=FMAX, cpml_depth=ABSORBER_CELLS)
    runs = [sv.solve(p.number, MAX_STEPS, end_db=END_DB)
            for p in spec.ports]
    _, new = s_matrix(runs)
    return {
        "length_mm": length,
        "old_absorber_edge_z_mm": [round(float(raw[2][10]), 3),
                                   round(float(raw[2][-11]), 3)],
        "reference": judge(f, ref), "old": judge(f, old, ref),
        "old_long": judge(f, old_long, ref),
        "corner": judge(f, corner, ref),
        "product": {**judge(f, new, ref),
                    "cells": int(np.prod([len(a) - 1 for a in grid])),
                    "steps": [r["steps"] for r in runs],
                    "end_db": [r["end_db"] for r in runs],
                    "rung_down": all(r["rung_down"] for r in runs)}}


def main():
    t0 = time.time()
    rows = {}
    for length in (20.0, 40.0):
        rows[f"line_{length:g}mm"] = r = case(length)
        print(json.dumps(r), flush=True)
    gates = {}
    for k, r in rows.items():
        gates[k] = {
            "passive": r["product"]["passivity_sv"] <= 1.005,
            "within_0p005_of_reference": r["product"]["ds_max"] <= 0.005,
            "rung_down": r["product"]["rung_down"]}
    out = {"id": "p42_fdtd_open", "f_max_ghz": FMAX / 1e9,
           "product_settings": {"air_wavelengths": AIR_WAVELENGTHS,
                                "absorber_cells": ABSORBER_CELLS,
                                "end_db": END_DB},
           "cases": rows, "gates": gates,
           "gate": all(v for g in gates.values() for v in g.values()),
           "wall_s": round(time.time() - t0, 1)}
    (R / "p42_fdtd_open.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"gates": gates, "gate": out["gate"]}, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
