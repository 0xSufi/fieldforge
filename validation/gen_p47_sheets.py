# SPDX-License-Identifier: Apache-2.0
"""Copper sheets in the GPU FDTD: striplines on thin layers against Cohn
-> reports/p47_sheets.json.

Between two planes in one dielectric a wave travels at c / sqrt(er)
whatever the mesh, as long as the copper is the same conductor to the
electric field as to the magnetic field. Through 2026-12-20 it was not.
A copper cell was PEC, and a cell owns the three edges that leave its
lower node, so a sheet

  - had no vertical E in the cell on its far side: a cell thicker to E,
    not to H. That cell is 3 % of a 1.6 mm core and 23 % of a 0.19 mm
    layer;
  - was conductor on its last row of nodes across the strip and not
    along it: the far two of a cell's four in-plane edges belong to the
    neighbours;
  - and on inner layers stood in a 35 um air gap through the whole board,
    the layer's own thickness.

C too high, L not: `before` below is the 0.11 mm line at commit 1cdcd24.
Now every in-plane edge of a copper cell is pinned and no vertical one,
inner copper layers are dielectric where they are not copper, and the
layers around a port's trace are meshed for the trace (w / 6 at its
sheet, 8 cells and more down to the plane).

A port feeds its trace against one plane, which between two planes
launches a wave between them as well; the planes are now joined behind
each such feed (ffdtd_solver._tie_planes). Without the ties the 0.8 mm
case below lost 1.2 % of its power to that wave and read eps_eff 4.41.

Each line is solved at 20 and 30 mm. Wave speed from the two lengths
(eigenvalues of T(30) T(20)^-1, in which the ports cancel); impedance as
the image impedance of the 20 mm line near its quarter-wave points and
as the line constants its port planes fit. Reference: Cohn's exact
zero-thickness stripline, planes b apart sheet to sheet.

Until 2026-12-22 the strip's edges were mesh lines as well as getting
their 1/3-2/3 pair, and a PEC edge on a mesh line acts about a third of
a cell wider: impedance read 2.5 to 4.6 % low (`before_edges`). The GPU
FDTD now leaves those edges between lines (GridSpec.pin_edges).

Gates: eps_eff within 1 % of er; both impedances within 3 % of Cohn;
passive, reciprocal. NVIDIA GPU, about five minutes.

  python validation/gen_p47_sheets.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "validation"))

import gen_p39_pairproof as pairproof  # noqa: E402
from gen_p39_diff import cohn_z0  # noqa: E402
from gen_p43_port_planes import l2l_eps_eff  # noqa: E402
from test_run_request import stripline_board  # noqa: E402

from pyff.run_board_ffdtd import solve_geometry_ffdtd  # noqa: E402

FMAX, ER = 6e9, 4.5
LENGTHS = (20.0, 30.0)
# name: (w, h), 35 um copper. h 0.185714: bridge3090's layers
CASES = {"w0.11_h0.19": (0.11, 0.185714), "w0.2_h0.19": (0.2, 0.185714),
         "w0.5_h0.19": (0.5, 0.185714), "w0.5_h0.8": (0.5, 0.8)}
# the 0.11 mm line at commit 1cdcd24 (copper cells as PEC, air in the
# inner copper layers, 4 cells to the plane), with the cut planes carried
# on as now. eps_eff there is from the difference of the two S21 delays,
# which reads 1 % above the eigenvalue method on this line.
BEFORE = {"w0.11_h0.19": {"eps_eff": 5.13, "z0_image_ohm": 56.41,
                          "z0_planes_ohm": 58.11},
          "note": "with 2 um copper in place of 35 um the same code read "
                  "eps_eff 4.72 and 60.72 ohm for Cohn's 61.50"}
# image Z0, error vs Cohn, with a mesh line on each edge (commit 26a25d7)
BEFORE_EDGES = {"w0.11_h0.19": -4.4, "w0.2_h0.19": -4.6,
                "w0.5_h0.19": -3.6, "w0.5_h0.8": -2.5}


def image_z0(f, s):
    """Median image impedance over the points near a quarter wave."""
    band = (f > 1e9) & (f < FMAX)
    zs = [abs(pairproof.image_z(s[q], 50.0)) for q in np.where(band)[0]
          if abs(pairproof.abcd(s[q], 50.0)[0]) < pairproof.A_MAX]
    return float(np.median(zs))


def case(w, h):
    runs = {}
    with tempfile.TemporaryDirectory() as td:
        for length in LENGTHS:
            g = stripline_board(length, w=w, h=h, er=ER)
            runs[length] = solve_geometry_ffdtd(
                g, ["SIG"], Path(td), FMAX, "strip", progress=lambda m: None)
    f = runs[LENGTHS[0]]["freq"]
    s20, s30 = (runs[n]["s"] for n in LENGTHS)
    st = g.stackup
    b = abs(st.copper_sheet_z_nm("In1.Cu")
            - st.copper_sheet_z_nm("In3.Cu")) / 1e6
    cohn = float(cohn_z0(w, 50.0, b, ER)[1])
    band = f >= 0.2 * FMAX
    planes = [p["line_z0_ohm"] for n in LENGTHS
              for p in runs[n]["meta"]["port_planes"].values()]
    zi = image_z0(f, s20)
    out = {
        "w_mm": w, "h_mm": h, "b_mm": round(b, 4),
        "cells": runs[LENGTHS[0]]["meta"]["cells"],
        "eps_eff": round(l2l_eps_eff(f, s20, s30, LENGTHS[1] - LENGTHS[0]),
                         3),
        "z0_cohn_ohm": round(cohn, 2),
        "z0_image_ohm": round(zi, 2),
        "z0_image_err_pct": round(100 * (zi / cohn - 1), 2),
        "z0_planes_ohm": [round(v, 2) for v in planes],
        "z0_planes_err_pct": round(100 * (float(np.mean(planes)) / cohn - 1),
                                   2),
        "plane_ties": [runs[n]["meta"]["plane_ties"] for n in LENGTHS],
        "passivity_sv": round(float(max(
            np.linalg.svd(m, compute_uv=False)[0]
            for n in LENGTHS for m in runs[n]["s"][band])), 5),
        "recip": round(float(max(
            np.max(np.abs(runs[n]["s"] - runs[n]["s"].transpose(0, 2, 1))
                   [band]) for n in LENGTHS)), 5),
        "rung_down": all(runs[n]["meta"]["ring_down"]["rung_down"]
                         for n in LENGTHS)}
    out["gates"] = {
        "eps_eff": bool(abs(out["eps_eff"] / ER - 1) <= 0.01),
        "z0_image": bool(abs(out["z0_image_err_pct"]) <= 3.0),
        "z0_planes": bool(all(abs(v / cohn - 1) <= 0.03 for v in planes)),
        "tied": bool(all(len(t) == 2 for t in out["plane_ties"])),
        "passive": bool(out["passivity_sv"] <= 1.005),
        "reciprocal": bool(out["recip"] <= 0.02),
        "rung_down": bool(out["rung_down"])}
    return out


def main():
    t0 = time.time()
    cases = {}
    for name, (w, h) in CASES.items():
        cases[name] = case(w, h)
        print(name, json.dumps({k: cases[name][k] for k in (
            "eps_eff", "z0_cohn_ohm", "z0_image_ohm", "z0_planes_ohm",
            "passivity_sv", "recip", "gates")}), flush=True)
    rep = {"id": "p47_sheets", "date": time.strftime("%Y-%m-%d"),
           "eps_r": ER, "f_max_ghz": FMAX / 1e9, "lengths_mm": LENGTHS,
           "before": BEFORE, "before_edges_image_err_pct": BEFORE_EDGES,
           "cases": cases,
           "gate": all(v for c in cases.values()
                       for v in c["gates"].values()),
           "wall_s": round(time.time() - t0, 1)}
    (ROOT / "validation" / "reports" / "p47_sheets.json").write_text(
        json.dumps(rep, indent=1))
    print("gate", rep["gate"])
    return 0 if rep["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
