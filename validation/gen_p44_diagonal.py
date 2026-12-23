# SPDX-License-Identifier: Apache-2.0
"""Diagonal traces on the board mesh -> reports/p44_diagonal.json.

A trace with a 45-degree run must delay a wave as long as a straight
trace of the same centreline length. The mesh draws the diagonal as
stairs, which slow the wave; the straight one has none, so it is the
reference - same trace, same substrate, same solver settings.

150 um trace on 150 um of er 4.3, 4 mm straight + 5.66 mm at 45 degrees
+ 4 mm straight. Solved through solve_geometry_ffdtd. Also recorded:
the width the diagonal is drawn at, and the mesh.

Gates: delay difference <= 2 ps (0.35 ps per mm of diagonal); drawn
width within 12 % of 150 um; smallest xy cell >= w / 20.
History of the first number while the mesh was being thinned: +5.1 ps
with guide lines every w/2, +3.2 at w/3, +1.3 at w/6 (kept); about +2
on the mesh before, whose 2.5 um cells made StickHub 36 M cells.
NVIDIA GPU, about six minutes."""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pyff.board_sim import (build_board_simspec,  # noqa: E402
                            ports_from_geometry)
from pyff.ffdtd_driver import grid_tables_from_lines  # noqa: E402
from pyff.ffdtd_solver import rasterize_materials  # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, Polygon, PortSpec, Stackup,
                        StackupLayer)
from pyff.run_board_ffdtd import solve_geometry_ffdtd  # noqa: E402

R = ROOT / "validation" / "reports"
NM, W, FMAX = 1_000_000, 0.15, 6e9
DIAG_MM = 4 * np.sqrt(2)
LENGTH = 8 + DIAG_MM


def board(trace, x_end, y_end):
    def poly(pts):
        return Polygon(outline=tuple(
            (int(round(a * NM)), int(round(b * NM))) for a, b in pts))
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, 150_000,
                     epsilon_r=4.3, loss_tangent=0.0),
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34)))
    x = x_end + 2
    w = int(W * NM)
    return BoardGeometry(
        "synthetic://diagonal", stackup=st,
        copper=(CopperLayerGeometry("F.Cu", (poly(trace),), net="S"),
                CopperLayerGeometry("B.Cu", (poly(
                    [(-2, -3), (x, -3), (x, 7), (-2, 7)]),), net="GND")),
        ports=(PortSpec("a", 0, 0, "F.Cu", "S", direction="+x",
                        width_nm=w),
               PortSpec("b", int(round(x_end * NM)), int(y_end * NM),
                        "F.Cu", "S", direction="-x", width_nm=w)),
        nets=("S", "GND"))


def diagonal():
    h = W / 2
    k = h * np.tan(np.pi / 8)
    return board([(0, -h), (4 + k, -h), (8 + k, 4 - h), (12, 4 - h),
                  (12, 4 + h), (8 - k, 4 + h), (4 - k, h), (0, h)],
                 12.0, 4.0)


def straight():
    h = W / 2
    return board([(0, -h), (LENGTH, -h), (LENGTH, h), (0, h)],
                 LENGTH, 0.0)


def solve(g):
    with tempfile.TemporaryDirectory() as td:
        o = solve_geometry_ffdtd(g, ["S"], Path(td), FMAX, "p44",
                                 progress=lambda m: None)
    f, s = o["freq"], o["s"]
    b = f >= 0.2 * FMAX
    ph = np.unwrap(np.angle(s[b, 1, 0]))
    # absolute turns from the quasi-TEM estimate (~90 ps)
    ph -= 2 * np.pi * np.round(
        (ph[0] + 2 * np.pi * f[b][0] * 90e-12) / (2 * np.pi))
    delay = -np.sum(ph * f[b]) / np.sum(f[b] ** 2) / 2 / np.pi * 1e12
    return {"delay_ps": round(float(delay), 2),
            "s11_max_db": round(float(
                20 * np.log10(np.abs(s[b, 0, 0])).max()), 1),
            "passivity_sv": round(float(max(
                np.linalg.svd(m, compute_uv=False)[0] for m in s[b])), 5),
            "line_z0_ohm": o["meta"]["port_planes"][1]["line_z0_ohm"],
            "cells": o["meta"]["cells"],
            "steps": o["meta"]["ring_down"]["steps"]}


def drawn(g):
    spec = build_board_simspec(
        g, ports_from_geometry(g, nets=["S"]), excite_port=1,
        fmax_hz=FMAX, name="p44", refine_nets=["S"],
        pin_edges=False)
    x, y, z = (np.asarray(a) for a in (spec.grid_x, spec.grid_y,
                                       spec.grid_z))
    mat, eps, _ = rasterize_materials(
        g, grid_tables_from_lines(x, y, z), x, y, z)
    k = int(np.argmin(np.abs(
        z - g.stackup.copper_sheet_z_nm("F.Cu") / NM)))
    pec = (np.asarray(eps)[np.asarray(mat)] < 0)[:-1, :-1, k]
    dx, dy, cx = np.diff(x), np.diff(y), (x[1:] + x[:-1]) / 2
    sel = (cx > 4.5) & (cx < 7.5)
    area = float((pec * dx[:, None] * dy[None, :])[sel].sum())
    span = float(dx[sel].sum())
    return {"width_um": round(area / span / np.sqrt(2) * 1e3, 1),
            "min_cell_um": round(float(min(dx.min(), dy.min())) * 1e3, 2),
            "grid": [len(x), len(y), len(z)]}


def main():
    t0 = time.time()
    d, s, w = solve(diagonal()), solve(straight()), drawn(diagonal())
    diff = round(d["delay_ps"] - s["delay_ps"], 2)
    gates = {"delay": bool(abs(diff) <= 2.0),
             "drawn_width": bool(abs(w["width_um"] / (W * 1e3) - 1) <= 0.12),
             "min_cell": bool(w["min_cell_um"] >= W * 1e3 / 20)}
    out = {"id": "p44_diagonal", "w_mm": W,
           "centreline_mm": round(float(LENGTH), 3),
           "diagonal_mm": round(float(DIAG_MM), 3),
           "diagonal": d, "straight": s,
           "diagonal_minus_straight_ps": diff,
           "ps_per_mm_of_diagonal": round(diff / float(DIAG_MM), 3),
           "drawn": w, "gates": gates, "gate": all(gates.values()),
           "wall_s": round(time.time() - t0, 1)}
    (R / "p44_diagonal.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
