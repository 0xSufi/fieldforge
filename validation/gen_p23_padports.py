# SPDX-License-Identifier: Apache-2.0
"""P2-trust item 1: controlled pad-site port passivity sweep (rig).

Synthetic msl through the BOARD pathway: strip runs from the x-lo CPML
(matched absorption) to a rectangular end pad. Port at the walked site
(1.5 w back from the pad, direction into the line - the extraction
convention). Sweep pad_w/trace_w ratio and mesh level; record
per-frequency |b/a| passivity and its refinement trend.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"

from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort
from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                        Polygon, Stackup, StackupLayer)
from pyff.port_audit import audit_time_budget

NM = 1_000_000
W = 0.8          # trace width mm (canonical-ish 50 ohm on 0.5 mm FR4)
SUB_H = 0.5
EPS = 4.3
PAD_L = 1.5      # pad length mm


def rect(xa, ya, xb, yb):
    return Polygon(outline=(
        (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
        (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))


def build(ratio, cells_per_w):
    pad_w = ratio * W
    line_len = 25.0
    x_pad0 = line_len
    st = Stackup(layers=(
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE,
                     int(SUB_H * NM), epsilon_r=EPS),
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
    ))
    yc = 0.0
    g = BoardGeometry(
        source=f"synthetic://padport-r{ratio}", stackup=st,
        copper=(
            CopperLayerGeometry("B.Cu", (rect(-8, -6, x_pad0 + PAD_L + 4,
                                              6),), net="GND"),
            CopperLayerGeometry("F.Cu", (
                rect(-8, yc - W / 2, x_pad0, yc + W / 2),
                rect(x_pad0, yc - pad_w / 2, x_pad0 + PAD_L,
                     yc + pad_w / 2)), net="SIG"),
        ), nets=("SIG", "GND"))
    # walked site: 1.5 w back from the pad, direction INTO the line
    px = x_pad0 - 1.5 * W
    port = GpuPort(1, px, yc,
                   st.copper_sheet_z_nm("F.Cu") / NM,
                   st.copper_sheet_z_nm("B.Cu") / NM,
                   direction="-x", width_mm=W)
    # grid: fine over strip width/pad, graded outward
    res = W / cells_per_w
    lx = np.concatenate([
        np.arange(-8, -2, 0.5), np.arange(-2, x_pad0 + PAD_L + 2, res),
        np.arange(x_pad0 + PAD_L + 2, x_pad0 + PAD_L + 4.01, 0.5)])
    ly = np.concatenate([
        np.arange(-6, -3, 0.5), np.arange(-3, 3, res),
        np.arange(3, 6.01, 0.5)])
    lz = np.concatenate([
        np.arange(-2.0, 0, 0.25), np.arange(0, SUB_H + 0.15, res / 2),
        np.arange(SUB_H + 0.15, 3.0, 0.25)])
    return FfdtdBoardSolver(g, np.unique(lx), np.unique(ly),
                            np.unique(lz), [port], fmax_hz=6e9)


def main():
    rep = {"id": "p23_padports", "sweep": {}}
    for ratio in (1.0, 2.0, 3.0, 4.0):
        rr = {}
        for lvl, cpw in enumerate((6.0, 9.0, 13.5)):
            sv = build(ratio, cpw)
            tb = audit_time_budget(sv, 20000)
            ns = max(20000, tb["needed"])
            r = sv.solve(excite=1, nsteps=ns)
            f = r["freq_hz"]
            g11 = np.abs(r["ports"][1]["b"] / r["ports"][1]["a"])
            band = (f > 0.5e9) & (f < 5e9)
            rr[f"L{lvl}"] = {
                "cells_per_w": cpw, "nsteps": ns,
                "max_refl": round(float(g11[band].max()), 4),
                "f_worst_ghz": round(float(
                    f[band][int(np.argmax(g11[band]))] / 1e9), 2)}
            print(f"ratio {ratio} L{lvl}: max|b/a| "
                  f"{rr[f'L{lvl}']['max_refl']} @"
                  f"{rr[f'L{lvl}']['f_worst_ghz']}GHz", flush=True)
        rr["trend"] = ("WORSENS" if rr["L2"]["max_refl"] >
                       rr["L0"]["max_refl"] + 0.02 else "stable")
        rep["sweep"][str(ratio)] = rr
    ok = all(v["L2"]["max_refl"] <= 1.02
             for v in rep["sweep"].values())
    rep["all_pass"] = bool(ok)
    (R / "p23_padports.json").write_text(json.dumps(rep, indent=2))
    print("PASS" if ok else "FAIL (mechanism data recorded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
