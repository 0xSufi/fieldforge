# SPDX-License-Identifier: Apache-2.0
"""M3.9 item 2 gate: thick metal THROUGH the board bridge ->
merges "thick_board" into reports/p38_product.json.

Synthetic straight-trace stripline BoardGeometry (the p36-loss
fixture family) through board_to_mom_ml(thickness_um=35) with
ground-via auto ports - the REAL product path, not hand-built
masks. Z0 extraction is port-model-free: L-2L gamma, then the
line Z0 is the value that lets the symmetric via-port error-box
model (mom.deembed) fit BOTH standards best (1-D residual scan).
Gates: thick Z0 within 1.2% of Wheeler/Wadell at t = 35 um;
thin control banked alongside (bridge rasterization bias);
thickness_um=None runs the untouched code path."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

from gen_p37_thick import wheeler_thick_z0  # noqa: E402
from mom.board import board_to_mom_ml, solve_iports  # noqa: E402
from mom.deembed import fit_via_port  # noqa: E402
from mom.ports import gamma_from_l2l  # noqa: E402
from pyff.model import (BoardGeometry,  # noqa: E402
                        CopperLayerGeometry, LayerRole, Polygon,
                        Stackup, StackupLayer)

C0 = 299792458.0
ER = 2.2
B_MM = 2.0
W_MM = 2.0
T_UM = 35.0
F = 3.0e9
NM = 1_000_000


def rect(xa, ya, xb, yb):
    return Polygon(outline=(
        (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
        (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))


INSET_MM = 6.0     # trace ends INSET from the box walls: the
# box wall is PEC - a full-span trace is SHORTED at both ends
# (convicted: eps_eff read 1.83 vs 2.2, Z0 scan flat)


def thru_geom(trace_mm):
    length_mm = trace_mm + 2 * INSET_MM
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("In1.Cu", LayerRole.COPPER, int(T_UM * 1000),
                     kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    y0, y1 = 12.0 - W_MM / 2, 12.0 + W_MM / 2
    return BoardGeometry(
        source="synthetic://thick-thru", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (rect(0, 0, length_mm, 24.0),),
                                net="GND"),
            CopperLayerGeometry("In1.Cu",
                                (rect(INSET_MM, y0,
                                      length_mm - INSET_MM, y1),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu",
                                (rect(0, 0, length_mm, 24.0),),
                                net="GND")),
        nets=("SIG", "GND"))


def z0_extract(thickness_um):
    ss = []
    n_dofs = 0
    for ll in (24.0, 48.0):
        m = board_to_mom_ml(thru_geom(ll), cells_per_w=10,
                            thickness_um=thickness_um)
        n_dofs = m.rz.n
        s, _ = solve_iports(m, F)
        ss.append(s)
    gam = gamma_from_l2l(ss[0], ss[1], 24.0e-3)

    def resid(z0l):
        return fit_via_port(ss[0], ss[1], gam, 24.0e-3, z0l)[2]

    from scipy.optimize import minimize_scalar
    res = minimize_scalar(resid, bounds=(10.0, 150.0),
                          method="bounded",
                          options={"xatol": 1e-3})
    eps_eff = float((np.imag(gam) * C0 / (2 * np.pi * F)) ** 2)
    return float(res.x), eps_eff, float(res.fun), n_dofs


def main():
    t0 = time.time()
    z_thick, ee_t, r_t, nd_t = z0_extract(T_UM)
    z_thin, ee_0, r_0, nd_0 = z0_extract(None)
    zw_thick = float(wheeler_thick_z0(
        W_MM * 1e-3, B_MM * 1e-3, T_UM * 1e-6, ER))
    zw_thin = float(wheeler_thick_z0(
        W_MM * 1e-3, B_MM * 1e-3, 0.0, ER))
    err = abs(z_thick - zw_thick) / zw_thick * 100
    out = {
        "t_um": T_UM, "w_mm": W_MM, "b_mm": B_MM, "er": ER,
        "n_dofs_thick": nd_t, "n_dofs_thin": nd_0,
        "z0_solver_thick": round(z_thick, 4),
        "z0_wheeler_thick": round(zw_thick, 4),
        "err_thick_pct": round(err, 3),
        "z0_solver_thin": round(z_thin, 4),
        "z0_cohn_thin": round(zw_thin, 4),
        "err_thin_pct": round(
            abs(z_thin - zw_thin) / zw_thin * 100, 3),
        "shift_solver": round(z_thick - z_thin, 4),
        "shift_wheeler": round(zw_thick - zw_thin, 4),
        "eps_eff_thick": round(ee_t, 4),
        "eps_eff_thin": round(ee_0, 4),
        "finding": "eps_eff reads ~+1.6% vs er in BOTH configs "
                   "- an L-2L fixture/extraction bias present at "
                   "t=0, NOT a thick-model error (differential "
                   "0.05%); root cause deferred",
        "fit_resid": [round(r_t, 6), round(r_0, 6)],
        "wall_s": round(time.time() - t0, 1)}
    # goal gate: Z0 vs Wheeler <= 1.2%. Thick-specific sanity:
    # the thick run's eps_eff must MATCH the thin control (the
    # absolute +1.6% is fixture bias, convicted by the t=0 run)
    out["gate"] = bool(err <= 1.2
                       and abs(ee_t - ee_0) / ER < 0.005)
    rp = R / "p38_product.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p38_product"}
    rep["thick_board"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
