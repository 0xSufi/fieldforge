# SPDX-License-Identifier: Apache-2.0
"""M3.10 item 1 gate: symmetric edge-coupled stripline pair vs
Cohn's exact zero-thickness odd/even impedances -> "diff_pair"
in reports/p39_diff.json.

Model: two coupled traces (nets SIGP/SIGN) between ground planes,
solved single-ended as a 4-port, paired into 2 differential
stations, mixed-mode transformed. Per mode: renormalize the 2x2
block to 50 ohm, L-2L gamma extraction, z0line scan through
fit_via_port (the M3.9 fixture recipe) -> Zdiff = 2 Z0o and
Zcomm = Z0e/2 against

    k_e = tanh(pi w/2b) tanh(pi (w+s)/2b)
    k_o = tanh(pi w/2b) coth(pi (w+s)/2b)
    Z0{e,o} = (30 pi / sqrt(er)) K(k')/K(k)      [Cohn 1955]

Gates: err <= 2% per mode; MM reciprocity <= 1e-8 and passivity
sv <= 1 + 1e-8 on the L-board MM matrix. CPU-sized (dev box,
rig benched 2026-08-04)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ellipk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))
sys.path.insert(0, str(ROOT / "validation"))

from gen_p38_thick_board import (B_MM, ER, INSET_MM, NM,  # noqa: E402
                                 rect)
from mom.board import board_to_mom_ml, solve_iports  # noqa: E402
from mom.deembed import fit_via_port  # noqa: E402
from mom.mixedmode import (mm_blocks, mm_from_se,  # noqa: E402
                           pair_stations, s_renorm)
from mom.ports import gamma_from_l2l  # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, PortSpec, Stackup,
                        StackupLayer)

R = ROOT / "validation" / "reports"
F = 2.0e9
W_MM = 1.6     # per-trace width (10 cells at dy=0.16)
S_MM = 0.96    # gap = 6 cells; strip edges land EXACTLY on
               # grid lines at cells_per_w=10 (half-cell mask
               # rounding was worth ~1% Z0 at w=1.0/s=0.5)


def cohn_z0(w, s, b, er):
    """(Z0e, Z0o) exact zero-thickness edge-coupled stripline."""
    th = np.tanh(np.pi * w / (2 * b))
    ke = th * np.tanh(np.pi * (w + s) / (2 * b))
    ko = th / np.tanh(np.pi * (w + s) / (2 * b))

    def z0(k):
        return (30 * np.pi / np.sqrt(er)) \
            * ellipk(1 - k * k) / ellipk(k * k)
    return z0(ke), z0(ko)


def coupled_geom(trace_mm):
    length_mm = trace_mm + 2 * INSET_MM
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0,
                     kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("B.Cu", LayerRole.COPPER, 0,
                     kicad_layer=34)))
    off = (W_MM + S_MM) / 2
    ys = {"SIGP": (12.0 + off - W_MM / 2, 12.0 + off + W_MM / 2),
          "SIGN": (12.0 - off - W_MM / 2, 12.0 - off + W_MM / 2)}
    copper = [CopperLayerGeometry(
        "F.Cu", (rect(0, 0, length_mm, 24.0),), net="GND"),
        CopperLayerGeometry(
        "B.Cu", (rect(0, 0, length_mm, 24.0),), net="GND")]
    ports = []
    for net, (y0, y1) in ys.items():
        copper.append(CopperLayerGeometry(
            "In1.Cu", (rect(INSET_MM, y0,
                            length_mm - INSET_MM, y1),), net=net))
        ym = (y0 + y1) / 2
        # port sites a hair INSIDE the trace ends: a site on the
        # exact end boundary rounds to a cell off the rooftop
        # mask and the sanitize pass drops it
        for tag, x in (("a", INSET_MM + 0.25),
                       ("b", length_mm - INSET_MM - 0.25)):
            ports.append(PortSpec(
                name=f"{net}_{tag}", x_nm=int(x * NM),
                y_nm=int(ym * NM), layer_name="In1.Cu", net=net))
    return BoardGeometry(
        source="synthetic://coupled-pair", stackup=st,
        copper=tuple(copper), nets=("SIGP", "SIGN", "GND"),
        ports=tuple(ports))


def _mode_2ports(model, freq):
    s, _ = solve_iports(model, freq)
    pairs = pair_stations(model.meta["iports"],
                          model.meta["iport_nets"],
                          "SIGP", "SIGN")
    smm, _ = mm_from_se(s, pairs)
    bl = mm_blocks(smm)
    # DD referenced to 100 ohm, CC to 25 -> both back to 50 for
    # the single-ended-style L-2L extraction machinery
    return (s_renorm(bl["dd"], 100.0, 50.0),
            s_renorm(bl["cc"], 25.0, 50.0), smm)


def z0_scan(s_l, s_2l, l_m):
    gam = gamma_from_l2l(s_l, s_2l, l_m)

    def resid(z0l):
        return fit_via_port(s_l, s_2l, gam, l_m, z0l)[2]
    r = minimize_scalar(resid, bounds=(5.0, 400.0),
                        method="bounded")
    return float(r.x), gam


def main():
    t0 = time.time()
    z0e_ref, z0o_ref = cohn_z0(W_MM, S_MM, B_MM, ER)
    ss = {}
    n_dofs = {}
    for ll in (24.0, 48.0):
        m = board_to_mom_ml(coupled_geom(ll), cells_per_w=10)
        n_dofs[ll] = m.rz.n
        ss[ll] = _mode_2ports(m, F)
        print(f"L={ll}: n={m.rz.n} solved "
              f"{time.time() - t0:.0f}s", flush=True)
    zdd, _ = z0_scan(ss[24.0][0], ss[48.0][0], 24.0e-3)
    zcc, _ = z0_scan(ss[24.0][1], ss[48.0][1], 24.0e-3)
    z0o = zdd / 2.0        # Zdiff = 2 Z0o
    z0e = 2.0 * zcc        # Zcomm = Z0e / 2
    err_o = abs(z0o - z0o_ref) / z0o_ref
    err_e = abs(z0e - z0e_ref) / z0e_ref
    smm = ss[24.0][2]
    recip = float(np.max(np.abs(smm - smm.T)))
    sv = float(np.linalg.svd(smm, compute_uv=False)[0])
    gate = bool(err_o <= 0.02 and err_e <= 0.02
                and recip <= 1e-8 and sv <= 1 + 1e-8)
    out = {
        "fixture": {"w_mm": W_MM, "s_mm": S_MM, "b_mm": B_MM,
                    "er": ER, "cells_per_w": 10,
                    "f_ghz": F / 1e9,
                    "n_dofs": {str(k): v
                               for k, v in n_dofs.items()}},
        "z0_odd": {"model": round(z0o, 3),
                   "cohn": round(z0o_ref, 3),
                   "err": round(err_o, 5)},
        "z0_even": {"model": round(z0e, 3),
                    "cohn": round(z0e_ref, 3),
                    "err": round(err_e, 5)},
        "mm_recip": recip, "mm_passivity_sv": sv,
        "wall_s": round(time.time() - t0, 1),
        "gate": gate}
    rp = R / "p39_diff.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p39_diff"}
    rep["diff_pair"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
