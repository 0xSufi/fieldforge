# SPDX-License-Identifier: Apache-2.0
"""M3.7 item 3: interior via-port de-embedding -> merges a
"via_deembed" section into reports/p36_bench.json.

Standards: uniform stripline through lines fed by interior ground-
via SERIES-V ports at both ends (the strip ENDS at the vias - the
M3.3 L/2L trap), at lengths L and 2L and three widths. gamma from
the L-2L eigen-method (no port model); the port error box fitted
as a symmetric (series jX, shunt jB) network; gates:
  - post-de-embed |S11| <= -30 dB with S referenced to the line's
    own exact Cohn Z0 (a perfect de-embedded uniform line is
    reflectionless in its own reference at ANY width)
  - eps_eff from gamma within 1% of er (uniform-er stripline TEM)
  - hackrf_lna_c1 S21 raw-vs-deembedded shift recorded
    (informational: the fit comes from the stripline standard;
    the hackrf pad-via ports share the construction, not the
    stack).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

from gen_p36_bench import cohn_z0  # noqa: E402
from mom.board import MomBoardModel, solve_iports  # noqa: E402
from mom.deembed import deembed_via_ports, fit_via_port  # noqa: E402
from mom.ports import gamma_from_l2l, s_from_y  # noqa: E402
from mom.rooftop import MultiRooftopZ  # noqa: E402
from mom.shielded import Stack  # noqa: E402

C0 = 299792458.0
ER = 2.2
B_GS = 1.58e-3
DX = DY = 0.1e-3
F = 3.0e9


def _thru(w_cells, l_cells):
    """Via-ported through line: strip ENDS at the ground-via
    ports (M3.3 trap: overhang makes gamma read purely real)."""
    marg = 32
    nx = l_cells + 2 * marg
    ny = w_cells + 2 * marg
    mask = np.zeros((nx, ny), bool)
    i0 = marg
    i1 = marg + l_cells - 1
    j0 = marg
    mask[i0:i1 + 1, j0:j0 + w_cells] = True
    st = Stack(((ER, B_GS / 2), (ER, B_GS / 2)), 1)
    ml = MultiRooftopZ(nx * DX, ny * DY, nx, ny, [(1, mask)], st,
                       km=8)
    jc = j0 + w_cells // 2
    iports = [(0, i0, jc, 'ground'), (0, i1, jc, 'ground')]
    return MomBoardModel(rz=ml, ports=iports,
                         meta={"vias": [], "iports": iports})


def main():
    l_cells = 160                       # 16 mm
    t0 = time.time()
    out = {"widths": []}
    for w_cells in (8, 13, 20):
        z0line = float(cohn_z0(w_cells * DY / B_GS, ER))
        m1 = _thru(w_cells, l_cells)
        m2 = _thru(w_cells, 2 * l_cells)
        s1, y1 = solve_iports(m1, F)
        s2, y2 = solve_iports(m2, F)
        dl = l_cells * DX
        gamma = gamma_from_l2l(s1, s2, dl)
        eps_eff = float((np.imag(gamma) * C0
                         / (2 * np.pi * F)) ** 2)
        x, bsh, resid = fit_via_port(s1, s2, gamma, dl, z0line)
        s1_de = deembed_via_ports(s1, x, bsh)
        # renormalize the de-embedded S to the line's own Z0:
        # S50 -> Y -> S(z0line)
        eye = np.eye(2)
        y_de = np.linalg.solve(
            50.0 * (eye + s1_de), (eye - s1_de))
        s_own = s_from_y(y_de, z0=z0line)
        s11_db = float(20 * np.log10(
            max(abs(s_own[0, 0]), 1e-12)))
        s11_raw_own = s_from_y(np.linalg.solve(
            50.0 * (eye + s1), (eye - s1)), z0=z0line)
        s11_raw_db = float(20 * np.log10(
            max(abs(s11_raw_own[0, 0]), 1e-12)))
        out["widths"].append({
            "w_mm": w_cells * DY * 1e3,
            "z0_cohn": round(z0line, 2),
            "eps_eff": round(eps_eff, 4),
            "eps_eff_err_pct": round(
                abs(eps_eff - ER) / ER * 100, 3),
            "port_series_x_ohm": round(x, 3),
            "port_shunt_b_ms": round(bsh * 1e3, 4),
            "fit_resid": resid,
            "s11_raw_db": round(s11_raw_db, 1),
            "s11_deembed_db": round(s11_db, 1)})
    ok = all(wd["s11_deembed_db"] <= -30.0
             and wd["eps_eff_err_pct"] < 1.0
             for wd in out["widths"])
    # hackrf S21 shift, recorded (fit from the 13-cell standard)
    try:
        from pyff.geomcache import (env_cache_path,
                                    load_geometry_cache)
        cache = load_geometry_cache(env_cache_path())
        from mom.board import board_to_mom_ml
        mh = board_to_mom_ml(cache["hackrf_lna_c1"])
        sh, _ = solve_iports(mh, 2.0e9)
        wd = out["widths"][1]
        sh_de = deembed_via_ports(
            sh, wd["port_series_x_ohm"],
            wd["port_shunt_b_ms"] / 1e3)
        out["hackrf_s21_raw_db"] = round(float(
            20 * np.log10(abs(sh[1, 0]))), 3)
        out["hackrf_s21_deembed_db"] = round(float(
            20 * np.log10(abs(sh_de[1, 0]))), 3)
        out["hackrf_note"] = ("shift recorded with the stripline-"
                              "standard port fit; hackrf pad-via "
                              "ports share construction, not "
                              "stack")
    except Exception as e:                       # noqa: BLE001
        out["hackrf_note"] = f"skipped: {type(e).__name__}: {e}"
    out["gate"] = bool(ok)
    out["wall_s"] = round(time.time() - t0, 1)
    rp = R / "p36_bench.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p36_bench"}
    rep["via_deembed"] = out
    (R / "p36_bench.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
