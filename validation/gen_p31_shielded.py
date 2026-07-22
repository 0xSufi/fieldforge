# SPDX-License-Identifier: Apache-2.0
"""P3 shielded-MoM M3.2 gate report -> reports/p31_shielded.json.

CPU gates run here (dev box). The two FDTD cross-checks (boxed
microstrip resonator fr 1.5%, coupled-line S21 1 dB) need rig GPU0
and are appended by --fdtd once L2 frees the card.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
R = Path(__file__).resolve().parent / "reports"

from mom.shielded import (C0, EPS0, Stack, image_sum_uniform,  # noqa
                          uniform_box_ga_kphi_point)
from mom.rooftop import RooftopZ                                # noqa
from mom.ports import (deembed_shunt_c, gamma_from_l2l,         # noqa
                       s_from_y, two_port_y)
import test_mom_m32 as T                                        # noqa


def gate_a():
    """Layered Green's fn anchors + image-lattice cross-check."""
    a, b, c = 0.040, 0.032, 0.016
    h = 0.37 * c
    er = 2.2 * (1 - 0.1j)
    f = 2.0e9
    k = 2 * np.pi * f / C0 * np.sqrt(er)
    src = (0.44 * a, 0.52 * b, h)
    dst = (src[0] + 0.15 * a, src[1] + 0.09 * b, h + 0.15 * c)
    ref_k = image_sum_uniform('kphi', k, er * EPS0, a, b, c, src,
                              dst, 40)
    ref_g = image_sum_uniform('ga_xx', k, er * EPS0, a, b, c, src,
                              dst, 40)
    curve = []
    for mm in (25, 50, 100, 200, 400):
        gg, kk = uniform_box_ga_kphi_point(f, er, a, b, c, h, src,
                                           dst, mm, mm)
        curve.append({"modes": mm,
                      "ga_rel": float(abs(gg / ref_g - 1)),
                      "kphi_rel": float(abs(kk / ref_k - 1))})
    return {"image_lattice_worst_rel": max(curve[-1]["ga_rel"],
                                           curve[-1]["kphi_rel"]),
            "mode_sum_convergence": curve}


def gate_z0():
    c = 2e-3
    a = 24e-3
    nx = 64
    rows = []
    for wob in (0.5, 1.0, 2.0):
        w = wob * c
        wc = 12
        dy = w / wc
        margin = int(round(4e-3 / dy))
        ny = wc + 2 * margin
        b = ny * dy
        mask = np.zeros((nx, ny), bool)
        mask[:, margin:margin + wc] = True
        st = Stack(((1.0, c / 2), (1.0, c / 2)), 1)
        rz = RooftopZ(a, b, nx, ny, mask, st, km=8)
        freqs = np.linspace(0.6e9, 2.4e9, 6)
        zin = []
        for f in freqs:
            z = rz.assemble(f)
            v, sel = rz.wall_port_rhs('x0')
            zin.append(1.0 / rz.port_current(
                np.linalg.solve(z, v), sel))
        zin = np.array(zin)
        beta = 2 * np.pi * freqs / C0
        m = np.stack([-1.0 / np.tan(beta * a),
                      2 * np.pi * freqs], axis=1)
        sol, *_ = np.linalg.lstsq(m, (1.0 / zin).imag, rcond=None)
        z0 = 1.0 / sol[0]
        ref = T._cohn_z0(wob)
        rows.append({"w_over_b": wob, "z0": round(float(z0), 2),
                     "cohn": round(float(ref), 2),
                     "rel_err": round(float(abs(z0 / ref - 1)), 4),
                     "cp_fF": round(float(sol[1] * 1e15), 1)})
    return rows


def gate_eps_eff():
    er = 2.2
    c = 2e-3
    st = Stack(((er, c / 2), (er, c / 2)), 1)
    ee_strip = T._two_len_eps_eff(st, c / 2, 20e-3, 40, 2e-3, 12,
                                  (22, 30), er)
    er2, h, w = 4.3, 0.6e-3, 1.8e-3
    st2 = Stack(((er2, h), (1.0, 8 * h)), 1)
    ee_ms = T._two_len_eps_eff(st2, h, 20e-3, 40, w, 12, (22, 30),
                               3.39)
    ee_hj = (er2 + 1) / 2 + (er2 - 1) / 2 / np.sqrt(1 + 12 * h / w)
    return {"stripline_eps_eff": round(float(ee_strip), 4),
            "stripline_exact": er,
            "stripline_rel_err": round(float(abs(ee_strip / er - 1)),
                                       4),
            "microstrip_eps_eff": round(float(ee_ms), 4),
            "hammerstad": round(float(ee_hj), 4),
            "microstrip_rel_err": round(
                float(abs(ee_ms / ee_hj - 1)), 4)}


def gate_ports():
    er = 2.2
    c = 2e-3
    wc = 12
    w = 1.0 * c
    dy = w / wc
    margin = int(round(4e-3 / dy))
    st = Stack(((er, c / 2), (er, c / 2)), 1)
    rz1 = T._thru_rz(18e-3, 48, wc, dy, margin, st)
    rz2 = T._thru_rz(36e-3, 96, wc, dy, margin, st)
    z0_ref = T._cohn_z0(1.0, er)
    out = []
    for f in (1.5e9, 2.5e9):
        y1 = two_port_y(rz1, f)
        y2 = two_port_y(rz2, f)
        s1 = s_from_y(y1)
        g = gamma_from_l2l(s1, s_from_y(y2), 18e-3)
        b_ref = 2 * np.pi * f * np.sqrt(er) / C0
        bl = g.imag * 18e-3
        y_line = (-1j / z0_ref) * np.array(
            [[1 / np.tan(bl), -1 / np.sin(bl)],
             [-1 / np.sin(bl), 1 / np.tan(bl)]])
        cp = float(np.mean(np.diag((y1 - y_line).imag))) \
            / (2 * np.pi * f)
        s_de = s_from_y(deembed_shunt_c(y1, f, cp), z0_ref)
        smax = float(np.linalg.svd(s1, compute_uv=False)[0])
        out.append({
            "f_ghz": f / 1e9,
            "recip": float(abs(s1[0, 1] - s1[1, 0])),
            "passivity_smax": smax,
            "beta_rel_err": float(abs(g.imag / b_ref - 1)),
            "alpha_over_beta": float(abs(g.real) / b_ref),
            "port_cp_fF": round(cp * 1e15, 1),
            "s11_deembedded": round(float(abs(s_de[0, 0])), 4)})
    return out


def main():
    rep = {"id": "p31_shielded",
           "gate_a_greens": gate_a(),
           "gate_b_z0": gate_z0(),
           "gate_b_eps_eff": gate_eps_eff(),
           "gate_c_ports": gate_ports(),
           "fdtd_cross_checks": {"status": "queued: rig GPU0 busy "
                                 "with L2; run gen_p31 --fdtd after"}}
    ga = rep["gate_a_greens"]["image_lattice_worst_rel"] < 1e-3
    gz = all(r["rel_err"] < 0.02 for r in rep["gate_b_z0"])
    ge = (rep["gate_b_eps_eff"]["stripline_rel_err"] < 0.01
          and rep["gate_b_eps_eff"]["microstrip_rel_err"] < 0.04)
    gp = all(r["recip"] < 1e-6 and r["passivity_smax"] <= 1 + 1e-6
             and r["beta_rel_err"] < 5e-3
             and r["s11_deembedded"] < 0.03
             for r in rep["gate_c_ports"])
    rep["cpu_all_pass"] = bool(ga and gz and ge and gp)
    R.mkdir(exist_ok=True)
    (R / "p31_shielded.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("CPU_ALL_PASS" if rep["cpu_all_pass"] else "CPU_FAIL")
    return 0 if rep["cpu_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
