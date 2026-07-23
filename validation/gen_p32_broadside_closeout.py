# SPDX-License-Identifier: Apache-2.0
"""M3.3b gate (d) close-out: broadside-coupled two-level section,
MoM twin vs FDTD twin vs an exact-TEM referee.

Three independent instruments on one geometry (the sealed box of
gen_p32_fdtd_broadside.py: 24 x 24 x 2 mm, eps_r 2.2, w = 1.25 mm
strips at z = 0.5 / 1.5 mm, overlap x 9..15 mm):

1. MoM twin: MultiRooftopZ two-level solve, wall ports
   (('x0', 0), ('xa', 1)).
2. FDTD twin: reports/p32_fdtd_broadside.json (run on a lab GPU by
   gen_p32_fdtd_broadside.py; optional _2t / _hr convergence runs).
3. Exact-TEM referee: uniform eps_r in a PEC box makes TEM exact
   below the box-mode cutoff fc = c0/(2 b sqrt(er)) = 4.21 GHz, so a
   2-D electrostatic BEM of the cross-section (grounded-rectangle
   sine-series Green's fn, pulse basis + Galerkin -> n^-3 terms,
   absolutely convergent on the source plane) gives Z0e/Z0o/Z0s, and
   coupled-line network theory (4-port section, A-right + B-left arms
   open, single-line feeds) gives S. Anchors: Cohn exact centered
   stripline and the odd-mode image problem, both ~0.5%.

Referee window: the box mode is evanescent below fc with decay
length 1/sqrt(kc^2 - k^2); by 3 GHz its port-to-port tunneling is
< -20 dB relative and the TEM model is clean. Above ~3.5 GHz the
referee itself omits real box-mode coupling - deviations there are
reported, not judged.

Writes reports/p32_broadside.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ellipk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = Path(__file__).resolve().parent / "reports"

EPS0 = 8.8541878128e-12
C0 = 299792458.0
A, B, C = 24e-3, 24e-3, 2e-3
ER = 2.2
W = 1.25e-3
Y0, Y1 = 10.0e-3, 11.25e-3
ZLO, ZHI = 0.5e-3, 1.5e-3
LC, LF = 6e-3, 9e-3            # overlap, each single-line feed
M_BEM = 25
NMAX = 40000
FREQS = np.linspace(1.6e9, 4.9e9, 12)
TEM_WINDOW_GHZ = 3.1           # referee exact (tunneling < -20 dB)


# ----- exact-TEM referee: 2-D electrostatic BEM + coupled-line net
def _transforms(y0, y1, m, n):
    wc = (y1 - y0) / m
    edges = y0 + wc * np.arange(m + 1)
    k = n[None, :] * np.pi / B
    return (np.cos(k * edges[:-1, None]) -
            np.cos(k * edges[1:, None])) / (k * wc)


def cap_matrix(strips):
    """strips = [(z, y0, y1)] -> per-unit-length Maxwell C matrix.
    Pulse basis carries unit TOTAL line charge per cell."""
    n = np.arange(1, NMAX + 1, dtype=float)
    k = n * np.pi / B
    shc = np.sinh(np.minimum(k * C, 350.0))
    cells = []
    for z, y0, y1 in strips:
        t = _transforms(y0, y1, M_BEM, n)
        for i in range(M_BEM):
            cells.append((z, t[i]))
    nc = len(cells)
    mat = np.empty((nc, nc))
    for i in range(nc):
        zi, ti = cells[i]
        for j in range(i, nc):
            zj, tj = cells[j]
            zlo, zhi = min(zi, zj), max(zi, zj)
            with np.errstate(over="ignore"):
                g = np.where(
                    k * C < 350.0,
                    np.sinh(k * zlo) * np.sinh(k * (C - zhi)) /
                    (k * shc),
                    np.exp(-k * (zhi - zlo)) / (2 * k))
            mat[i, j] = mat[j, i] = np.sum(
                2.0 / (B * EPS0 * ER) * ti * tj * g)
    ns = len(strips)
    cm = np.zeros((ns, ns))
    for s in range(ns):
        v = np.array([1.0 if i // M_BEM == s else 0.0
                      for i in range(nc)])
        rho = np.linalg.solve(mat, v)
        for t in range(ns):
            cm[t, s] = np.sum(rho[t * M_BEM:(t + 1) * M_BEM])
    return cm


def z0_of(cm):
    return np.sqrt(ER) / (C0 * cm)


def cohn_z0(w_over_b, er):
    kk = 1.0 / np.cosh(np.pi * w_over_b / 2)
    kp = np.tanh(np.pi * w_over_b / 2)
    return 29.9792458 * np.pi / np.sqrt(er) * ellipk(kk**2) / \
        ellipk(kp**2)


def _abcd_line(z0, bl):
    return np.array([[np.cos(bl), 1j * z0 * np.sin(bl)],
                     [1j * np.sin(bl) / z0, np.cos(bl)]])


def _coupled_two_port(z0e, z0o, bl):
    za, zb = (z0e + z0o) / 2, (z0e - z0o) / 2
    ct, cs = -1j / np.tan(bl), -1j / np.sin(bl)
    z = np.array([                 # 1=A-left 2=A-right 3=B-left 4=B-r
        [za * ct, za * cs, zb * ct, zb * cs],
        [za * cs, za * ct, zb * cs, zb * ct],
        [zb * ct, zb * cs, za * ct, za * cs],
        [zb * cs, zb * ct, za * cs, za * ct]])
    zr = z[np.ix_([0, 3], [0, 3])]      # opens: I2 = I3 = 0
    return np.array(
        [[zr[0, 0] / zr[1, 0],
          (zr[0, 0] * zr[1, 1] - zr[0, 1] * zr[1, 0]) / zr[1, 0]],
         [1 / zr[1, 0], zr[1, 1] / zr[1, 0]]])


def tem_s21_db(freqs):
    cm2 = cap_matrix([(ZLO, Y0, Y1), (ZHI, Y0, Y1)])
    z0e = z0_of(cm2[0, 0] + cm2[0, 1])
    z0o = z0_of(cm2[0, 0] - cm2[0, 1])
    z0s = z0_of(cap_matrix([(ZLO, Y0, Y1)])[0, 0])
    anchors = {
        "z0_centered": float(z0_of(
            cap_matrix([(C / 2, Y0, Y1)])[0, 0])),
        "cohn_centered": float(cohn_z0(W / C, ER)),
        "z0o": float(z0o),
        "cohn_odd_image": float(cohn_z0(W / (C / 2), ER)),
        "z0e": float(z0e), "z0_single": float(z0s)}
    out = []
    for f in freqs:
        beta = 2 * np.pi * f / C0 * np.sqrt(ER)
        m = _abcd_line(z0s, beta * LF) @ \
            _coupled_two_port(z0e, z0o, beta * LC) @ \
            _abcd_line(z0s, beta * LF)
        a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        s21 = 2 / (a + b / 50.0 + c * 50.0 + d)
        out.append(20 * np.log10(abs(s21)))
    return np.array(out), anchors


# ----- MoM twin
def mom_s_db(freqs):
    from mom.rooftop import MultiRooftopZ
    from mom.shielded import Stack
    from mom.ports import two_port_y, s_from_y
    st = Stack(((ER, C / 4), (ER, C / 2), (ER, C / 4)), 1)
    ma = np.zeros((80, 192), bool)
    ma[0:50, 80:90] = True         # x 0..15 mm, y 10.0..11.25 mm
    mb = np.zeros((80, 192), bool)
    mb[30:80, 80:90] = True        # x 9..24 mm
    ml = MultiRooftopZ(A, B, 80, 192, [(1, ma), (2, mb)], st, km=8)
    s21, s11 = [], []
    for f in freqs:
        s = s_from_y(two_port_y(ml, f, ports=(('x0', 0), ('xa', 1))))
        s21.append(20 * np.log10(abs(s[1, 0])))
        s11.append(20 * np.log10(abs(s[0, 0])))
    return np.array(s21), np.array(s11)


def main():
    fghz = FREQS / 1e9
    tem, anchors = tem_s21_db(FREQS)
    print("TEM anchors:", {k: round(v, 3) for k, v in
                           anchors.items()})
    mom21, mom11 = mom_s_db(FREQS)
    fd = json.load(open(R / "p32_fdtd_broadside.json"))
    fdi = np.interp(fghz, np.array(fd["f_ghz"]),
                    np.array(fd["s21_db"]))
    rep = {"id": "p32_broadside",
           "f_ghz": [round(f, 3) for f in fghz],
           "mom_s21_db": [round(v, 3) for v in mom21],
           "fdtd_s21_db": [round(v, 3) for v in fdi],
           "tem_s21_db": [round(v, 3) for v in tem],
           "tem_anchors": {k: round(v, 3) for k, v in
                           anchors.items()}}
    for tag, suffix in (("fdtd_2t", "_2t"), ("fdtd_hr", "_hr")):
        p = R / f"p32_fdtd_broadside{suffix}.json"
        if p.exists():
            d = json.load(open(p))
            rep[tag + "_s21_db"] = [round(v, 3) for v in np.interp(
                fghz, np.array(d["f_ghz"]), np.array(d["s21_db"]))]
    win = fghz <= TEM_WINDOW_GHZ
    rep["tem_window_ghz"] = TEM_WINDOW_GHZ
    rep["max_mom_tem_db"] = round(
        float(np.max(np.abs(mom21 - tem)[win])), 3)
    rep["max_fdtd_tem_db"] = round(
        float(np.max(np.abs(fdi - tem)[win])), 3)
    rep["max_mom_fdtd_db"] = round(
        float(np.max(np.abs(mom21 - fdi))), 3)
    R.mkdir(exist_ok=True)
    (R / "p32_broadside.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in
                      ("max_mom_tem_db", "max_fdtd_tem_db",
                       "max_mom_fdtd_db")}, indent=1))
    print("CLOSEOUT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
