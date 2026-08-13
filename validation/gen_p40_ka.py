# SPDX-License-Identifier: Apache-2.0
"""p40: honest 25-50 GHz (Ka) capability gates -> validation/p40_ka.json.

K1 MATERIALS+LOSS
  kk        Djordjevic wideband-Debye causality: numeric subtracted
            Kramers-Kronig residual < 1e-3 over 0.1-60 GHz.
  alpha_c   conductor alpha vs the exact wide-strip anchor
            2 Rs sqrt(er) / (eta0 b) within 15% at 10/30/50 GHz
            (Wheeler incremental inductance on Cohn's exact Z0 is
            reported alongside as a secondary reference).
  alpha_d   dielectric alpha vs exact TEM pi f sqrt(er) tan_d / c
            within 15% at 10/30/50 GHz.
  rough     the roughness multiplier is actually applied: lossy
            alpha ratio rough/smooth = K_hammerstad(f) within 3%
            at 30 GHz.
  debye     the per-frequency stack is actually applied: eps_eff
            ratio debye/constant tracks eps'(f)/Dk within 0.5%
            at 50 GHz.

Fixture: symmetric stripline, er 2.2, b = 0.5 mm, w = 2.0 mm
(w/b = 4, the banked p36 anchor regime), box width 22 cells at
dx = 1/6 mm with the strip on cells 5..16 - EXACTLY centered, so
the odd n=1 transverse mode (cutoff 27.6 GHz) is symmetry-blocked
and the first even mode (n=2, 55.2 GHz) stays above band. L/2L
gamma extraction (ports drop out).

K2 KA GATES (run with --only k2)
  cohn      Cohn Z0 + eps_eff within 2% at 30 and 50 GHz, >=8
            cells/w.
  conv      grid convergence 4 -> 8 -> 16 cells/w: |Z0 - Cohn|
            monotone nonincreasing at 30 GHz.
  boxmode   empty-cavity resonance placement vs analytic within 1%.
  lossy_res peaks finite with loss on, no >0 dB gain, passivity +
            reciprocity.

Every gate records tolerance AND measured value; the JSON is the
receipt - a failed gate stays in the file as pass:false.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))

from mom.board import board_to_mom                       # noqa: E402
from mom.materials import (djordjevic, hammerstad,       # noqa: E402
                           kk_residual)
from mom.ports import s_from_y, t_from_s, two_port_y     # noqa: E402
from mom.shielded import Stack                           # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, Polygon, Stackup, StackupLayer)

C0 = 299792458.0
ETA0 = 376.730313668
ER = 2.2
B_MM = 0.5                  # plate spacing (two 0.25 mm cores)
DX = 1.0 / 6.0              # mm
NYC = 22                    # box width cells; strip on 5..16
W_MM = 12 * DX              # 2.0 mm, w/b = 4
BOX_W = NYC * DX            # 3.6667 mm
Y0S, Y1S = 5 * DX, 17 * DX  # strip edges
L1_MM, L2_MM = 6.0, 12.0
SIGMA = 5.8e7
TAND = 0.02
NM = 1_000_000
OUT = ROOT / "validation" / "p40_ka.json"


def rect(xa, ya, xb, yb):
    return Polygon(outline=(
        (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
        (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))


def thru_geom(length_mm, er=ER, b_mm=B_MM, y0=Y0S, y1=Y1S,
              box_w=BOX_W):
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(b_mm / 2 * NM), epsilon_r=er),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(b_mm / 2 * NM), epsilon_r=er),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    return BoardGeometry(
        source="synthetic://p40-thru", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (rect(0, 0, length_mm, box_w),),
                                net="GND"),
            CopperLayerGeometry("In1.Cu",
                                (rect(0, y0, length_mm, y1),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu",
                                (rect(0, 0, length_mm, box_w),),
                                net="GND")),
        nets=("SIG", "GND"))


def gamma_l2l_unwrapped(s_l, s_2l, dl, beta_hint):
    """Branch-safe L/2L gamma for beta dl > pi (the banked
    ports.gamma_from_l2l is valid only below): alpha from the
    DECAYING eigenvalue's magnitude (sign-safe at any dl), beta
    unwrapped with the analytic TEM hint."""
    m = t_from_s(s_2l) @ np.linalg.inv(t_from_s(s_l))
    ev = np.linalg.eigvals(m)
    lam = ev[np.argmin(np.abs(ev))]       # e^{-gamma dl}, |.| < 1
    alpha = -np.log(np.abs(lam)) / dl
    ang = -np.angle(lam)                  # beta dl mod 2 pi
    k = np.round((beta_hint * dl - ang) / (2 * np.pi))
    return alpha + 1j * (ang + 2 * np.pi * k) / dl


def gamma_at(freq, sigma, tan_d, dx_mm=DX, rough=None,
             stack_fn=None):
    """L/2L propagation constant on the fixture."""
    ss = []
    for ll in (L1_MM, L2_MM):
        m = board_to_mom(thru_geom(ll), dx_mm=dx_mm,
                         sigma=sigma, tan_d=tan_d)
        if rough is not None:
            m.rz.rough = rough
        if stack_fn is not None:
            m.rz.set_stack(stack_fn(freq))
        y = two_port_y(m.rz, freq)
        ss.append((s_from_y(y), ll))
    (s1, l1), (s2, l2) = ss
    beta_hint = 2 * np.pi * freq * np.sqrt(ER) / C0
    return gamma_l2l_unwrapped(s1, s2, (l2 - l1) * 1e-3, beta_hint)


def cohn_z0(w_m, b_m, er):
    """Cohn's exact zero-thickness stripline Z0 (elliptic)."""
    from scipy.special import ellipk
    x = np.pi * w_m / (2 * b_m)
    k = 1.0 / np.cosh(x)
    kp = np.tanh(x)
    return (ETA0 / (4 * np.sqrt(er))) * ellipk(k ** 2) \
        / ellipk(kp ** 2)


def wheeler_alpha_c(freq, w_m, b_m, er, sigma):
    """Incremental-inductance alpha_c on Cohn Z0. EVERY conductor
    surface recedes by dn: the two plane faces (b + 2dn), the two
    strip faces - for a zero-thickness strip each face-to-plane gap
    grows dn, a second b + 2dn - and the two strip edges
    (w - 2dn). Net: (w - 2dn, b + 4dn). Recovers the exact
    parallel-plate anchor 2 Rs sqrt(er)/(eta0 b) as w/b -> inf
    (receding only b+2dn, the textbook zero-t shortcut, misses the
    strip faces and lands at HALF the anchor - convicted here
    numerically)."""
    rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / sigma)
    dn = 1e-9
    z0 = cohn_z0(w_m, b_m, er)
    z1 = cohn_z0(w_m - 2 * dn, b_m + 4 * dn, er)
    return rs * np.sqrt(er) / (2 * z0 * ETA0) * (z1 - z0) / dn


def run_k1():
    out = {"fixture": {"er": ER, "b_mm": B_MM, "w_mm": W_MM,
                       "box_w_mm": round(BOX_W, 4), "dx_mm":
                       round(DX, 4), "l_mm": [L1_MM, L2_MM],
                       "cells_per_w": 12}}
    gates = {}

    # --- kk: Debye causality ---
    eps = djordjevic(4.2, TAND)
    res = kk_residual(eps)
    gates["kk"] = {"measured": res, "tol": 1e-3,
                   "pass": bool(res < 1e-3),
                   "note": "Djordjevic(4.2, 0.02) subtracted-KK "
                           "residual, 0.1-60 GHz"}

    # --- alpha_c / alpha_d at 10/30/50 GHz ---
    for kind, sg, td in (("alpha_c", SIGMA, None),
                         ("alpha_d", None, TAND)):
        rows = []
        ok = True
        for fg in (10.0, 30.0, 50.0):
            f = fg * 1e9
            g = gamma_at(f, sg, td)
            a_sim = float(np.real(g))
            if kind == "alpha_c":
                rs = np.sqrt(np.pi * f * 4e-7 * np.pi / SIGMA)
                a_ref = 2 * rs * np.sqrt(ER) / (ETA0 * B_MM * 1e-3)
                a_whl = float(wheeler_alpha_c(
                    f, W_MM * 1e-3, B_MM * 1e-3, ER, SIGMA))
            else:
                a_ref = np.pi * f * np.sqrt(ER) * TAND / C0
                a_whl = None
            ratio = a_sim / a_ref
            ok = ok and abs(ratio - 1) < 0.15
            rows.append({"f_ghz": fg, "alpha_sim_np_m": a_sim,
                         "alpha_anchor_np_m": float(a_ref),
                         "alpha_wheeler_np_m": a_whl,
                         "ratio": float(ratio)})
            print(f"  {kind} {fg:4.0f} GHz  sim {a_sim:.4f}  "
                  f"anchor {a_ref:.4f}  ratio {ratio:.4f}",
                  flush=True)
        gates[kind] = {"rows": rows, "tol": 0.15, "pass": bool(ok)}

    # --- rough: multiplier actually applied (30 GHz) ---
    f = 30.0e9
    kf = hammerstad(0.5, sigma=SIGMA)
    g_s = gamma_at(f, SIGMA, None)
    g_r = gamma_at(f, SIGMA, None, rough=kf)
    k_meas = float(np.real(g_r) / np.real(g_s))
    k_model = float(kf(f))
    gates["rough"] = {
        "k_measured": k_meas, "k_model": k_model,
        "tol": 0.03, "pass": bool(abs(k_meas / k_model - 1) < 0.03),
        "note": "hammerstad Rq=0.5um alpha ratio rough/smooth "
                "at 30 GHz"}
    print(f"  rough  K_meas {k_meas:.4f}  K_model {k_model:.4f}",
          flush=True)

    # --- debye: per-frequency stack actually applied (50 GHz) ---
    f = 50.0e9
    eps_fn = djordjevic(ER, TAND)

    def stack_fn(freq):
        e = complex(eps_fn(freq))
        return Stack(((e, B_MM / 2 * 1e-3), (e, B_MM / 2 * 1e-3)), 1)

    def eps_eff(g, freq):
        return (float(np.imag(g)) * C0 / (2 * np.pi * freq)) ** 2

    g_c = gamma_at(f, None, TAND)
    g_dby = gamma_at(f, None, TAND, stack_fn=stack_fn)
    r_meas = eps_eff(g_dby, f) / eps_eff(g_c, f)
    r_model = float(np.real(eps_fn(f))) / ER
    gates["debye"] = {
        "eps_eff_ratio_measured": float(r_meas),
        "eps_ratio_model": r_model,
        "tol": 0.005,
        "pass": bool(abs(r_meas / r_model - 1) < 0.005),
        "note": "eps_eff ratio debye/constant vs eps'(50G)/Dk"}
    print(f"  debye  ratio_meas {r_meas:.5f}  model {r_model:.5f}",
          flush=True)

    out["gates"] = gates
    out["pass"] = bool(all(g["pass"] for g in gates.values()))
    return out


# --- K2 fixture: w/b = 4 scaled so 4 cells/w still meets
# lambda/20 at 30 GHz and the strip centers exactly on every grid
# in the 4 -> 8 -> 16 cells/w ladder (box = 2 w). Even n=2
# transverse mode cutoff 84 GHz; odd n=1 (42 GHz) symmetry-blocked.
W2, B2, BOX2 = 1.2, 0.3, 2.4
Y02, Y12 = 0.6, 1.8
L2A, L2B = 4.8, 9.6


def z0_gamma(freq, dx_mm, tan_d=1e-5):
    """(gamma, Z0) of the K2 line. Z0 from the port-C-free
    off-diagonal: Y12 = -1/(Z0 sinh(gamma L)) (the p31 gate_ports
    line convention); tiny tan_d makes the decaying eigenvalue
    pick deterministic."""
    ss, y_l1 = [], None
    for ll in (L2A, L2B):
        m = board_to_mom(thru_geom(ll, er=ER, b_mm=B2, y0=Y02,
                                   y1=Y12, box_w=BOX2),
                         dx_mm=dx_mm, sigma=None, tan_d=tan_d)
        y = two_port_y(m.rz, freq)
        if y_l1 is None:
            y_l1 = y
        ss.append(s_from_y(y))
    beta_hint = 2 * np.pi * freq * np.sqrt(ER) / C0
    g = gamma_l2l_unwrapped(ss[0], ss[1], (L2B - L2A) * 1e-3,
                            beta_hint)
    z0 = -1.0 / (y_l1[0, 1] * np.sinh(g * L2A * 1e-3))
    return g, complex(z0)


def _bisect(fn, flo, fhi, iters=60):
    vlo = fn(flo)
    for _ in range(iters):
        fm = 0.5 * (flo + fhi)
        vm = fn(fm)
        if vm == 0.0:
            return fm
        if (vm > 0) == (vlo > 0):
            flo, vlo = fm, vm
        else:
            fhi = fm
    return 0.5 * (flo + fhi)


def run_k2():
    from mom.shielded import y_total
    from mom.via import via_tm_tables
    gates = {}

    # --- (a) cohn: Z0 + eps_eff at 30/50 GHz, 8 cells/w ---
    z_ref = float(cohn_z0(W2 * 1e-3, B2 * 1e-3, ER))
    rows, ok = [], True
    for fg in (30.0, 50.0):
        g, z0 = z0_gamma(fg * 1e9, W2 / 8)
        ee = (float(np.imag(g)) * C0 / (2 * np.pi * fg * 1e9)) ** 2
        ez = abs(z0.real / z_ref - 1)
        ea = abs(ee / ER - 1)
        ok = ok and ez < 0.02 and ea < 0.02
        rows.append({"f_ghz": fg, "z0_sim": round(z0.real, 3),
                     "z0_cohn": round(z_ref, 3),
                     "z0_rel_err": round(float(ez), 5),
                     "eps_eff_sim": round(ee, 4), "eps_eff_ref": ER,
                     "eps_eff_rel_err": round(float(ea), 5)})
        print(f"  cohn {fg:4.0f} GHz  Z0 {z0.real:.2f}/{z_ref:.2f} "
              f"({ez * 100:.2f}%)  eps_eff {ee:.4f}/{ER} "
              f"({ea * 100:.2f}%)", flush=True)
    gates["cohn"] = {"rows": rows, "tol": 0.02, "pass": bool(ok)}

    # --- (b) conv: 4 -> 8 -> 16 cells/w monotone at 30 GHz ---
    errs = []
    for cw in (4, 8, 16):
        _, z0 = z0_gamma(30.0e9, W2 / cw)
        errs.append({"cells_per_w": cw,
                     "z0_sim": round(z0.real, 3),
                     "abs_err_ohm": round(abs(z0.real - z_ref), 4)})
        print(f"  conv {cw:2d}/w  Z0 {z0.real:.3f}  "
              f"|err| {errs[-1]['abs_err_ohm']}", flush=True)
    mono = all(errs[i + 1]["abs_err_ohm"] <= errs[i]["abs_err_ohm"]
               for i in range(len(errs) - 1))
    gates["conv"] = {"rows": errs, "z0_cohn": round(z_ref, 3),
                     "pass": bool(mono)}

    # --- (c) boxmode: resonance placement vs analytic ---
    # uniform-fill box 6 x 4 x 3 mm, er 4.2, probe h = 0.37 c.
    # (m,n,p>=1) live in the horizontal kernel: zeros of Im(Y_TM);
    # (m,n,0) parallel-plate modes live in the VIA kernel: pole of
    # G_I at kz -> 0, located as the peak of |dbl|(f).
    ab_, bb_, cb_ = 6e-3, 4e-3, 3e-3
    erb = 4.2
    hb = 0.37 * cb_
    stb = Stack(((erb, hb), (erb, cb_ - hb)), 1)
    rows, ok = [], True
    for m, n, p in ((1, 0, 1), (0, 1, 1), (1, 1, 1)):
        krho2 = np.array([(m * np.pi / ab_) ** 2
                          + (n * np.pi / bb_) ** 2])
        f_ref = C0 / (2 * np.sqrt(erb)) * np.sqrt(
            (m / ab_) ** 2 + (n / bb_) ** 2 + (p / cb_) ** 2)

        def im_ytm(f):
            ytm, _ = y_total(f, krho2, stb)
            return float(np.imag(ytm[0]))

        f_sim = _bisect(im_ytm, f_ref * 0.97, f_ref * 1.03)
        rel = abs(f_sim / f_ref - 1)
        ok = ok and rel < 0.01
        rows.append({"mnp": [m, n, p],
                     "f_sim_ghz": round(f_sim / 1e9, 4),
                     "f_ref_ghz": round(f_ref / 1e9, 4),
                     "rel_err": float(rel), "kernel": "Y_TM"})
    for m, n in ((1, 1), (2, 1)):
        krho2 = np.array([(m * np.pi / ab_) ** 2
                          + (n * np.pi / bb_) ** 2])
        f_ref = C0 / (2 * np.sqrt(erb)) * np.sqrt(
            (m / ab_) ** 2 + (n / bb_) ** 2)

        def negdbl(f):
            k = via_tm_tables(f, krho2, stb, 1)
            return -abs(complex(k["dbl"][0]))

        # golden-section-ish peak of |dbl| via scan + refine
        fs = np.linspace(f_ref * 0.97, f_ref * 1.03, 121)
        vals = [negdbl(f) for f in fs]
        i0 = int(np.argmin(vals))
        lo = fs[max(i0 - 1, 0)]
        hi = fs[min(i0 + 1, len(fs) - 1)]
        fs2 = np.linspace(lo, hi, 201)
        f_sim = float(fs2[int(np.argmin([negdbl(f) for f in fs2]))])
        rel = abs(f_sim / f_ref - 1)
        ok = ok and rel < 0.01
        rows.append({"mnp": [m, n, 0],
                     "f_sim_ghz": round(f_sim / 1e9, 4),
                     "f_ref_ghz": round(f_ref / 1e9, 4),
                     "rel_err": float(rel), "kernel": "via G_I"})
    for r in rows:
        print(f"  boxmode {r['mnp']}  {r['f_sim_ghz']:.3f} vs "
              f"{r['f_ref_ghz']:.3f} GHz  ({r['rel_err']:.2e})",
              flush=True)
    gates["boxmode"] = {"rows": rows, "tol": 0.01, "pass": bool(ok)}

    # --- (d) lossy_res: 25-50 GHz sweep, full loss + roughness,
    # strip shifted one cell OFF center so the odd transverse mode
    # (27.6 GHz cutoff) is excitable ---
    kf = hammerstad(0.5, sigma=SIGMA)
    fs = np.linspace(25e9, 50e9, 51)
    s21 = np.empty(len(fs))
    sv = np.empty(len(fs))
    rc = np.empty(len(fs))
    m = board_to_mom(
        thru_geom(L1_MM, y0=4 * DX, y1=16 * DX), dx_mm=DX,
        sigma=SIGMA, tan_d=TAND)
    m.rz.rough = kf
    for i, f in enumerate(fs):
        y = two_port_y(m.rz, f)
        s = s_from_y(y)
        s21[i] = abs(s[1, 0])
        sv[i] = float(np.linalg.svd(s, compute_uv=False)[0])
        rc[i] = float(abs(s[0, 1] - s[1, 0]))
    db = 20 * np.log10(np.maximum(s21, 1e-30))
    i0 = int(np.argmin(db))
    # 3-dB-width Q of the deepest notch (None if band-edge/shallow)
    q = None
    if 0 < i0 < len(fs) - 1 and db[i0] < np.median(db) - 3.0:
        half = db[i0] + 3.0
        ilo = i0
        while ilo > 0 and db[ilo] < half:
            ilo -= 1
        ihi = i0
        while ihi < len(fs) - 1 and db[ihi] < half:
            ihi += 1
        bw = fs[ihi] - fs[ilo]
        q = float(fs[i0] / bw) if bw > 0 else None
    ok = bool(np.max(sv) < 1.0 and np.max(rc) < 1e-8
              and np.max(db) <= 1e-9
              and (q is None or q < 1e4))
    gates["lossy_res"] = {
        "band_ghz": [25, 50], "points": len(fs),
        "sv_max": float(np.max(sv)), "recip_max": float(np.max(rc)),
        "s21_db_max": float(np.max(db)),
        "deepest_notch": {"f_ghz": round(float(fs[i0] / 1e9), 3),
                          "s21_db": round(float(db[i0]), 2),
                          "q_3db": q},
        "pass": ok,
        "note": "asymmetric strip, sigma+tan_d+hammerstad(0.5um); "
                "q_3db None = no >3 dB notch (still passive)"}
    print(f"  lossy_res sv_max {np.max(sv):.6f}  recip "
          f"{np.max(rc):.2e}  notch {fs[i0] / 1e9:.1f} GHz "
          f"{db[i0]:.2f} dB  Q {q}", flush=True)

    out = {"fixture_k2": {"er": ER, "b_mm": B2, "w_mm": W2,
                          "box_w_mm": BOX2, "l_mm": [L2A, L2B]},
           "gates": gates,
           "pass": bool(all(g["pass"] for g in gates.values()))}
    return out


def run_k3():
    """Spectral matrix-free vs dense LU, WITH conductor loss +
    roughness + lossy dielectric, 30 GHz, fixture fits both.
    Gate: |dS| <= 0.05 dB elementwise on |S| in dB (plus the raw
    complex max recorded)."""
    from mom.board import MomBoardModel, solve_iports
    from mom.rooftop import MultiRooftopZ
    from mom.spectral import solve_iports_spectral
    nx, ny = 48, 24
    mask = np.zeros((nx, ny), bool)
    mask[:, 10:14] = True
    st = Stack(((2.2 * (1 - 0.02j), 0.5e-3),
                (2.2 * (1 - 0.02j), 1.0e-3),
                (2.2 * (1 - 0.02j), 0.5e-3)), 1)
    ml = MultiRooftopZ(24e-3, 12e-3, nx, ny, [(1, mask)], st,
                       km=6, sigma=SIGMA)
    ml.set_rough(hammerstad(0.5, sigma=SIGMA))
    iports = [(0, 6, 11, 'ground'), (0, 41, 12, 'ground')]
    m = MomBoardModel(rz=ml, ports=iports,
                      meta={"vias": [], "iports": iports})
    f = 30.0e9
    s_dense, _ = solve_iports(m, f)
    s_spec, _, info = solve_iports_spectral(m, f, tol=1e-10)
    d_cplx = float(np.max(np.abs(s_spec - s_dense)))
    with np.errstate(divide="ignore"):
        db_d = 20 * np.log10(np.maximum(np.abs(s_dense), 1e-30))
        db_s = 20 * np.log10(np.maximum(np.abs(s_spec), 1e-30))
    sig = np.abs(s_dense) > 1e-6
    d_db = float(np.max(np.abs(db_s - db_d)[sig]))
    ok = d_db <= 0.05 and max(info["relres"]) < 1e-8
    print(f"  k3 spectral-vs-dense  |dS|_db {d_db:.2e}  "
          f"|dS|_cplx {d_cplx:.2e}  relres "
          f"{max(info['relres']):.1e}  iters {info['iters']}",
          flush=True)
    return {"f_ghz": 30.0, "sigma": SIGMA, "tan_d": 0.02,
            "roughness": "hammerstad:0.5",
            "n_dofs": int(ml.n),
            "ds_db_max": d_db, "ds_complex_max": d_cplx,
            "gmres_relres": info["relres"],
            "gmres_iters": info["iters"],
            "tol_db": 0.05, "pass": bool(ok),
            "gates": {"spectral_vs_dense": {
                "measured_db": d_db, "tol": 0.05,
                "pass": bool(ok)}}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("k1", "k2", "k3"),
                    default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    rep = json.loads(OUT.read_text()) if OUT.exists() else \
        {"id": "p40_ka"}
    try:
        rev = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True).stdout.strip()
    except Exception:                            # noqa: BLE001
        rev = None
    sections = []
    if args.only in (None, "k1"):
        sections.append(("k1", run_k1))
    if args.only in (None, "k2"):
        sections.append(("k2", run_k2))
    if args.only in (None, "k3"):
        sections.append(("k3", run_k3))
    ok = True
    for name, fn in sections:
        print(f"== {name} ==", flush=True)
        sec = fn()
        sec["utc"] = datetime.now(timezone.utc).isoformat()
        sec["git_rev"] = rev
        rep[name] = sec
        ok = ok and sec["pass"]
    rep["wall_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict)
                          else v) for k, v in rep.items()},
                     indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
