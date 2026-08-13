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
    return (ETA0 / (4 * np.sqrt(er))) * ellipk(kp ** 2) \
        / ellipk(k ** 2)


def wheeler_alpha_c(freq, w_m, b_m, er, sigma):
    """Incremental-inductance alpha_c on Cohn Z0: planes recede
    b -> b + 2dn, strip edges w -> w - 2dn (zero-thickness strip)."""
    rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / sigma)
    dn = 1e-9
    z0 = cohn_z0(w_m, b_m, er)
    z1 = cohn_z0(w_m - 2 * dn, b_m + 2 * dn, er)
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


def run_k2():
    raise SystemExit("K2 section not implemented yet")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("k1", "k2"), default=None)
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
