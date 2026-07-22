# SPDX-License-Identifier: Apache-2.0
"""MoM M3.1 report: PEC-sphere RCS vs exact Mie, delta-gap strip
dipole, Z symmetry, refinement order. CPU-only (dense LU); mirrors
the `mom` CI tier gates and records the actual numbers."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
R = Path(__file__).resolve().parent / "reports"

from mom.efie import assemble, backscatter_rcs, plane_wave_rhs
from mom.mesh import build_rwg, icosphere, strip
from mom.mie import pec_sphere_backscatter


def sphere_rcs_db_err(ka, subdiv):
    a = 1.0
    k = ka / a
    v, t = icosphere(subdiv, a)
    r = build_rwg(v, t)
    Z = assemble(v, t, r, k)
    sym = float(np.linalg.norm(Z - Z.T) / np.linalg.norm(Z))
    I = np.linalg.solve(Z, plane_wave_rhs(v, t, r, k))
    sig = backscatter_rcs(v, t, r, k, I) / (np.pi * a * a)
    mie = pec_sphere_backscatter(ka)
    return 10 * np.log10(sig / mie), sym, len(r["len_e"])


def dipole_scan():
    lam, w = 1.0, 1.0 / 150
    k = 2 * np.pi / lam
    out = []
    for L in np.linspace(0.44, 0.50, 7):
        v, t = strip(L, w, 40, 1)
        r = build_rwg(v, t)
        Z = assemble(v, t, r, k)
        ze = 0.5 * (v[r["edge_v"][:, 0], 2] + v[r["edge_v"][:, 1], 2])
        horiz = np.isclose(v[r["edge_v"][:, 0], 2],
                           v[r["edge_v"][:, 1], 2])
        cand = np.where(horiz)[0]
        fe = cand[np.argmin(np.abs(ze[cand]))]
        V = np.zeros(len(ze), complex)
        V[fe] = r["len_e"][fe]
        zin = 1.0 / (np.linalg.solve(Z, V)[fe] * r["len_e"][fe])
        out.append((float(L), float(zin.real), float(zin.imag)))
    return out


def main():
    t0 = time.time()
    rep = {"id": "p30_mom", "engine": "mom M3.1 (RWG EFIE, dense LU)"}

    # gate (a): RCS vs Mie, 8 points across ka 0.5-5
    pts = []
    for ka, sub in [(0.5, 2), (0.8, 2), (1.0, 2), (1.4, 2), (2.0, 2),
                    (3.0, 3), (4.0, 3), (5.0, 3)]:
        err, sym, ne = sphere_rcs_db_err(ka, sub)
        pts.append({"ka": ka, "subdiv": sub, "Ne": ne,
                    "err_db": round(float(err), 3)})
        print(f"ka {ka}: {err:+.3f} dB (Ne={ne}, sym={sym:.1e})",
              flush=True)
    worst = max(abs(p["err_db"]) for p in pts)
    rep["gate_a"] = {"points": pts, "worst_abs_db": worst,
                     "pass": bool(worst <= 1.0)}

    # gate (c): symmetry at ka=1, subdiv 2 (recomputed above)
    _, sym, _ = sphere_rcs_db_err(1.0, 2)
    rep["gate_c"] = {"rel_asym": sym, "pass": bool(sym < 1e-10)}

    # gate (d): refinement at ka=1, subdiv 1..3; observed order from
    # e ~ C h^p with h halving per subdivision
    errs = []
    for sub in (1, 2, 3):
        e, _, ne = sphere_rcs_db_err(1.0, sub)
        errs.append({"subdiv": sub, "Ne": ne,
                     "err_db": round(float(e), 4)})
        print(f"refine subdiv {sub}: {e:+.4f} dB (Ne={ne})", flush=True)
    e_abs = [abs(x["err_db"]) for x in errs]
    orders = [float(np.log2(e_abs[i] / e_abs[i + 1]))
              for i in range(2) if e_abs[i + 1] > 0]
    rep["gate_d"] = {"levels": errs,
                     "observed_order": [round(o, 2) for o in orders],
                     "pass": bool(e_abs[-1] < e_abs[0])}

    # gate (b): dipole resonance + R_in
    scan = dipole_scan()
    X = [x for _, _, x in scan]
    cross = next(i for i in range(len(X) - 1) if X[i] * X[i + 1] < 0)
    L0, L1 = scan[cross][0], scan[cross + 1][0]
    Ri = float(np.interp(0.0, [X[cross], X[cross + 1]],
                         [scan[cross][1], scan[cross + 1][1]]))
    Lr = float(np.interp(0.0, [X[cross], X[cross + 1]], [L0, L1]))
    rep["gate_b"] = {
        "scan": [{"L_lam": round(L, 3), "R": round(re, 1),
                  "X": round(im, 1)} for L, re, im in scan],
        "res_len_lam": round(Lr, 4), "R_in": round(Ri, 2),
        "pass": bool(0.47 <= Lr <= 0.49 and 65 <= Ri <= 81)}
    print(f"dipole: resonance {Lr:.4f} lambda, R_in {Ri:.2f} ohm",
          flush=True)

    rep["all_pass"] = all(rep[g]["pass"]
                          for g in ("gate_a", "gate_b", "gate_c",
                                    "gate_d"))
    rep["runtime_s"] = round(time.time() - t0, 1)
    R.mkdir(parents=True, exist_ok=True)
    (R / "p30_mom.json").write_text(json.dumps(rep, indent=2))
    print(f"all_pass={rep['all_pass']} ({rep['runtime_s']}s)")
    return 0 if rep["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
