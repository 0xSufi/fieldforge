# SPDX-License-Identifier: Apache-2.0
"""M3.8 item 2, filter gate: the Pozar Ex 8.7 coupled-line filter
re-swept with the edge-singular basis -> merges "edge_pozar" into
reports/p37_thick.json.

The rect-basis M3.7 run banked BW error 6.7% vs the exact TEM
as-built referee (p36_bench.json) - dominated by the even/odd
impedance discretization error of the 2-cell coupling gaps, which
is exactly what the edge basis fixes. Gate: BW error <= 5%. The
referee (fc_ref, bw_ref, ref_db) is read from the banked p36
report: it is exact TEM arithmetic of the as-built dims,
independent of any solver setting."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

import gen_p36_bench as gb  # noqa: E402
from mom.edgebasis import edge_dofs, nport_y_edges  # noqa: E402
from mom.ports import s_from_y  # noqa: E402


class _Stop(Exception):
    pass


def _capture():
    cap = {}

    def fake_sweep(rz, ports, freqs, cp=None):
        cap["rz"], cap["ports"] = rz, ports
        raise _Stop()

    real = gb.sweep
    gb.sweep = fake_sweep
    try:
        gb.bench_pozar()
    except _Stop:
        pass
    finally:
        gb.sweep = real
    return cap["rz"], cap["ports"]


def main():
    ml, ports = _capture()
    rz = ml.rz[0]        # single level: bit-identical RooftopZ
    ref = json.loads((R / "p36_bench.json").read_text())["pozar87"]
    freqs = np.array(ref["freqs_ghz"]) * 1e9
    xp = gb._xp()
    ne = len(edge_dofs(rz))
    print(json.dumps({"n_rect": rz.n, "n_edges": ne,
                      "xp": xp.__name__}), flush=True)
    t0 = time.time()
    s21_db = []
    sv_max, rec_max = 0.0, 0.0
    for f in freqs:
        y = nport_y_edges(rz, f, ports, xp=xp)
        s = s_from_y(y)
        sv_max = max(sv_max, float(np.linalg.svd(
            s, compute_uv=False)[0]))
        rec_max = max(rec_max, float(np.max(np.abs(s - s.T))))
        s21_db.append(20 * np.log10(max(abs(s[1, 0]), 1e-12)))
        print(json.dumps({"f_ghz": round(f / 1e9, 3),
                          "s21_db": round(s21_db[-1], 2)}),
              flush=True)
    s21_db = np.array(s21_db)
    fine = np.linspace(freqs[0], freqs[-1], 801)
    sol_fine = np.interp(fine, freqs, s21_db)
    inb = sol_fine >= sol_fine.max() - 3.0
    fc_sol = float(np.mean(fine[inb]))
    bw_sol = float(fine[inb][-1] - fine[inb][0])
    fc_ref = ref["fc_ref_ghz"] * 1e9
    bw_ref = ref["bw_ref_mhz"] * 1e6
    ref_db = np.array(ref["ref_db"])
    inband = ref_db >= ref_db.max() - 3.0
    out = {
        "n_rect": rz.n, "n_edges": ne,
        "fc_sol_ghz": fc_sol / 1e9, "bw_sol_mhz": bw_sol / 1e6,
        "fc_err_pct": abs(fc_sol - fc_ref) / fc_ref * 100,
        "bw_err_pct": abs(bw_sol - bw_ref) / bw_ref * 100,
        "bw_err_rect_pct": ref["bw_err_pct"],
        "inband_s21_err_db": float(np.max(np.abs(
            s21_db[inband] - ref_db[inband]))),
        "s21_db": [round(v, 2) for v in s21_db],
        "passivity_sv": sv_max, "recip": rec_max,
        "wall_s": round(time.time() - t0, 1)}
    out["gate"] = bool(out["bw_err_pct"] <= 5.0
                       and sv_max <= 1 + 1e-6)
    rp = R / "p37_thick.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p37_thick"}
    rep["edge_pozar"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: out[k] for k in
                      ("bw_err_pct", "bw_err_rect_pct",
                       "fc_err_pct", "inband_s21_err_db",
                       "gate", "wall_s")}, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    os.environ.setdefault("FF_MOM_GPU", "1")
    raise SystemExit(main())
