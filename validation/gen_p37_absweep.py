# SPDX-License-Identifier: Apache-2.0
"""M3.8 item 3 gates: absweep v2 (bounded relative weighting +
CV pole order + passivity clamp) on the Pozar filter (0.1 dB,
<= 12 points - the M3.7 near-miss retried) AND the branch-line
4-port (0.2 dB, <= 12 points). Merges "absweep_v2" into
reports/p37_thick.json.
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

import gen_p36_bench as gb  # noqa: E402
from mom.absweep import absweep  # noqa: E402
from mom.ports import nport_y, s_from_y  # noqa: E402


class _Stop(Exception):
    pass


def _capture(builder):
    cap = {}

    def fake_sweep(rz, ports, freqs, cp=None):
        cap["rz"] = rz
        cap["ports"] = ports
        raise _Stop()

    real = gb.sweep
    gb.sweep = fake_sweep
    try:
        builder()
    except _Stop:
        pass
    finally:
        gb.sweep = real
    return cap["rz"], cap["ports"]


def _gate(builder, f0, f1, tol_verify, name):
    rz, ports = _capture(builder)
    xp = gb._xp()
    calls = {"n": 0}

    def oracle(f):
        calls["n"] += 1
        return s_from_y(nport_y(rz, float(f), ports, xp=xp))

    t0 = time.time()
    model, solved, info = absweep(oracle, f0, f1, tol_db=0.05,
                                  max_pts=12, verbose=True)
    rng = np.random.default_rng(11)
    ver = f0 + 0.03e9 + rng.random(6) * (f1 - f0 - 0.06e9)
    errs = []
    for f in ver:
        s_true = oracle(float(f))
        s_fit = model(float(f))
        a, b = np.abs(s_fit), np.abs(s_true)
        m = (a > 1e-5) | (b > 1e-5)
        errs.append(float(np.max(np.abs(
            20 * np.log10(np.maximum(a[m], 1e-12))
            - 20 * np.log10(np.maximum(b[m], 1e-12))))))
    return {"structure": name,
            "solved_points": len(solved),
            "npairs": info.get("npairs"),
            "converged": info["converged"],
            "max_model_smag": info["max_smag"],
            "verify_err_db": [round(e, 4) for e in errs],
            "verify_err_max_db": round(max(errs), 4),
            "wall_s": round(time.time() - t0, 1),
            "gate": bool(len(solved) <= 12
                         and max(errs) <= tol_verify
                         and info["max_smag"] <= 1.0 + 1e-6)}


def main():
    out = {"pozar": _gate(gb.bench_pozar, 1.2e9, 2.8e9, 0.1,
                          "pozar87 2-port"),
           "branchline": _gate(gb.bench_branchline, 1.4e9, 2.6e9,
                               0.2, "branch-line 4-port")}
    out["gate"] = bool(out["pozar"]["gate"]
                       and out["branchline"]["gate"])
    rp = R / "p37_thick.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p37_thick"}
    rep["absweep_v2"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
