# SPDX-License-Identifier: Apache-2.0
"""M3.7 item 2 gate: adaptive band synthesis on the Pozar Ex 8.7
benchmark filter -> merges an "absweep" section into
reports/p36_bench.json.

Gate: the rational model reproduces the 1.2-2.8 GHz band within
0.1 dB (checked against FRESH solves at verification frequencies
the sampler never saw) using <= 12 solved points, passive fit.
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


def main():
    # rebuild the benchmark filter exactly as bench_pozar does
    # (import-time reuse: call the builder up to the sweep by
    # monkeypatching sweep out is brittle - instead replicate the
    # few builder lines via the module's own function pieces)
    import types
    src_fn = gb.bench_pozar
    # cheap approach: run bench_pozar's construction by
    # temporarily replacing its sweep with a capture that raises
    captured = {}

    def fake_sweep(rz, ports, freqs, cp=None):
        captured["rz"] = rz
        captured["ports"] = ports
        raise _Stop()

    class _Stop(Exception):
        pass

    real_sweep = gb.sweep
    gb.sweep = fake_sweep
    try:
        src_fn()
    except _Stop:
        pass
    finally:
        gb.sweep = real_sweep
    rz = captured["rz"]
    ports = captured["ports"]
    xp = gb._xp()
    calls = {"n": 0}

    def oracle(f):
        calls["n"] += 1
        return s_from_y(nport_y(rz, float(f), ports, xp=xp))

    t0 = time.time()
    model, solved, info = absweep(oracle, 1.2e9, 2.8e9,
                                  tol_db=0.05, max_pts=12,
                                  verbose=True)
    wall_fit = time.time() - t0
    # verification at fresh frequencies (never sampled)
    rng = np.random.default_rng(11)
    ver = 1.25e9 + rng.random(6) * 1.5e9
    errs = []
    for f in ver:
        s_true = oracle(float(f))
        s_fit = model(float(f))
        a, b = np.abs(s_fit), np.abs(s_true)
        m = (a > 1e-5) | (b > 1e-5)
        errs.append(float(np.max(np.abs(
            20 * np.log10(np.maximum(a[m], 1e-12))
            - 20 * np.log10(np.maximum(b[m], 1e-12))))))
    out = {"solved_points": len(solved),
           "solved_freqs_ghz": [round(f / 1e9, 4) for f in solved],
           "fit_wall_s": round(wall_fit, 1),
           "converged": info["converged"],
           "max_model_smag": info["max_smag"],
           "verify_err_db": [round(e, 4) for e in errs],
           "verify_err_max_db": round(max(errs), 4),
           "gate": bool(len(solved) <= 12 and max(errs) <= 0.1
                        and info["max_smag"] <= 1.01)}
    rp = R / "p36_bench.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p36_bench"}
    rep["absweep"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
