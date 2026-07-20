# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_sibc.{json,png} — SIBC conductor sheets.

Parallel-plate exact-TEM gates (x/y propagation) + fit accuracy.
The MSL closed-form + openEMS conducting-sheet cross-checks are the
recorded remaining sub-item (tracked in COORDINATION.md / p1-status).

Usage: python3 validation/gen_p12_sibc.py
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

OUT = Path(__file__).resolve().parent / "reports"
C0 = 299_792_458_000.0


def main():
    from pyff.ffdtd import FfdtdUnavailable, load_lib
    from pyff.sibc import fit_sibc
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1

    scale = 0.25
    fit = fit_sibc(5.8e7, 1e9, 3e10, scale, n_poles=8)
    tu = scale / C0
    w = np.logspace(np.log10(2 * np.pi * 1e9 * tu),
                    np.log10(2 * np.pi * 3e10 * tu), 120)
    zerr = np.abs(fit.zs_norm(w) - fit.zs_exact_norm(w)) \
        / np.abs(fit.zs_exact_norm(w))

    from test_cuda_sibc import _plate_run
    a_sim, a_an, _ = _plate_run(axis=0)
    rel = np.abs(a_sim - a_an) / a_an
    thr = min(0.02, 0.6 * float(np.max(a_an * 800)))
    strong = a_an * 800 >= thr
    p95 = float(np.percentile(rel[strong], 95))

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()[0]
    report = {
        "id": "p12_sibc",
        "title": "P1.2 SIBC conductor sheets (8-pole sqrt(f) fit, "
                 "recursive convolution)",
        "hardware": gpu,
        "gates": {
            "zs_fit_err_max": {"value": float(zerr.max()), "limit": 0.02},
            "plate_alpha_median": {"value": float(np.median(rel)),
                                   "limit": 0.08},
            "plate_alpha_p95_strong": {"value": p95, "limit": 0.12},
        },
        "sign_lesson": "first 2D study hand-rolled H with flipped curl "
                       "sign and 'validated' inverted sheet signs; the "
                       "CUDA energy tripwire caught the resulting gain. "
                       "Signs now follow Leontovich in the kernel's "
                       "Maxwell convention; tests pin both tangentials.",
        "remaining": "MSL closed-form alpha_c (10%) + openEMS "
                     "conducting-sheet cross-check (5%) - next block",
        "all_pass": bool(zerr.max() < 0.02 and np.median(rel) <= 0.08
                         and p95 <= 0.12),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "p12_sibc.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    f_ghz = w / (2 * np.pi * tu) / 1e9
    ax[0].semilogx(f_ghz, zerr * 100)
    ax[0].set_title("sqrt(f) fit error (%)")
    ax[0].set_xlabel("GHz")
    ax[1].plot(a_an, label="analytic Rs/(eta d)")
    ax[1].plot(a_sim, ".", ms=2, label="ffdtd SIBC")
    ax[1].set_title(f"plate alpha: med {np.median(rel) * 100:.1f}%, "
                    f"p95(strong) {p95 * 100:.1f}%")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "p12_sibc.png", dpi=110)
    print(json.dumps(report["gates"], indent=2))
    print("ALL PASS" if report["all_pass"] else "FAILURES PRESENT")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
