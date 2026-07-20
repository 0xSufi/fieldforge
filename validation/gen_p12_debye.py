# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_debye.{json,png} — Debye dispersion.

Runs the fit-quality gates (CPU) and the bulk plane-wave alpha/causality
gate (GPU) and plots fit + attenuation overlays.

Usage: python3 validation/gen_p12_debye.py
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
    from pyff.debye import fit_debye
    from pyff.ffdtd import FfdtdUnavailable, load_lib
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1

    fit = fit_debye(1e8, 3e10, 4.3, 0.02)
    f = np.logspace(8, np.log10(3e10), 200)
    e = fit.eps(f)
    td = fit.tan_delta(f)
    fit_err = float(np.max(np.abs(td - 0.02)) / 0.02)

    from test_cuda_debye import SCALE_MM, _bulk_run
    fit2, tab, r1, r2, L = _bulk_run()
    ns = len(r1)
    F1 = np.fft.rfft(r1.astype(np.float64))
    F2 = np.fft.rfft(r2.astype(np.float64))
    fax = np.fft.rfftfreq(ns, d=tab.dt_norm) * C0 / SCALE_MM
    band = (fax > 5e9) & (fax < 2.6e10)
    alpha_sim = np.log(np.abs(F1[band] / F2[band])) / L
    wn = 2 * np.pi * fax[band] * SCALE_MM / C0
    alpha_an = -(wn * np.sqrt(fit2.eps(fax[band]))).imag
    rel = np.abs(alpha_sim - alpha_an) / alpha_an

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()[0]
    report = {
        "id": "p12_debye",
        "title": "P1.2 Debye dispersion (12-pole FR-4, trapezoidal ADE)",
        "hardware": gpu,
        "gates": {
            "fit_tand_flatness": {"value": fit_err, "limit": 0.05},
            "alpha_median": {"value": float(np.median(rel)), "limit": 0.03},
            "alpha_p95": {"value": float(np.percentile(rel, 95)),
                          "limit": 0.05},
        },
        "poles": len(fit.tau_s),
        "scheme": "trapezoidal exponential ADE (1D study: post 4.9%, "
                  "pre 7.8%, trap 1.6% max alpha err)",
        "cost_note": "P storage/traffic = poles x 3 x 8 B per dispersive "
                     "cell-step; 12 poles is the accuracy default, "
                     "per_decade/margin are user knobs",
        "all_pass": bool(fit_err < 0.05 and np.median(rel) <= 0.03
                         and np.percentile(rel, 95) <= 0.05),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "p12_debye.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
    ax[0].semilogx(f / 1e9, e.real)
    ax[0].set_title("eps'(f) — causal log-slope")
    ax[0].set_xlabel("GHz")
    ax[1].semilogx(f / 1e9, td * 1e3)
    ax[1].axhline(20, color="r", ls="--", lw=1)
    ax[1].set_title(f"tanD x1e3 (max err {fit_err * 100:.1f}%)")
    ax[1].set_xlabel("GHz")
    ax[2].plot(fax[band] / 1e9, alpha_an, label="analytic")
    ax[2].plot(fax[band] / 1e9, alpha_sim, ".", ms=2, label="ffdtd GPU")
    ax[2].set_title(f"alpha: median {np.median(rel) * 100:.1f}%, "
                    f"p95 {np.percentile(rel, 95) * 100:.1f}%")
    ax[2].set_xlabel("GHz")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "p12_debye.png", dpi=110)
    print(json.dumps(report["gates"], indent=2))
    print("ALL PASS" if report["all_pass"] else "FAILURES PRESENT")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
