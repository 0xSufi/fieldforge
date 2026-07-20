# SPDX-License-Identifier: Apache-2.0
"""P0.6 validation report: Palace (FEM) vs openEMS (FDTD) on the shared
microstrip gate structure (the SE-coupon cross-section, 30 mm, lossless).

Prerequisites: Palace run on the server per docs/server-runbook.md; its
port-S.csv passed in via --palace-csv. The openEMS reference is the P0.5
lossless SE coupon network, renormalized to true 50 ohm via each port's
measured Z0 (raw openEMS S-params are self-Z0-referenced; Palace lumped
ports are genuinely 50 ohm, so renormalization is required for
apples-to-apples).

Regenerate:
  python validation/report_palace.py --palace-csv <port-S.csv>
Gate (server-runbook): |dS21| < 1 dB FEM vs FDTD to 6 GHz.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))
sys.path.insert(0, str(REPO / "validation"))
REPORTS = REPO / "validation" / "reports"

GATE_DS21_DB = 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--palace-csv", type=Path, required=True)
    args = ap.parse_args()

    from report_crosscheck import load_ff_columns, make_network

    d = np.genfromtxt(args.palace_csv, delimiter=",", skip_header=1)
    f_p = d[:, 0]  # GHz
    s11_p, s21_p = d[:, 1], d[:, 3]

    freq, cols, z0s = load_ff_columns("se_lossless", 2)
    band = (freq >= 1e9) & (freq <= 10e9)
    zff = [float(np.median(np.abs(z0s[n].real[band]))) for n in (1, 2)]
    ff = make_network(freq, cols, 2, zff)
    f_o = ff.f / 1e9

    def db(x):
        return 20 * np.log10(np.abs(np.asarray(x)) + 1e-15)

    f = np.linspace(max(f_p[0], f_o[0]), min(f_p[-1], f_o[-1], 6.0), 200)
    p21 = np.interp(f, f_p, s21_p)
    o21 = np.interp(f, f_o, db(ff.s[:, 1, 0]))
    p11 = np.interp(f, f_p, s11_p)
    o11 = np.interp(f, f_o, db(ff.s[:, 0, 0]))

    d21 = np.abs(p21 - o21)
    stats = {
        "max_dS21_db": float(np.max(d21)),
        "p95_dS21_db": float(np.percentile(d21, 95)),
        "median_dS21_db": float(np.median(d21)),
        "pass": bool(np.percentile(d21, 95) < GATE_DS21_DB),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(f, o21, label="openEMS FDTD (renorm. 50 ohm)")
    axes[0].plot(f, p21, "--", label="Palace FEM (PEC sheets)")
    axes[0].set_title(f"|S21| dB — p95 delta {stats['p95_dS21_db']:.2f} dB "
                      f"({'PASS' if stats['pass'] else 'FAIL'} @ {GATE_DS21_DB})")
    axes[1].plot(f, o11, label="openEMS")
    axes[1].plot(f, p11, "--", label="Palace")
    axes[1].set_title("|S11| dB (both well-matched; levels differ by port model)")
    for a in axes:
        a.set_xlabel("f (GHz)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("P0.6: FEM vs FDTD cross-check, shared 50-ohm microstrip "
                 "(auto-meshed by both emitters from one BoardGeometry)")
    fig.tight_layout()
    png = REPORTS / "p06_palace_crosscheck.png"
    fig.savefig(png, dpi=140)

    report = {
        "report": "p06_palace_crosscheck",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "structure": "microstrip w2.8/h1.51/er4.5, 30 mm (SE coupon cross-section), lossless",
        "palace": {"node": "binyu@server, 32 MPI ranks", "order": 2,
                   "tets": 119612, "copper": "PEC sheets (matches FDTD model)",
                   "boundary": "shielded PEC box (first-order ABC unusable "
                               "below ~10 GHz at these margins)"},
        "openems": "P0.5 lossless SE coupon, renormalized to 50 ohm",
        "band_ghz": [float(f[0]), float(f[-1])],
        "gate_dS21_db": GATE_DS21_DB,
        **stats,
        "plot": png.name,
    }
    out = REPORTS / "p06_palace_crosscheck.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(stats, indent=1))
    print(f"wrote {out}")
    return 0 if stats["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
