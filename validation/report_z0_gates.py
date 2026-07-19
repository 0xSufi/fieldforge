# SPDX-License-Identifier: Apache-2.0
"""P0.4 validation report: openEMS Z0 gates vs analytic (V0 tier).

Regenerate with:  python validation/report_z0_gates.py
Writes validation/reports/p04_z0_gates.json + p04_z0_gates.png.
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))

REPORTS = REPO / "validation" / "reports"
FBAND = (1e9, 3e9)
TOL = 0.02


def run_case(kind: str, workdir: Path) -> dict:
    from pyff.analytic import microstrip_z0, stripline_z0
    from pyff.canonical import LineSpec, microstrip_spec, stripline_spec
    from pyff.openems import line_z0, run_openems

    if kind == "microstrip":
        w, h, er = 3.0, 1.6, 4.3
        spec = microstrip_spec(LineSpec(w_mm=w, h_mm=h, eps_r=er, length_mm=40,
                                        fmax_hz=6e9, metal_cells_per_w=8,
                                        lambda_cells=25))
        ref = microstrip_z0(w / h, er)
    else:
        w, h, er = 1.0, 0.6, 4.3
        spec = stripline_spec(LineSpec(w_mm=w, h_mm=h, eps_r=er, length_mm=40,
                                       fmax_hz=6e9, metal_cells_per_w=8,
                                       lambda_cells=25))
        ref = stripline_z0(w / (2 * h), er)

    res = run_openems(spec, workdir, threads=4)
    z0_med = line_z0(res, *FBAND)

    log = (workdir / "runner.log").read_text()
    m = re.findall(r"Timestep:\s+(\d+).*Energy: ~\S+ \((-?[\d.]+)dB\)", log)
    timesteps, energy_db = (int(m[-1][0]), float(m[-1][1])) if m else (None, None)

    return {
        "structure": kind,
        "params": {"w_mm": w, "h_mm": h if kind == "microstrip" else 2 * h,
                   "eps_r": er, "note": "h_mm is b (plane spacing) for stripline"},
        "grid": [len(spec.grid_x), len(spec.grid_y), len(spec.grid_z)],
        "z0_sim_ohm": z0_med,
        "z0_analytic_ohm": ref,
        "delta_pct": float(100 * (z0_med - ref) / ref),
        "tolerance_pct": 100 * TOL,
        "pass": bool(abs(z0_med - ref) / ref < TOL),
        "band_hz": list(FBAND),
        "timesteps": timesteps,
        "final_energy_db": energy_db,
        "freq_hz": [float(f) for f in res.freq_hz],
        "z0_re": [float(v) for v in res.ports[res.excited_port].z0.real],
    }


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    cases = []
    with TemporaryDirectory(prefix="ffz0gates-") as td:
        for kind in ("microstrip", "stripline"):
            cases.append(run_case(kind, Path(td) / kind))
            c = cases[-1]
            print(f"{kind}: Z0 {c['z0_sim_ohm']:.3f} vs {c['z0_analytic_ohm']:.3f} "
                  f"({c['delta_pct']:+.2f}%) {'PASS' if c['pass'] else 'FAIL'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, c in zip(axes, cases):
        f = np.asarray(c["freq_hz"]) / 1e9
        ax.plot(f, c["z0_re"], label="openEMS Re(Z0)")
        ax.axhline(c["z0_analytic_ohm"], color="k", ls="--", lw=1,
                   label=f"analytic {c['z0_analytic_ohm']:.2f} $\\Omega$")
        ax.axhspan(c["z0_analytic_ohm"] * (1 - TOL), c["z0_analytic_ohm"] * (1 + TOL),
                   color="green", alpha=0.12, label="±2% gate")
        ax.axvspan(c["band_hz"][0] / 1e9, c["band_hz"][1] / 1e9, color="gray",
                   alpha=0.15, label="measurement band")
        ax.set_xlim(0.3, 6)
        ax.set_ylim(c["z0_analytic_ohm"] * 0.85, c["z0_analytic_ohm"] * 1.15)
        ax.set_title(f"{c['structure']}: {c['delta_pct']:+.2f}% "
                     f"({'PASS' if c['pass'] else 'FAIL'})")
        ax.set_xlabel("f (GHz)")
        ax.set_ylabel("Z0 (ohm)")
        ax.legend(fontsize=7)
    fig.suptitle("P0.4 V0 gates: FDTD Z0 vs analytic (auto-meshed, zero manual edits)")
    fig.tight_layout()
    png = REPORTS / "p04_z0_gates.png"
    fig.savefig(png, dpi=140)

    out = REPORTS / "p04_z0_gates.json"
    slim = [{k: v for k, v in c.items() if k not in ("freq_hz", "z0_re")}
            for c in cases]
    out.write_text(json.dumps({
        "report": "p04_z0_gates",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "solver": "openEMS (local build, see docs/headless-kicad.md env)",
        "cases": slim,
        "all_pass": all(c["pass"] for c in cases),
        "plot": png.name,
    }, indent=2) + "\n")
    print(f"wrote {out}")
    return 0 if all(c["pass"] for c in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
