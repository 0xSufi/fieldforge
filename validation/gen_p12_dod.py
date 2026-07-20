# SPDX-License-Identifier: Apache-2.0
"""Assemble validation/reports/p12_dod.{json,png} — DoD board through
the ffdtd engine vs the P0 openEMS reference (identical mesh).

Inputs (produced beforehand):
  reports/dod_ffdtd/report-ffdtd.json + *-ffdtd.s4p   (server GPU run)
  reports/dod_jetson_csi0/jetson-orin-baseboard.s4p   (P0 openEMS ref)
  reports/dod_jetson_csi0/exc1/runner.log             (openEMS timing)

Usage: python3 validation/gen_p12_dod.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))

R = Path(__file__).resolve().parent / "reports"


def main():
    import skrf
    ff_meta = json.loads((R / "dod_ffdtd" / "report-ffdtd.json").read_text())
    ff = skrf.Network(str(R / "dod_ffdtd" / ff_meta["touchstone"]))
    oe = skrf.Network(str(R / "dod_jetson_csi0" / "jetson-orin-baseboard.s4p"))

    # openEMS baseline timing from the P0 runner log (per excitation)
    log = (R / "dod_jetson_csi0" / "exc1" / "runner.log").read_text()
    m = re.search(r"Time for (\d+) iterations with ([\d.]+) cells : "
                  r"([\d.]+) sec", log)
    oe_per = float(m.group(3))
    oe_total = oe_per * 4
    conv = re.findall(r"Energy: ~\S+ \(([-\d.]+)dB\)", log)
    oe_final_db = float(conv[-1]) if conv else None

    band_lo, band_hi = 5e8, 3e9
    fb = ff.f[(ff.f >= band_lo) & (ff.f <= band_hi)]

    # instrument validity per excitation column: a passive network must
    # have |S_jj| <= 0 dB; ffdtd columns whose own reflection shows
    # GAIN mark the GPU V/I port out of its validated regime at that
    # site (here: ports 2/4 sit on pads across the series break - the
    # P0 quality-audit carry-over about pad-adjacent endpoints)
    valid_cols, invalid = [], {}
    for j in range(4):
        peak = float(np.max(20 * np.log10(np.abs(ff.s[:, j, j]) + 1e-15)))
        if peak <= 0.5:
            valid_cols.append(j)
        else:
            invalid[f"port{j + 1}"] = round(peak, 1)
    worst = {}
    for j in valid_cols:
        for i in range(4):
            a = np.interp(fb, ff.f,
                          20 * np.log10(np.abs(ff.s[:, i, j]) + 1e-15))
            b = np.interp(fb, oe.f,
                          20 * np.log10(np.abs(oe.s[:, i, j]) + 1e-15))
            live = (a > -25) & (b > -25)
            if live.any():
                worst[f"S{i + 1}{j + 1}"] = round(
                    float(np.max(np.abs(a[live] - b[live]))), 3)

    report = {
        "id": "p12_dod",
        "title": "P1.2-7 DoD: Jetson Orin CSI0 pair via ffdtd vs P0 "
                 "openEMS reference, identical mesh",
        "board": ff_meta.get("simspec", "jetson-orin-baseboard"),
        "cells": ff_meta["cells"],
        "wallclock": {
            "ffdtd_s": ff_meta["wallclock_s"],
            "ffdtd_hw": "RTX 3090 (binyu@server)",
            "ffdtd_nsteps": ff_meta["nsteps"],
            "openems_s": round(oe_total, 0),
            "openems_hw": "dev box CPU 8t (P0 recorded artifact)",
            "openems_nsteps": 80000,
            "speedup": round(oe_total / ff_meta["wallclock_s"], 1),
        },
        "comparison": {
            "band_hz": [band_lo, band_hi],
            "note": "GPU-port validated band (p12_canon); entries gated "
                    "where BOTH engines > -25 dB (signal-level)",
            "worst_dS_db": worst,
            "max_dS_db": max(worst.values()),
            "instrument_invalid_ports": invalid,
            "invalid_note": "ffdtd |S_jj| > 0 dB (non-passive) = GPU "
                            "V/I port out of validated regime at pad "
                            "sites across this pair's series break; "
                            "columns excluded from gating, flagged for "
                            "the ports lane (COORDINATION). openEMS "
                            "reads a clean full-reflection there.",
        },
        "convergence_caveat": {
            "openems_final_energy_db": oe_final_db,
            "note": "the P0 reference hit max_timesteps at ~-19 dB "
                    "energy (its own log warns) - residual ringing "
                    "ripples its S-params and floors any |dS| metric; "
                    "ffdtd ran fixed 40k steps (similar regime). Both "
                    "under-convergences are documented, same-mesh.",
        },
    }
    (R / "p12_dod.json").write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (i, j), ttl in ((axes[0], (1, 0), "S21 (through)"),
                            (axes[1], (0, 0), "S11")):
        ax.plot(ff.f / 1e9, 20 * np.log10(np.abs(ff.s[:, i, j]) + 1e-15),
                label="ffdtd (3090)")
        ax.plot(oe.f / 1e9, 20 * np.log10(np.abs(oe.s[:, i, j]) + 1e-15),
                "--", label="openEMS (P0 ref)")
        ax.axvspan(band_hi / 1e9, ff.f.max() / 1e9, alpha=0.08,
                   color="gray")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("GHz")
        ax.legend(fontsize=7)
    fig.suptitle(
        f"DoD: {report['cells'] / 1e6:.1f} Mcells - ffdtd "
        f"{report['wallclock']['ffdtd_s']:.0f}s vs openEMS "
        f"{report['wallclock']['openems_s']:.0f}s "
        f"({report['wallclock']['speedup']}x); max |dS| "
        f"{report['comparison']['max_dS_db']:.2f} dB in-band", fontsize=9)
    fig.tight_layout()
    fig.savefig(R / "p12_dod.png", dpi=110)
    print(json.dumps(report["wallclock"], indent=2))
    print("max_dS_db:", report["comparison"]["max_dS_db"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
