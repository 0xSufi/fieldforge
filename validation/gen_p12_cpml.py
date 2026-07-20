# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_cpml.{json,png} — P1.2-1 CPML gates.

Usage: python3 validation/gen_p12_cpml.py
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

from pyff.scenarios_cpml import (energy_decay, graded_axis, normal_incidence,
                                 oblique_incidence, stripline_termination)

OUT = Path(__file__).resolve().parent / "reports"


def main():
    normal = normal_incidence()
    oblique = oblique_incidence()
    graded = graded_axis()
    energy = energy_decay()
    strip = stripline_termination()

    gates = {
        "normal_incidence_db": (normal["reflection_db"], -60.0),
        "oblique_worst_db": (oblique["worst_db"], -60.0),
        "graded_axis_db": (graded["reflection_db"], -60.0),
        "energy_final_over_peak": (energy["final_over_peak"], 1e-6),
        "energy_monotone": (energy["monotone"], True),
        "stripline_termination_db": (strip["reflection_db"], -60.0),
    }
    ok = (all(v <= g for k, (v, g) in gates.items() if k.endswith("_db"))
          and energy["final_over_peak"] <= 1e-6 and energy["monotone"])

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()
    report = {
        "id": "p12_cpml",
        "title": "P1.2-1 CPML absorbing boundaries",
        "hardware": gpu,
        "gates": {k: {"value": v, "limit": g} for k, (v, g) in gates.items()},
        "oblique_sweep": {"angles_deg": oblique["angles_deg"],
                          "reflection_db": oblique["reflection_db"]},
        "params": {"depth_cells": 12, "m": 3.0, "R0": 1e-6,
                   "alpha_max": 0.2, "kappa": 1.0},
        "all_pass": bool(ok),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "p12_cpml.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    t = np.arange(len(normal["pml"]))
    ax[0].plot(t, normal["ref"], lw=1, label="reference")
    ax[0].plot(t, np.abs(normal["pml"] - normal["ref"]), lw=1,
               label="|residual|")
    ax[0].set_yscale("symlog", linthresh=1e-9)
    ax[0].set_title(f"normal incidence: {normal['reflection_db']:.1f} dB")
    ax[0].set_xlabel("step")
    ax[0].legend(fontsize=7)

    ax[1].plot(oblique["angles_deg"], oblique["reflection_db"], "o-")
    ax[1].axhline(-60, color="r", ls="--", lw=1, label="gate")
    ax[1].set_title("oblique sweep")
    ax[1].set_xlabel("incidence angle (deg)")
    ax[1].set_ylabel("reflection (dB)")
    ax[1].legend(fontsize=7)

    es = np.array(energy["energy"])
    ax[2].semilogy(energy["t"], es / es.max())
    ax[2].axhline(1e-6, color="r", ls="--", lw=1, label="gate")
    ax[2].set_title(f"energy decay: final/peak "
                    f"{energy['final_over_peak']:.1e}")
    ax[2].set_xlabel("step")
    ax[2].legend(fontsize=7)
    fig.suptitle("p12_cpml — graded-axis "
                 f"{graded['reflection_db']:.1f} dB, stripline "
                 f"{strip['reflection_db']:.1f} dB", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "p12_cpml.png", dpi=110)
    print(json.dumps({k: v["value"] for k, v in report["gates"].items()},
                     indent=2))
    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
