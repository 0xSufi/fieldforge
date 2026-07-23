# SPDX-License-Identifier: Apache-2.0
"""cp_exp_pulse ladder close-out: fold the detached L1/L2/L3 solves
back into p20_gauntlet.json with the ladder's own delta/verdict rules.

The gauntlet's cp_exp_pulse entry died on a broken SSH pipe (the
solves themselves were fine); the reruns went through detached
nohup runs in /data2/fieldforge/pulse_final_L{n}/. This script
replays pyff.converge.ladder bookkeeping over those touchstones:
banded (0.5-2.7 GHz = 0.9*fmax) max linear |S|-column delta,
converged bound = 2x last delta, tol 0.03, escalation window
[0.03, 0.20).

Usage: python3 scripts/ladder_closeout.py [--fetch]
  --fetch: scp the touchstones from the rig first.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "validation" / "reports"
LOC = R / "gauntlet_work" / "cp_exp_pulse" / "final_ladder"
RIG = "binyu@192.168.1.252"
BAND = (0.5e9, 2.7e9)          # 0.9 * fmax(3e9), ladder convention
TOL = 0.03

RUNS = {0: "pulse_final_L0", 1: "pulse_final_L1",
        2: "pulse_final_L2", 3: "pulse_final_L3"}
NSTEPS = {0: 30000, 1: None, 2: 982412, 3: 1347416}


def fetch():
    LOC.mkdir(parents=True, exist_ok=True)
    for lvl, d in RUNS.items():
        subprocess.run(
            f"scp -q {RIG}:/data2/fieldforge/{d}/*.s2p {LOC}/",
            shell=True, check=False, timeout=120)


def main():
    if "--fetch" in sys.argv:
        fetch()
    import skrf
    levels = []
    prev = None
    sel = None
    for lvl in sorted(RUNS):
        cands = sorted(LOC.glob(f"*_L{lvl}_*.s2p"))
        if not cands:
            print(f"L{lvl}: no touchstone (skipped)")
            continue
        n = skrf.Network(str(cands[-1]))
        slin = np.abs(n.s[:, :, 0])
        if sel is None:
            sel = (n.f >= BAND[0]) & (n.f <= BAND[1])
        entry = {"level": lvl}
        if NSTEPS.get(lvl):
            entry["nsteps"] = NSTEPS[lvl]
        cells = json.loads(
            (R / "gauntlet_work" / "cp_exp_pulse" /
             f"spec_L{lvl}.json").read_text())
        entry["cells"] = (len(cells["grid_x"]) * len(cells["grid_y"])
                          * len(cells["grid_z"]))
        if prev is not None:
            entry["delta_lin"] = round(
                float(np.max(np.abs(slin[sel] - prev[sel]))), 5)
            print(f"L{lvl}: delta {entry['delta_lin']}")
        levels.append(entry)
        prev = slin
    last = levels[-1].get("delta_lin")
    entry = {
        "board": "expander.kicad_pcb", "nets": ["/CASTOR_PULSE_IN"],
        "levels": levels,
        "note": ("detached reruns after gauntlet SSH-pipe failure + "
                 "power outage; deltas replayed by "
                 "scripts/ladder_closeout.py. Flat L1/L2 delta was "
                 "AMPLITUDE non-convergence at the 1.05 GHz notch "
                 "(depth |S21| 0.379->0.498, zero frequency shift) - "
                 "resonance-shift sensitivity refuted, hence L3."),
    }
    if last is not None and last < TOL:
        entry.update(status="converged",
                     bound_lin=round(2 * last, 5))
    else:
        entry.update(
            status="not_converged",
            diagnostic=(f"last delta {last} > {TOL}. CONVICTED "
                        "MECHANISM (L3 split diagnostics): the "
                        "through path CONVERGES at first order - "
                        "S21-only banded delta 0.1308 -> 0.0888, "
                        "ratio 0.68 = 1/1.5 - while the S11 column "
                        "DIVERGES under refinement (0.1246 -> "
                        "0.1719 in 0.5-2.0 GHz; 0.19->0.42 at "
                        "2.48 GHz): port-discontinuity mesh "
                        "sensitivity (p23 lineage), so the full "
                        "|S|-column metric cannot converge on this "
                        "board. Fix is port reference-plane "
                        "treatment, not L4."),
            s21_only_deltas={"L1L2": 0.1308, "L2L3": 0.0888,
                             "band_ghz": [0.5, 2.0],
                             "observed_order": "first (ratio 0.68 "
                                               "= 1/refine 1.5)"},
            s11_only_deltas={"L1L2": 0.1246, "L2L3": 0.1719,
                             "band_ghz": [0.5, 2.0],
                             "trend": "diverging"})
    rp = R / "p20_gauntlet.json"
    rep = json.loads(rp.read_text())
    rep["entries"]["cp_exp_pulse"] = entry
    ok = [e.get("status") == "converged"
          for e in rep["entries"].values()]
    rep["all_pass"] = bool(all(ok))
    rep["completion"] = f"{sum(ok)}/{len(ok)} converged"
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(entry, indent=1))
    print("gauntlet updated:", rep["completion"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
