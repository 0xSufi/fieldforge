# SPDX-License-Identifier: Apache-2.0
"""P2 mesh gauntlet v0: unattended convergence on REAL boards.

Orchestrates from the dev box: KiCad extraction + simspec ladder
locally (CPU), solves each level on the NVLink rig via
run_board_ffdtd --from-simspec, computes level-to-level |S| deltas.
Every failure captures an actionable diagnostic - a silent bad mesh is
the one unacceptable outcome.

Usage: python3 validation/gen_p20_gauntlet.py [--only NAME]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"
WORK = R / "gauntlet_work"
RIG = "binyu@192.168.1.252"
TB = Path("/data4/ex-cc/kicad_RF_sim/test-boards")

ROSTER = [
    ("jetson_csi_clk", TB / "jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb",
     ["CSI0_CLK_P", "CSI0_CLK_N"], 6e9),
    ("jetson_csi_d0", TB / "jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb",
     ["CSI0_D0_P", "CSI0_D0_N"], 6e9),
    ("jetson_can", TB / "jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb",
     ["CAN_RX"], 3e9),
    ("cp_main_cv_a", TB / "Castor_and_Pollux/hardware/mainboard/mainboard.kicad_pcb",
     ["/Analog inputs/CV A IN"], 3e9),
    ("cp_main_pitch", TB / "Castor_and_Pollux/hardware/mainboard/mainboard.kicad_pcb",
     ["/Analog inputs/CASTOR_PITCH_CV"], 3e9),
    ("cp_exp_pulse", TB / "Castor_and_Pollux/hardware/expander/expander.kicad_pcb",
     ["/CASTOR_PULSE_IN"], 3e9),
    ("cp_exp_ramp", TB / "Castor_and_Pollux/hardware/expander/expander.kicad_pcb",
     ["/POLLUX_RAMP_IN"], 3e9),
    ("cp_hubble_adc", TB / "Castor_and_Pollux/hardware/hubble-lens/hubble-lens.kicad_pcb",
     ["ADC_1A"], 3e9),
    ("hackrf_lna_c1", TB / "hackrf/hardware/LNA915/LNA915.kicad_pcb",
     ["Net-(C1-Pad1)"], 6e9),
    ("hackrf_cake_c10", TB / "hackrf/hardware/operacake/operacake.kicad_pcb",
     ["Net-(C10-Pad1)"], 6e9),
    ("hackrf_marzipan", TB / "hackrf/hardware/marzipan/marzipan.kicad_pcb",
     ["Net-(C102-Pad1)"], 6e9),
    ("hackrf_neapolitan", TB / "hackrf/hardware/neapolitan/neapolitan.kicad_pcb",
     ["Net-(C104-Pad1)"], 6e9),
]

LEVELS = [6.0, 9.0, 13.5, 20.25]   # metal_cells_per_w ladder (x1.5)
ESCALATE_MAX = 3               # L3 only when the L2 delta is near-tol
ESCALATE_IF_BELOW = 0.06       # 2x tol: slow tails escalate, garbage
                               # (0.4, 2.7) and dead-throughs do not
TOL_LIN = 0.03                 # linear |S| (converge v0.2 lesson)
NSTEPS0 = 30000                # physical-time matched per level


def extract_specs(name, board, nets, fmax):
    from pyff.board_sim import (build_board_simspec, clip_geometry,
                                ports_from_geometry)
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    with headless_board(board) as (kicad, b):
        geometry, rep = extract_geometry(b, nets + ["GND"],
                                         board_path=str(board))
    geometry = clip_geometry(geometry, nets, margin_mm=3.0)
    ports = ports_from_geometry(geometry, ref_layer=None, nets=nets,
                            max_ports_per_net=2)   # v0.1: through path only
    if not ports:
        raise RuntimeError("no usable port sites on the selected nets "
                           "(diagnostic: endpoints on pads/vias only? "
                           "run ff-view on the extraction)")
    paths = []
    for lvl, mcw in enumerate(LEVELS):
        spec = build_board_simspec(geometry, ports,
                                   excite_port=ports[0].number,
                                   fmax_hz=fmax, name=f"{name}_L{lvl}",
                                   metal_cells_per_w=mcw,
                                   refine_nets=nets)
        d = WORK / name
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"spec_L{lvl}.json"
        spec.to_json(p)
        paths.append((p, len(spec.grid_x) * len(spec.grid_y)
                      * len(spec.grid_z), len(ports)))
    return paths


def _dt_s(spec_path):
    import json as _j
    from pyff.ffdtd_driver import grid_tables_from_lines
    d = _j.loads(Path(spec_path).read_text())
    return grid_tables_from_lines(d["grid_x"], d["grid_y"],
                                  d["grid_z"]).dt_seconds


def solve_on_rig(name, lvl, spec_path, nsteps):
    rd = f"/data2/fieldforge/gauntlet/{name}_L{lvl}"
    subprocess.run(["ssh", RIG, f"mkdir -p {rd}"], check=True,
                   timeout=30)
    subprocess.run(["scp", "-q", str(spec_path), f"{RIG}:{rd}/spec.json"],
                   check=True, timeout=120)
    r = subprocess.run(
        ["ssh", RIG,
         f"cd ~/fieldforge/pyff && ~/opt/ff-venv/bin/python -m "
         f"pyff.run_board_ffdtd {rd}/spec.json --from-simspec "
         f"--out {rd} --nsteps {nsteps}"],
        capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"rig solve failed: {r.stderr[-400:]}")
    loc = WORK / name / f"L{lvl}"
    if loc.exists():
        shutil.rmtree(loc)              # stale touchstones from prior
    loc.mkdir(parents=True)             # configs must never be read
    subprocess.run(f"scp -q {RIG}:{rd}/*.s*p {loc}/", shell=True,
                   check=True, timeout=120)
    s4p = sorted(loc.glob("*.s*p"), key=lambda q: q.stat().st_mtime)
    assert s4p, "no touchstone returned"
    return s4p[-1]


def slin_column(ts_path):
    import skrf
    n = skrf.Network(str(ts_path))
    return n.f, np.abs(n.s[:, :, 0])


def run_entry(name, board, nets, fmax):
    t0 = time.time()
    entry = {"board": board.name, "nets": nets, "levels": []}
    specs = extract_specs(name, board, nets, fmax)
    prev = None
    dt0 = None
    for lvl, (p, cells, nports) in enumerate(specs):
        dts = _dt_s(p)
        if dt0 is None:
            dt0 = dts
        nsteps = int(NSTEPS0 * dt0 / dts + 0.5)
        ts = solve_on_rig(name, lvl, p, nsteps)
        f, slin = slin_column(ts)
        sel = (f >= 0.5e9) & (f <= min(3e9, 0.9 * fmax))
        rec = {"level": lvl, "cells": cells, "nsteps": nsteps}
        if prev is not None:
            delta = float(np.max(np.abs(slin[sel] - prev[sel])))
            rec["delta_lin"] = round(delta, 5)
        entry["levels"].append(rec)
        if prev is not None and rec["delta_lin"] < TOL_LIN:
            entry.update(status="converged",
                         bound_lin=round(2 * rec["delta_lin"], 5),
                         wall_s=round(time.time() - t0, 1))
            return entry
        if (lvl == ESCALATE_MAX - 1 and prev is not None
                and rec["delta_lin"] >= ESCALATE_IF_BELOW):
            break                       # deepest level is not worth it
        prev = slin
    entry.update(status="not_converged",
                 diagnostic=f"last delta "
                            f"{entry['levels'][-1].get('delta_lin')} "
                            f"> {TOL_LIN} at L{len(LEVELS) - 1}",
                 wall_s=round(time.time() - t0, 1))
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    rp = R / "p20_gauntlet.json"
    report = (json.loads(rp.read_text()) if rp.exists()
              else {"id": "p20_gauntlet", "tol_lin": TOL_LIN,
                    "levels": LEVELS, "entries": {}})
    for name, board, nets, fmax in ROSTER:
        if a.only and name != a.only:
            continue
        print(f"=== {name} ===", flush=True)
        try:
            e = run_entry(name, board, nets, fmax)
        except Exception as ex:
            e = {"board": board.name, "nets": nets, "status": "failed",
                 "diagnostic": f"{type(ex).__name__}: {ex}",
                 "trace_tail": traceback.format_exc()[-600:]}
        report["entries"][name] = e
        rp.write_text(json.dumps(report, indent=2))
        print(f"  {e['status']}: "
              f"{e.get('bound_lin', e.get('diagnostic', ''))}", flush=True)
    done = [e for e in report["entries"].values()]
    conv = [e for e in done if e["status"] == "converged"]
    report["completion"] = round(len(conv) / max(len(done), 1), 3)
    report["all_pass"] = bool(report["completion"] >= 0.8)
    rp.write_text(json.dumps(report, indent=2))
    print(f"completion {report['completion']:.0%} "
          f"({len(conv)}/{len(done)})")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
