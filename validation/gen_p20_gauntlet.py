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
    ("hackrf_lna_bridged", TB / "hackrf/hardware/LNA915/LNA915.kicad_pcb",
     ["Net-(C1-Pad1)", "Net-(C1-Pad2)"], 6e9),
    ("hackrf_cake_c10", TB / "hackrf/hardware/operacake/operacake.kicad_pcb",
     ["Net-(C10-Pad1)"], 6e9),
    ("hackrf_marzipan", TB / "hackrf/hardware/marzipan/marzipan.kicad_pcb",
     ["Net-(C102-Pad1)"], 6e9),
    ("hackrf_neapolitan", TB / "hackrf/hardware/neapolitan/neapolitan.kicad_pcb",
     ["Net-(C104-Pad1)"], 6e9),
]

LEVELS = [6.0, 9.0, 13.5, 20.25]   # metal_cells_per_w ladder (x1.5)
ESCALATE_MAX = 3               # L3 only when the L2 delta is near-tol
ESCALATE_IF_BELOW = 0.20       # escalation window: the port audit
                               # pre-screens garbage BEFORE any solve
                               # now, so escalation only ever spends
                               # compute on passivity-clean slow tails
                               # (was 0.06 when refinement-worsening
                               # garbage had to be starved out)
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
    joined = [nets] if len(nets) > 1 and any(
        b.kind == "C" and {b.net_a, b.net_b} <= set(nets)
        for b in geometry.bridges) else None
    ports = ports_from_geometry(geometry, ref_layer=None, nets=nets,
                                max_ports_per_net=2,   # through path
                                joined_nets=joined)    # bridged nets
    if not ports:
        raise RuntimeError("no usable port sites on the selected nets "
                           "(diagnostic: endpoints on pads/vias only? "
                           "run ff-view on the extraction)")
    audit = None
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
        if lvl == 0:
            # geometric port audit against the L0 rasterization -
            # catches broken port construction BEFORE any GPU time
            from pyff.ffdtd_solver import FfdtdBoardSolver
            from pyff.port_audit import audit_ports
            from pyff.run_board_ffdtd import gpu_ports_from_spec
            sv = FfdtdBoardSolver(
                spec.geometry, list(spec.grid_x), list(spec.grid_y),
                list(spec.grid_z), gpu_ports_from_spec(spec),
                fmax_hz=fmax)
            audit = audit_ports(sv)
            from pyff.port_audit import audit_time_budget
            tb = audit_time_budget(sv, NSTEPS0)
            if not tb["ok"]:
                print(f"  time-budget: {tb['note']}", flush=True)
                audit.append({"port": "time_budget", "ok": False,
                              "checks": {}, "notes": [tb["note"]]})
            for a in audit:
                if a["port"] != "time_budget" and (not a["ok"] or a["notes"]):
                    print(f"  port {a['port']} audit: "
                          f"{'; '.join(a['notes']) or 'ok'}",
                          flush=True)
        paths.append((p, len(spec.grid_x) * len(spec.grid_y)
                      * len(spec.grid_z), len(ports)))
    return paths, audit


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
    # timeout scales with work: transit-floored electrically-long nets
    # legitimately need 400k+ steps (a fixed 3600 s cut L1 off mid-run)
    import json as _j
    d = _j.loads(Path(spec_path).read_text())
    cells = (len(d["grid_x"]) * len(d["grid_y"]) * len(d["grid_z"]))
    nports = len(d["ports"])
    est_s = cells * nsteps * nports / 1.5e9   # ~1.5 Gc/s worst case
    tmo = max(3600, int(3 * est_s))
    r = subprocess.run(
        ["ssh", RIG,
         f"cd ~/fieldforge/pyff && ~/opt/ff-venv/bin/python -m "
         f"pyff.run_board_ffdtd {rd}/spec.json --from-simspec "
         f"--out {rd} --nsteps {nsteps}"],
        capture_output=True, text=True, timeout=tmo)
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
    from pyff.converge import ladder
    t0 = time.time()
    specs, audit = extract_specs(name, board, nets, fmax)
    dt0 = [None]

    def eval_level(lvl):
        p, cells, nports = specs[lvl]
        dts = _dt_s(p)
        if dt0[0] is None:
            dt0[0] = dts
        nsteps = int(NSTEPS0 * dt0[0] / dts + 0.5)
        # transit-time floor: dt-matching preserves physical time
        # ACROSS levels but never sized it to the BOARD - cp_exp_pulse
        # (93 mm net, 11 um min cell) got 1.1 transits and read S21=0
        import json as _j
        d = _j.loads(Path(p).read_text())
        span = max(max(d["grid_x"]) - min(d["grid_x"]),
                   max(d["grid_y"]) - min(d["grid_y"]))
        dtl = _dt_s(p)
        need = int(6.0 * (span / (3e11 / 2.13)) / dtl)
        if nsteps < need:
            print(f"  L{lvl}: transit floor {need} steps "
                  f"(dt-matched gave {nsteps})", flush=True)
            nsteps = need
        ts = solve_on_rig(name, lvl, p, nsteps)
        f, slin = slin_column(ts)
        return {"freq": f, "slin": slin, "cells": cells,
                "nsteps": nsteps}

    r = ladder(eval_level, len(specs), tol_lin=TOL_LIN,
               band=(0.5e9, min(3e9, 0.9 * fmax)),
               escalate_max=ESCALATE_MAX,
               escalate_if_below=ESCALATE_IF_BELOW,
               progress=lambda m: None)
    entry = {"board": board.name, "nets": nets, "levels": r["levels"],
             "wall_s": round(time.time() - t0, 1)}
    if audit:
        entry["port_audit"] = audit
    # passivity sanity from the finest solved touchstone
    import skrf
    ts = sorted((WORK / name).glob("L*/*.s*p"))
    if ts:
        nw = skrf.Network(str(ts[-1]))
        refl = np.abs(np.diagonal(nw.s, axis1=1, axis2=2)).max(axis=0)
        flags = [f"|S{q+1}{q+1}| max {v:.2f} > 1.05"
                 for q, v in enumerate(refl) if v > 1.05]
        if flags:
            entry["passivity_flags"] = flags
    if r["converged"]:
        entry.update(status="converged", bound_lin=r["bound_lin"])
    else:
        entry.update(status="not_converged",
                     diagnostic=f"last delta "
                                f"{r['levels'][-1].get('delta_lin')} "
                                f"> {TOL_LIN}")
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
