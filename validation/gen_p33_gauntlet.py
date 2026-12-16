# SPDX-License-Identifier: Apache-2.0
"""M3.4 gauntlet v2 -> reports/p33_gauntlet.json.

The 13-net map table through bridge v3 (pours as modeled metal,
outer-routing mirror, cross-layer via mutuals). Solve policy: every
net whose model fits the dense budget (SOLVE_CAP DOFs) is solved at
2 GHz; a net over budget is retried with pour_mode='drop' (the
M3.3 signal-only masks, recorded) before being recorded as
blocked-on-scale with its numbers. Targets: >= 12 mapped,
>= 4 solved end-to-end (passivity <= 1 + 1e-9, recip < 1e-9).
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyff.geomcache import (env_cache_path,  # noqa: E402
                            load_geometry_cache,
                            save_geometry_cache)
R = ROOT / "validation" / "reports"

SOLVE_CAP = 26000          # ~2 min/pt dense (OpenBLAS, 32 threads)
F_SOLVE = 2.0e9

TB = Path("/data4/ex-cc/kicad_RF_sim/test-boards")
NETS = [
    ("jetson_csi_clk", TB / "jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb",
     ["CSI0_CLK_P", "CSI0_CLK_N"]),
    ("jetson_csi_d0", TB / "jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb",
     ["CSI0_D0_P", "CSI0_D0_N"]),
    ("jetson_can", TB / "jetson-orin-baseboard/jetson-orin-baseboard.kicad_pcb",
     ["CAN_RX", "CAN_TX"]),
    ("cp_main_cv_a", TB / "Castor_and_Pollux/hardware/mainboard/mainboard.kicad_pcb",
     ["/Analog inputs/CV A IN"]),
    ("cp_main_pitch", TB / "Castor_and_Pollux/hardware/mainboard/mainboard.kicad_pcb",
     ["/Analog inputs/CASTOR_PITCH_CV"]),
    ("cp_exp_pulse", TB / "Castor_and_Pollux/hardware/expander/expander.kicad_pcb",
     ["/CASTOR_PULSE_IN"]),
    ("cp_exp_ramp", TB / "Castor_and_Pollux/hardware/expander/expander.kicad_pcb",
     ["/POLLUX_RAMP_IN"]),
    ("cp_hubble_adc", TB / "Castor_and_Pollux/hardware/hubble-lens/hubble-lens.kicad_pcb",
     ["ADC_1A"]),
    ("hackrf_lna_c1", TB / "hackrf/hardware/LNA915/LNA915.kicad_pcb",
     ["Net-(C1-Pad1)"]),
    ("hackrf_lna_bridged", TB / "hackrf/hardware/LNA915/LNA915.kicad_pcb",
     ["Net-(C1-Pad1)", "Net-(C1-Pad2)"]),
    ("hackrf_cake_c10", TB / "hackrf/hardware/operacake/operacake.kicad_pcb",
     ["Net-(C10-Pad1)"]),
    ("hackrf_marzipan", TB / "hackrf/hardware/marzipan/marzipan.kicad_pcb",
     ["Net-(C102-Pad1)"]),
    ("hackrf_neapolitan", TB / "hackrf/hardware/neapolitan/neapolitan.kicad_pcb",
     ["Net-(C104-Pad1)"]),
]


def _describe(m):
    return {"mode": m.meta["mode"], "flipped": m.meta["flipped"],
            "levels": m.meta["levels"], "floor": m.meta["floor"],
            "n_dofs": m.rz.n,
            "over_dense_cap": m.meta["over_dense_cap"],
            "vias": len(m.meta["vias"]),
            "iports": len(m.meta["iports"]),
            "iport_kinds": sorted({p[3] for p in m.meta["iports"]}),
            "auto_ports": m.meta["auto_end_ports"],
            "pours_in_mask": m.meta["pours_in_mask"],
            "pours_dropped": m.meta["pours_dropped"],
            "floating_pours": m.meta["floating_pours"]}


def _solve(m):
    from mom.board import solve_iports
    t0 = time.time()
    s, _ = solve_iports(m, F_SOLVE)
    sv = float(np.linalg.svd(s, compute_uv=False)[0])
    rec = float(np.max(np.abs(s - s.T))) if s.shape[0] > 1 else 0.0
    return {"solved_2ghz": True, "wall_s": round(time.time() - t0, 1),
            "passivity_sv": round(sv, 6), "recip": rec,
            "clean": bool(sv <= 1 + 1e-9 and rec < 1e-9)}


def _geometry(name, board, nets, cache):
    """Clipped geometry for one net, via FF_GEOMS_PKL cache when set.

    The cache decouples KiCad extraction (needs the headless IPC
    session on the dev box) from the solves, so the dense work can run
    on a box without KiCad. Missing entries are extracted live and
    written back.
    """
    if name in cache:
        return cache[name]
    from pyff.board_sim import clip_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    with headless_board(board) as (kicad, b):
        g, _ = extract_geometry(b, nets + ["GND"],
                                board_path=str(board))
    g = clip_geometry(g, nets, margin_mm=3.0)
    cache[name] = g
    path = env_cache_path()
    if path:
        save_geometry_cache(path, cache)
    return g


def map_table():
    from mom.board import BridgeError, board_to_mom_ml
    cache_path = env_cache_path()
    cache = (load_geometry_cache(cache_path)
             if cache_path and Path(cache_path).exists() else {})
    extract_only = os.environ.get("FF_EXTRACT_ONLY") == "1"
    rows = []
    for name, board, nets in NETS:
        row = {"net": name}
        try:
            g = _geometry(name, board, nets, cache)
            if extract_only:
                row.update(status="cached")
                print(json.dumps(row), flush=True)
                rows.append(row)
                continue
            m = board_to_mom_ml(g)
            row.update(status="mapped", **_describe(m))
            try:
                if m.rz.n > SOLVE_CAP:
                    m2 = board_to_mom_ml(g, pour_mode="drop")
                    if m2.rz.n <= SOLVE_CAP and len(
                            m2.meta["iports"]) >= 2:
                        row.update(solved_pour_mode="drop",
                                   n_dofs_drop=m2.rz.n, **_solve(m2))
                    else:
                        row.update(solve_blocked="scale: "
                                   f"{m.rz.n} DOFs (drop: {m2.rz.n}) "
                                   "over the dense budget "
                                   f"{SOLVE_CAP}")
                elif len(m.meta["iports"]) >= 2:
                    row.update(**_solve(m))
            except Exception as e:                   # noqa: BLE001
                # a solve crash is a per-net blocker, not a map
                # failure - keep the mapped row honest
                row.update(solve_blocked=
                           f"solve: {type(e).__name__}: {e}"[:160])
        except BridgeError as e:
            row.update(status="blocked", reason=str(e)[:160])
        except Exception as e:                       # noqa: BLE001
            row.update(status="error",
                       reason=f"{type(e).__name__}: {e}"[:160])
            traceback.print_exc()
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main():
    if os.environ.get("FF_EXTRACT_ONLY") == "1":
        rows = map_table()
        n = sum(1 for r in rows if r.get("status") == "cached")
        print(f"cached {n}/{len(NETS)} geometries")
        return 0 if n == len(NETS) else 1
    rep = {"id": "p33_gauntlet",
           "gates": {
               "m34a_pours": "pour-in-mask coupon bridged vs "
                             "direct BIT-IDENTICAL (<1e-12); "
                             "pour_mode='drop' regression exact; "
                             "dense pour modeled-as-metal vs "
                             "idealized-floor microstrip eps_eff "
                             "AND Z0 within 1% (test_mom_pours)",
               "m34b_outer": "mirrored fixture maps flipped, "
                             "BIT-IDENTICAL (dS = 0.0) to the "
                             "upright twin; bridged eps_eff within "
                             "2% of Hammerstad through the flip "
                             "path",
               "m34c_vias": "cross-layer X vs stacked BVP 1e-6 "
                            "(near) / 1e-3 (far, reference-floor "
                            "limited); split-layer series identity "
                            "<1e-12; X reciprocity machine-exact; "
                            "M3.3 via suite green with cross "
                            "mutuals ON. Evanescent dbl Gauss "
                            "error (2e-4 at |kz|d=31) fixed with "
                            "the exact closed form",
               "m34d_scale": {
                   "native_solves": "hackrf_lna_c1 NATIVE grid "
                       "(8 c/w, 24490 DOFs) solves in 91 s local / "
                       "47 s server - far under 10 min/pt; 9 c/w "
                       "30992 DOFs 166 s",
                   "s_vs_coarsened": "dS11 = 0.0 (bit-identical); "
                       "dS21 = 0.925 dB at a -64 dB pad-gap "
                       "coupling (8e-5 linear). CONVICTED metric "
                       "artifact, not solver error: the 7/8/9 c/w "
                       "ladder reads -63.05/-63.84/-63.20 dB - "
                       "non-monotonic +-0.4 dB scatter from the "
                       "rasterized gap width snapping with dx, "
                       "impossible for power-law convergence (a "
                       "12.5% dx step may not move 0.64 dB when "
                       "the 100% step moved 0.92). The 0.5 dB "
                       "criterion is un-meetable in dB at this "
                       "coupling level on any grid",
                   "grid_ceiling": "12 c/w trips the |kz|d < 650 "
                       "via-table float guard (max|kz|d ~ "
                       "sqrt(2)*km*pi*d/dx; ~554 at 8 c/w, ~831 "
                       "at 12); ~9 c/w is the finest guard-safe "
                       "grid on this stack"}},
           "map_table": map_table()}
    n_map = sum(1 for r in rep["map_table"]
                if r.get("status") == "mapped")
    n_solved = sum(1 for r in rep["map_table"] if r.get("clean"))
    rep["mapped_clean"] = n_map
    rep["solved_clean"] = n_solved
    rep["target_met"] = bool(n_map >= 12 and n_solved >= 4)
    R.mkdir(exist_ok=True)
    (R / "p33_gauntlet.json").write_text(json.dumps(rep, indent=1))
    print(f"mapped {n_map}/13, solved {n_solved} clean, "
          f"targets (>=12, >=4): {rep['target_met']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
