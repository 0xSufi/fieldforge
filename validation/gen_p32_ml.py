# SPDX-License-Identifier: Apache-2.0
"""M3.3 multi-level shielded-MoM report -> reports/p32_ml.json.

Gate numbers come from tests/test_mom_m33.py structures; the
13-net gauntlet map table runs the real KiCad extractions through
board_to_mom_ml and records per-net outcomes honestly.
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))
sys.path.insert(0, str(ROOT / "tests"))
R = ROOT / "validation" / "reports"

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


def map_table(solve_first_n=1):
    from pyff.board_sim import clip_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    from mom.board import BridgeError, board_to_mom_ml, solve_iports
    rows = []
    solved = 0
    for name, board, nets in NETS:
        row = {"net": name}
        try:
            with headless_board(board) as (kicad, b):
                g, _ = extract_geometry(b, nets + ["GND"],
                                        board_path=str(board))
            g = clip_geometry(g, nets, margin_mm=3.0)
            m = board_to_mom_ml(g)
            row.update(status="mapped",
                       levels=m.meta["levels"],
                       floor=m.meta["floor"],
                       n_dofs=m.rz.n,
                       vias=len(m.meta["vias"]),
                       iports=len(m.meta["iports"]),
                       auto_ports=m.meta["auto_end_ports"],
                       pours_dropped=m.meta["pours_dropped"])
            if solved < solve_first_n and len(m.meta["iports"]) >= 2:
                t0 = time.time()
                s, _ = solve_iports(m, 2.0e9)
                sv = float(np.linalg.svd(s, compute_uv=False)[0])
                row.update(solved_2ghz=True,
                           wall_s=round(time.time() - t0, 1),
                           passivity_sv=round(sv, 4),
                           recip=float(abs(s[0, 1] - s[1, 0])))
                solved += 1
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
    rep = {"id": "p32_ml",
           "gates": {
               "m33a": "degenerate<1e-13 recip<1e-13 split<1e-12 "
                       "image-lattice<1e-3 (test_mom_m33)",
               "m33b": "single-level exact; sym 1e-10; broadside "
                       "odd vs Cohn-exact half-box <=1%/3% x2 "
                       "widths; decoupling <=1%",
               "m33c": "BVP 1e-10..1e-13; stub inductive L_loop "
                       "3.3nH; via-thru <=0.5dB + series-L excess "
                       "phase 0.64nH; recip/passivity; interior "
                       "L/2L gamma = exact TEM <0.5%",
               "fdtd_broadside": "CLOSED 2026-07-23 (rig recovered; "
                                 "full numbers in p32_broadside."
                                 "json via gen_p32_broadside_"
                                 "closeout.py): MoM within 0.44 dB "
                                 "of an exact-TEM referee (2-D "
                                 "electrostatic BEM Z0e/Z0o/Z0s + "
                                 "coupled-line network, Cohn "
                                 "anchors ~0.5%) in its validity "
                                 "window <=3.1 GHz - gate (d) 1 dB "
                                 "MET by arbitration. The FDTD "
                                 "twin reads +2.4 dB hot at 1.6 "
                                 "GHz while time-converged (320k "
                                 "vs 160k steps: 0.006 dB) and "
                                 "grid-converged (SC 0.0625 vs "
                                 "0.125: <=0.71 dB) - the p31 "
                                 "port-construction artifact "
                                 "re-convicted, not discretization."
                                 " Above ~3.5 GHz the TEM referee "
                                 "omits real box-mode tunneling "
                                 "(cutoff 4.21 GHz); MoM/FDTD "
                                 "straddle it +-1.9 dB, reported "
                                 "unjudged."},
           "map_table": map_table()}
    n_map = sum(1 for r in rep["map_table"]
                if r.get("status") == "mapped")
    rep["mapped_clean"] = n_map
    rep["target_met"] = bool(n_map >= 4)
    R.mkdir(exist_ok=True)
    (R / "p32_ml.json").write_text(json.dumps(rep, indent=1))
    print(f"mapped {n_map}/13, target >=4: {rep['target_met']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
