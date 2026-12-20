# SPDX-License-Identifier: Apache-2.0
"""GPU FDTD on short nets between component pads, against the MoM
-> reports/p46_short_nets.json.

HackRF marzipan and neapolitan each have a 3.7 mm net of pads and track
with no straight run long enough for an in-line port, so the ports stay
at the raw track ends. Until 2026-12-20 the GPU FDTD returned sv 1.42 and
|S21| 0.89 / |S12| 1.10 there: the port at one end pointed along a 36 um
jog instead of along the net, and its current loop was as wide as the
track on a pad that is wider.

Gates, per net, 1.2 to 6 GHz: passive, reciprocal to 0.02, and |S21| at
2 GHz within 0.02 of the MoM's (lossy copper and FR4 there, PEC here).
Needs KiCad, the public boards (validation/fetch_boards.sh) and a GPU.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
from gen_p33_gauntlet import NETS  # noqa: E402

CASES = ("hackrf_marzipan", "hackrf_neapolitan")
F_MOM = 2.0e9


def geometry(board, nets):
    from pyff.board_sim import clip_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    with headless_board(board) as (_kicad, b):
        g, _ = extract_geometry(b, nets + ["GND"], board_path=str(board))
    return clip_geometry(g, nets, margin_mm=3.0)


def main():
    from mom.cli import main as mom_main
    from mom.touchstone import read_touchstone
    from pyff.geomcache import save_geometry_cache
    from pyff.run_board_ffdtd import solve_geometry_ffdtd
    t0 = time.time()
    rows = []
    for name, board, nets in NETS:
        if name not in CASES:
            continue
        g = geometry(board, nets)
        ports = [p for p in g.ports if p.net in nets]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = solve_geometry_ffdtd(g, nets, td / "fdtd", 6e9, name,
                                       progress=lambda m: None)
            save_geometry_cache(td / "g.ffgeo.json", {name: g})
            mom_main([str(td / "g.ffgeo.json"), "--name", name, "--band",
                      "2:2", "--gpu", "off", "--out", str(td / "mom")])
            _f, sm = read_touchstone(td / "mom" / f"{name}.s2p", 2)
        f, s = out["freq"], out["s"]
        band = f > 1.2e9
        k = int(np.argmin(np.abs(f - F_MOM)))
        sv = float(max(np.linalg.svd(m, compute_uv=False)[0]
                       for m in s[band]))
        rec = float(np.max(np.abs(s - s.transpose(0, 2, 1))[band]))
        row = {"net": name,
               "ports": [{"direction": p.direction, "kind": p.site_kind,
                          "width_mm": p.width_nm / 1e6} for p in ports],
               "cells": out["meta"]["cells"],
               "rung_down": out["meta"]["ring_down"]["rung_down"],
               "passivity_sv": round(sv, 5), "recip": round(rec, 5),
               "abs_s21_2ghz": round(float(abs(s[k, 1, 0])), 4),
               "abs_s12_2ghz": round(float(abs(s[k, 0, 1])), 4),
               "abs_s11_2ghz": round(float(abs(s[k, 0, 0])), 4),
               "mom_abs_s21_2ghz": round(float(abs(sm[0][1, 0])), 4),
               "mom_abs_s11_2ghz": round(float(abs(sm[0][0, 0])), 4),
               "plane_heights": {str(q): v["plane_heights"] for q, v in
                                 out["meta"]["port_planes"].items()}}
        row["gates"] = {
            "passive": bool(sv <= 1.005),
            "reciprocal": bool(rec <= 0.02),
            "s21_vs_mom": bool(abs(row["abs_s21_2ghz"]
                                   - row["mom_abs_s21_2ghz"]) <= 0.02)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    rep = {"id": "p46_short_nets", "date": time.strftime("%Y-%m-%d"),
           "before": {"hackrf_marzipan": {"passivity_sv": 1.4219,
                                          "recip": 0.7228},
                      "hackrf_neapolitan": {"passivity_sv": 1.3822,
                                            "recip": 0.6589},
                      "note": "same extraction, commit 03a35c4"},
           "nets": rows,
           "gate": bool(len(rows) == len(CASES) and all(
               all(r["gates"].values()) for r in rows)),
           "wall_s": round(time.time() - t0, 1)}
    (ROOT / "validation" / "reports" / "p46_short_nets.json").write_text(
        json.dumps(rep, indent=1))
    return 0 if rep["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
