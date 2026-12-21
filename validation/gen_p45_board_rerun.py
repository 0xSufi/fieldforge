# SPDX-License-Identifier: Apache-2.0
"""Public-board nets re-solved after the pad fix
-> reports/p45_board_rerun.json.

Until 2026-12-17 the extractor drew every SMD pad on every copper layer
(commit 4ddd14d), so every MoM result banked from an extracted board
with SMD parts was solved with copper that is not there. This runs the
product CLI on the same nets at the same 2 GHz as the p38 gauntlet, plus
two bridge3090 nets, and records what is modeled now. With --before (the
Touchstones + reports of the same nets from commit 274e486) it also says
what changed.

Gates, per net: the modeled layers carry copper of the net; passive;
reciprocal. These say the runs are sane, not that S is accurate: nothing
here has been measured.

  python validation/gen_p45_board_rerun.py --out WORK [--before DIR]
      [--bridge bridge3090.kicad_pcb]

WORK/geoms.ffgeo.json is extracted when missing; a net with a result in
WORK is not solved again (--resolve does).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
from gen_p33_gauntlet import NETS, TB  # noqa: E402

from mom.touchstone import read_touchstone  # noqa: E402
from pyff.geomcache import (load_geometry_cache,  # noqa: E402
                            save_geometry_cache)

# not solvable before or after: no reference plane (cp_exp_*) or 788k
# unknowns with the pours in (cp_hubble_adc)
SKIP = {"cp_exp_pulse", "cp_exp_ramp", "cp_hubble_adc"}
BRIDGE_NETS = [("bridge_p", ["NV12_L0L0_P_A"]),
               ("bridge_clk", ["NVCLK1_P"])]
DROP = {"jetson_can", "cp_main_cv_a", "cp_main_pitch"}   # as banked
# why a net named in --skip has no row
NOT_RUN = {
    "jetson_can":
        "not re-solved: on CPU the solve was stopped by a memory guard at "
        "250 GB after 2 h 13 min (default level pick) and at 200 GB after "
        "20 min (--level-pick area), server, 2026-12-20. 36.4 mm2 of the "
        "net's copper is on B.Cu; the default pick models In2-In5, which "
        "hold 4.8 mm2 of it. The result banked 2026-08-01 modeled 11.9 mm2 "
        "there, 7.1 mm2 of that pads drawn on layers they are not on."}


def cases(bridge):
    return [c for c in NETS if c[0] not in SKIP] + [
        (name, bridge, nets) for name, nets in BRIDGE_NETS]


def geometries(path, todo):
    if path.exists():
        return load_geometry_cache(path)
    from pyff.board_sim import clip_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    out = {}
    for name, board, nets in todo:
        with headless_board(board) as (_kicad, b):
            g, _ = extract_geometry(b, nets + ["GND"],
                                    board_path=str(board))
        out[name] = clip_geometry(g, nets, margin_mm=3.0)
    save_geometry_cache(path, out)
    return out


def _load(d, name):
    rep = json.loads((d / f"{name}.report.json").read_text())
    n = rep["n_ports"]
    _f, s = read_touchstone(d / f"{name}.s{n}p", n)
    return rep, s[0]


def _summary(d, name):
    try:
        rep, s = _load(d, name)
    except FileNotFoundError:
        return None, None
    return {"levels": rep["grid"]["levels"], "n_ports": rep["n_ports"],
            "n_dofs": rep["n_dofs"],
            "abs_s11": round(float(abs(s[0, 0])), 4),
            "abs_s21": round(float(abs(s[1, 0])), 4)}, s


def _mm2(ring):
    v = np.asarray(ring, float) / 1e6
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def signal_mm2(g, levels):
    """(on the modeled layers, on all layers): the net's own copper."""
    on = total = 0.0
    for c in g.copper:
        if c.net == "GND":
            continue
        a = sum(_mm2(p.outline) - sum(_mm2(h) for h in p.holes)
                for p in c.polygons)
        total += a
        on += a if c.layer_name in levels else 0.0
    return round(on, 3), round(total, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--before", type=Path)
    ap.add_argument("--skip", nargs="*", default=[],
                    help="nets to leave for a later run (listed in the "
                         "report as not run)")
    ap.add_argument("--bridge", type=Path,
                    default=TB / "3090-NVLink-adapter" / "bridge3090.kicad_pcb",
                    help="bridge3090 board file (not a public board)")
    ap.add_argument("--resolve", action="store_true",
                    help="solve again nets that already have a result "
                         "in --out")
    ap.add_argument("--gpu", default="auto")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "geoms.ffgeo.json"
    todo = cases(args.bridge)
    geoms = geometries(cache, todo)
    rows = []
    for name, _board, nets in todo:
        if name in args.skip:
            continue
        done = (args.out / f"{name}.report.json").exists()
        rc, said = 0, ""
        if args.resolve or not done:
            p = subprocess.run(
                [sys.executable, "-m", "mom", str(cache), "--name", name,
                 "--band", "2:2", "--gpu", args.gpu, "--force",
                 "--pour-mode", "drop" if name in DROP else "mask",
                 "--out", str(args.out)],
                cwd=ROOT, capture_output=True, text=True)
            rc, said = p.returncode, p.stderr or p.stdout
        row = {"net": name, "nets": nets}
        if rc:
            row.update(error=said[-300:], ok=False)
        else:
            now, s = _summary(args.out, name)
            on, total = signal_mm2(geoms[name], now["levels"])
            sv = float(np.linalg.svd(s, compute_uv=False)[0])
            rec = float(np.max(np.abs(s - s.T)))
            row.update(now=now, signal_mm2_modeled=on,
                       signal_mm2_total=total, passivity_sv=round(sv, 8),
                       recip=rec, wall_s=_load(args.out, name)[0]["wall_s"],
                       ok=bool(on > 0 and sv <= 1 + 1e-6 and rec <= 1e-6))
            if args.before:
                was, s0 = _summary(args.before, name)
                row["before"] = was
                row["max_ds"] = (
                    round(float(np.max(np.abs(s - s0))), 4)
                    if was and s0.shape == s.shape
                    and was["levels"] == now["levels"] else None)
        rows.append(row)
        print(json.dumps(row), flush=True)
    rep = {"id": "p45_board_rerun", "f_ghz": 2.0,
           "date": time.strftime("%Y-%m-%d"), "nets": rows,
           "not_run": sorted(args.skip),
           "not_run_note": {n: NOT_RUN[n] for n in sorted(args.skip)
                            if n in NOT_RUN},
           "max_ds_note": "null = other layer or port count than before: "
                          "the two results are not the same network",
           "gate": all(r["ok"] for r in rows)}
    (ROOT / "validation" / "reports" / "p45_board_rerun.json").write_text(
        json.dumps(rep, indent=1))
    return 0 if rep["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
