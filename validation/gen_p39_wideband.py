# SPDX-License-Identifier: Apache-2.0
"""M3.10 item 3 gates: wideband honesty -> "wideband" in
reports/p39_diff.json.

Three rows through the REAL CLI (cli_main in-process):
- thru_fit_band: synthetic thru 0.2-3.5 GHz (below the box's
  first resonance) - the rational-fit path must run AND its
  written grid must match direct re-solves to max|dS| <= 2e-3.
- thru_wide: same thru 0.2-13 GHz - box modes now live in-band
  (they are real for the shielded model and the report must list
  them); whatever path ran, the written .sNp must match direct
  re-solves to <= 2e-3 (the fallback writes solved points, so a
  lying fit CANNOT hide).
- nvhs_wide (bridge3090 NV12_L0L0_P_A, 0.2-13 GHz): the fit is
  expected NOT to converge on this resonant multiport - the gate
  is that the CLI says so (band_mode=points_fallback) and the
  written points are passive. Runs LAST and is CPU-heavy; rig is
  benched (2026-08-04) so this stays niced on the dev box."""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
from pyff.geomcache import save_geometry_cache  # noqa: E402

import gen_p38_thick_board as tb  # noqa: E402
from mom.board import board_to_mom_ml, solve_iports  # noqa: E402
from mom.cli import main as cli_main  # noqa: E402
from mom.touchstone import read_touchstone  # noqa: E402

R = ROOT / "validation" / "reports"
NVL_PKL = ROOT / "out" / "bridge3090_si" / "nvl_geoms.ffgeo.json.gz"
NVL_OUT = ROOT / "out" / "bridge3090_si" / "wideband"


def _thru_row(tag, band, points, tmp):
    g = tb.thru_geom(12.0)
    pkl = tmp / "g.ffgeo.json"
    save_geometry_cache(pkl, {f"thru_{tag}": g})
    rc = cli_main([str(pkl), "--name", f"thru_{tag}", "--band",
                   band, "--points", str(points), "--gpu", "off",
                   "--cells-per-w", "4", "--out", str(tmp)])
    rep = json.loads(
        (tmp / f"thru_{tag}.report.json").read_text())
    f, s = read_touchstone(tmp / f"thru_{tag}.s2p", 2)
    m = board_to_mom_ml(g, cells_per_w=4)
    idx = np.unique(np.linspace(0, len(f) - 1,
                                min(15, len(f))).astype(int))
    ds = 0.0
    for k in idx:
        sd, _ = solve_iports(m, float(f[k]))
        ds = max(ds, float(np.max(np.abs(s[k] - sd))))
    return {"rc": rc, "band": band,
            "band_mode": rep["band_mode"],
            "fit_sv": rep["fit_sv"],
            "box_modes_in_band_ghz":
                rep["validity"]["box_modes_in_band_ghz"],
            "n_check": int(len(idx)),
            "max_ds_vs_direct": ds,
            "ok": bool(rc == 0 and ds <= 2e-3)}


def main():
    t0 = time.time()
    out = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out["thru_fit_band"] = _thru_row("fit", "0.2:3.5", 10,
                                         tmp)
        print(json.dumps(out["thru_fit_band"]), flush=True)
        out["thru_wide"] = _thru_row("wide", "0.2:13", 12, tmp)
        print(json.dumps(out["thru_wide"]), flush=True)
        # expectations, recorded (not gated): the narrow band
        # should fit, the wide band should see box modes
        out["thru_fit_band"]["fit_path_ran"] = \
            out["thru_fit_band"]["band_mode"] == "fit"
        out["thru_wide"]["modes_listed"] = \
            bool(out["thru_wide"]["box_modes_in_band_ghz"])
        # ---- nvhs (bridge3090) ----
        NVL_OUT.mkdir(parents=True, exist_ok=True)
        rc = cli_main([str(NVL_PKL), "--name",
                       "nvl_nv12_l0l0_p_a", "--band", "0.2:13",
                       "--points", "14", "--gpu", "off",
                       "--level-pick", "area", "--dx-mm", "0.05",
                       "--dense-cap", "25000",
                       "--out", str(NVL_OUT)])
        rep = json.loads(
            (NVL_OUT / "nvl_nv12_l0l0_p_a.report.json")
            .read_text())
        f, s = read_touchstone(
            NVL_OUT / "nvl_nv12_l0l0_p_a.s4p", 4)
        sv = max(float(np.linalg.svd(x, compute_uv=False)[0])
                 for x in s)
        out["nvhs_wide"] = {
            "rc": rc, "band_mode": rep["band_mode"],
            "fit_sv": rep["fit_sv"],
            "points_sv": sv,
            "validity": rep["validity"],
            "wall_s": rep["wall_s"],
            "ok": bool(rc == 0
                       and rep["band_mode"] == "points_fallback"
                       and sv <= 1 + 1e-6)}
        print(json.dumps(out["nvhs_wide"]), flush=True)
    out["gate"] = bool(out["thru_fit_band"]["ok"]
                       and out["thru_fit_band"]["fit_path_ran"]
                       and out["thru_wide"]["ok"]
                       and out["nvhs_wide"]["ok"])
    out["wall_s"] = round(time.time() - t0, 1)
    rp = R / "p39_diff.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p39_diff"}
    rep["wideband"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"gate": out["gate"],
                      "wall_s": out["wall_s"]}))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
