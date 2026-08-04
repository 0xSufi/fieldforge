# SPDX-License-Identifier: Apache-2.0
"""M3.10 item 4: bridge3090 NV12_L0L0 as a TRUE differential
pair -> "pair_proof" in reports/p39_diff.json + charts.

P and N legs of one NVHS pair extracted together (In2 corridor,
out/bridge3090_si/nvl_pair_geoms.pkl), solved through the CLI
with --diff: 8 single-ended ports pair into 4 stations (2 via
truncations + 2 pad taps per leg); the corridor's differential
2-port is stations 1-2 (the via pair at each end). Zdiff is the
image impedance of the SDD block, sqrt(B/C) from ABCD at points
below the first box resonance - length-agnostic for a uniform
line. Recorded vs the 85-ohm design rule (NO hard gate: the
0.11 mm trace at dx=0.05 is 2 cells/w, demo-grade - the edge
basis that would fix it is the item-2 convicted blocker).
Charts: SDD11/SDD21 flat + hemisphere via mom.plot --mm."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))

from mom.cli import main as cli_main  # noqa: E402
from mom.mixedmode import s_renorm  # noqa: E402
from mom.touchstone import read_touchstone  # noqa: E402

R = ROOT / "validation" / "reports"
PKL = ROOT / "out" / "bridge3090_si" / "nvl_pair_geoms.pkl"
OUT = ROOT / "out" / "bridge3090_si" / "pair"
P, N = "NV12_L0L0_P_A", "NV12_L0L0_N_A"


def image_z(s2, z_ref):
    """Image impedance sqrt(B/C) of a reciprocal 2-port given
    its S (ref z_ref)."""
    s = s_renorm(s2, z_ref, 50.0)
    d = (1 - s[0, 0]) * (1 - s[1, 1]) - s[0, 1] * s[1, 0]
    a11 = ((1 + s[0, 0]) * (1 - s[1, 1])
           + s[0, 1] * s[1, 0]) / (2 * s[1, 0])
    b = 50.0 * ((1 + s[0, 0]) * (1 + s[1, 1])
                - s[0, 1] * s[1, 0]) / (2 * s[1, 0])
    c = (1 / 50.0) * d / (2 * s[1, 0])
    _ = a11
    with np.errstate(all="ignore"):
        return np.sqrt(b / c)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rc = cli_main([str(PKL), "--name", "nvl_l0l0_pair",
                   "--band", "0.2:6", "--points", "12",
                   "--gpu", "off", "--level-pick", "area",
                   "--dx-mm", "0.05", "--dense-cap", "30000",
                   "--diff", f"{P},{N}",
                   "--out", str(OUT)])
    rep = json.loads(
        (OUT / "nvl_l0l0_pair.report.json").read_text())
    k = len(rep["diff"]["stations"])
    f, smm = read_touchstone(OUT / f"nvl_l0l0_pair_mm.s{2 * k}p",
                             2 * k)
    # corridor differential 2-port = stations 1-2 (via ends)
    dd = smm[:, :2, :2]
    zs = []
    for q in range(len(f)):
        if 0.8e9 <= f[q] <= 3.0e9:
            z = image_z(dd[q], 100.0)
            if np.isfinite(z) and abs(z.imag) < abs(z.real):
                zs.append(abs(z))
    zdiff = float(np.median(zs)) if zs else float("nan")
    out = {"rc": rc,
           "band_mode": rep["band_mode"],
           "n_stations": k,
           "mm_passivity_sv": rep["diff"]["mm_passivity_sv"],
           "mm_recip": rep["diff"]["mm_recip"],
           "zdiff_ohm": round(zdiff, 2),
           "zdiff_rule_ohm": 85.0,
           "zdiff_dev_pct": round(
               100 * (zdiff - 85.0) / 85.0, 2),
           "n_z_points": len(zs),
           "note": ("recorded, not gated: 0.11 mm trace at 2 "
                    "cells/w (edge basis = convicted blocker); "
                    "single-ended-leg context has no return-"
                    "coupling error but coarse-width Z0 bias"),
           "wall_s": round(time.time() - t0, 1)}
    rp = R / "p39_diff.json"
    rj = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p39_diff"}
    rj["pair_proof"] = out
    rp.write_text(json.dumps(rj, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
