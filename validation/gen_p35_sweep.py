# SPDX-License-Identifier: Apache-2.0
"""M3.6 sweep driver (item 3): 21-point band sweep of hackrf_lna_c1 native
through the GPU path; band Touchstone to /data2/fieldforge/p35/.

Usage: m36_sweep.py <geoms.ffgeo.json.gz> [npts] [f0_ghz] [f1_ghz]
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyff.geomcache import load_geometry_cache  # noqa: E402

import numpy as np  # noqa: E402

npts = int(sys.argv[2]) if len(sys.argv) > 2 else 21
f0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
f1 = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
g = load_geometry_cache(sys.argv[1])["hackrf_lna_c1"]

from mom.board import board_to_mom_ml, solve_iports  # noqa: E402

m = board_to_mom_ml(g, cells_per_w=8, dense_cap=None)
print(f"hackrf_lna_c1 native n={m.rz.n}", flush=True)
os.environ["FF_MOM_GPU"] = "1"
freqs = np.linspace(f0 * 1e9, f1 * 1e9, npts)
walls = []
rows = []
for f in freqs:
    t0 = time.time()
    s, _ = solve_iports(m, float(f))
    walls.append(time.time() - t0)
    rows.append(s)
    print(f"  {f / 1e9:5.2f} GHz  {walls[-1]:5.2f}s  "
          f"|S11| {abs(s[0, 0]):.4f}  |S21| {abs(s[1, 0]):.3e}",
          flush=True)
out = Path("/data2/fieldforge/p35")
out.mkdir(parents=True, exist_ok=True)
lines = ["! FieldForge M3.6 band sweep, hackrf_lna_c1 native",
         "# HZ S RI R 50"]
for f, s in zip(freqs, rows):
    o = (s[0, 0], s[1, 0], s[0, 1], s[1, 1])
    lines.append(f"{f:.6e} " + " ".join(
        f"{v.real:.9e} {v.imag:.9e}" for v in o))
(out / "hackrf_lna_c1_band.s2p").write_text(
    "\n".join(lines) + "\n")
print(f"sweep: {npts} pts, first {walls[0]:.2f}s (setup), "
      f"rest max {max(walls[1:]):.2f}s mean "
      f"{np.mean(walls[1:]):.2f}s (gate < 8 s/pt)", flush=True)
print("DONE", flush=True)
