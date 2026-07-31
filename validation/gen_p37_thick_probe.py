# SPDX-License-Identifier: Apache-2.0
"""Probe: does adding side-face via columns close the ~10%
thickness-shift deficit of the two-sheet model? One case, the
worst gate miss (w=2.6 mm, t/b=0.05, err 1.114%)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from gen_p37_thick import wheeler_thick_z0, z0_fit_thick  # noqa: E402

if os.environ.get("FF_MOM_GPU") == "1":
    import cupy as xp
else:
    xp = np

er, b_gs, dy, dx = 2.2, 3.16e-3, 0.05e-3, 0.2e-3
w_cells, tob = 52, 0.05
t = tob * b_gs
z0_ref = float(wheeler_thick_z0(w_cells * dy, b_gs, t, er))
t0 = time.time()
z0_sv = z0_fit_thick(w_cells, dy, b_gs, er, t, 120, dx, xp=xp,
                     mid_edge=True)
print(json.dumps({
    "z0_wheeler": round(z0_ref, 3),
    "z0_two_sheet": 46.267,
    "z0_mid_edge": round(z0_sv, 3),
    "err_two_sheet_pct": 1.114,
    "err_mid_edge_pct": round(abs(z0_sv - z0_ref) / z0_ref * 100,
                               3),
    "wall_s": round(time.time() - t0, 1)}))
