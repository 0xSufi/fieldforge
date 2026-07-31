# SPDX-License-Identifier: Apache-2.0
"""M3.8 item 1, documentation run: the Rautio stripline standard
(air, b = 1 mm, w = 1.4423896 mm, exactly 50 ohm at t = 0)
re-run with t = 35 um metal via the two-sheet model -> merges
"rautio_t35" into reports/p37_thick.json.

No hard gate - this DOCUMENTS what real 1-oz copper thickness
does to the published zero-thickness standard: the solver's Z0
shift vs the Wheeler/Wadell prediction (er = 1). The published
S11 = 0 / angle S21 = -90 deg values are defined AT t = 0; the
t = 35 um row is the correction a user should expect when
comparing a fabricated board against the standard."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

from gen_p37_thick import (two_port_y_thick,  # noqa: E402
                           two_sheet_model, wheeler_thick_z0)

C0 = 299792458.0
W = 1.4423896e-3
B_GS = 1.0e-3
LEN = 4.99654097e-3
T35 = 35e-6


def z0_fit(t, xp):
    nyw = 24
    dy = W / nyw
    marg = int(np.ceil(2.0 * B_GS / dy))
    ny = nyw + 2 * marg
    nx = 42
    dx = LEN / nx
    mask = np.zeros((nx, ny), bool)
    mask[:, marg:marg + nyw] = True
    ml = two_sheet_model(LEN, ny * dy, nx, ny, mask, 1.0,
                         B_GS, t, mid_edge=2 if t > 0 else False)
    rows, rhs = [], []
    for f in np.linspace(1e9, 8e9, 8):
        y11 = two_port_y_thick(ml, f, xp=xp)[0, 0]
        bl = 2 * np.pi * f / C0 * LEN
        rows.append([-1.0 / np.tan(bl), 2 * np.pi * f])
        rhs.append(np.imag(y11))
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs),
                              rcond=None)
    return float(1.0 / sol[0])


def main():
    if os.environ.get("FF_MOM_GPU") == "1":
        import cupy as xp
    else:
        xp = np
    t0 = time.time()
    z_thin = z0_fit(0.0, xp)
    z_thick = z0_fit(T35, xp)
    zw_thin = float(wheeler_thick_z0(W, B_GS, 1e-12, 1.0))
    zw_thick = float(wheeler_thick_z0(W, B_GS, T35, 1.0))
    out = {
        "t_um": 35.0,
        "z0_solver_t0": round(z_thin, 4),
        "z0_solver_t35": round(z_thick, 4),
        "shift_solver": round(z_thick - z_thin, 4),
        "z0_wheeler_t0": round(zw_thin, 4),
        "z0_wheeler_t35": round(zw_thick, 4),
        "shift_wheeler": round(zw_thick - zw_thin, 4),
        "note": "published standard defined at t=0; this row is "
                "the 1-oz-copper correction",
        "wall_s": round(time.time() - t0, 1)}
    rp = R / "p37_thick.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p37_thick"}
    rep["rautio_t35"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
