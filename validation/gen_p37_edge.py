# SPDX-License-Identifier: Apache-2.0
"""M3.8 item 2 gate: edge-singular basis on the Rautio Z0 ladder
-> merges "edge_basis" into reports/p37_thick.json.

Gate: the with-edges Z0 error at 8 cells/w drops to <= 0.4% (rect
basis reads ~1.4% at 12 c/w) and the 4/8/12 ladder improves
monotonically; rect-only path untouched (augmentation).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))
R = ROOT / "validation" / "reports"

from mom.edgebasis import two_port_y_edges  # noqa: E402
from mom.ports import two_port_y  # noqa: E402
from mom.rooftop import MultiRooftopZ, RooftopZ  # noqa: E402
from mom.shielded import Stack  # noqa: E402

C0 = 299792458.0
W_EXACT = 1.4423896e-3          # exactly 50 ohm (Cohn), air, b=1mm
B_GS = 1.0e-3


def z0_fit(nyw, use_edges):
    dy = W_EXACT / nyw
    marg = int(np.ceil(5.0e-3 / dy))
    ny = nyw + 2 * marg
    nx = 42
    length = 4.99654097e-3
    mask = np.zeros((nx, ny), bool)
    mask[:, marg:marg + nyw] = True
    rz = RooftopZ(length, ny * dy, nx, ny, mask,
                  Stack(((1.0, B_GS / 2), (1.0, B_GS / 2)), 1),
                  km=8)
    rows, rhs = [], []
    for f in np.linspace(1e9, 8e9, 8):
        if use_edges:
            y11 = two_port_y_edges(rz, f)[0, 0]
        else:
            y11 = two_port_y(rz, f)[0, 0]
        bl = 2 * np.pi * f / C0 * length
        rows.append([-1.0 / np.tan(bl), 2 * np.pi * f])
        rhs.append(np.imag(y11))
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs),
                              rcond=None)
    return float(1.0 / sol[0])


def main():
    t0 = time.time()
    ladder = []
    for nyw in (4, 8, 12):
        z_rect = z0_fit(nyw, False)
        z_edge = z0_fit(nyw, True)
        ladder.append({
            "cells_per_w": nyw,
            "z0_rect": round(z_rect, 4),
            "err_rect_pct": round(abs(z_rect - 50) / 50 * 100, 4),
            "z0_edge": round(z_edge, 4),
            "err_edge_pct": round(abs(z_edge - 50) / 50 * 100, 4)})
        print(json.dumps(ladder[-1]), flush=True)
    e_edge = [c["err_edge_pct"] for c in ladder]
    gate = bool(ladder[1]["err_edge_pct"] <= 0.4
                and e_edge[0] >= e_edge[1] >= e_edge[2]
                and all(c["err_edge_pct"] < c["err_rect_pct"]
                        for c in ladder))
    out = {"ladder": ladder, "gate": gate,
           "wall_s": round(time.time() - t0, 1)}
    rp = R / "p37_thick.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p37_thick"}
    rep["edge_basis"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"gate": gate, "wall_s": out["wall_s"]}))
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
