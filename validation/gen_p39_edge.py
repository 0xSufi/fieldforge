# SPDX-License-Identifier: Apache-2.0
"""M3.10 item 2: edge-singular basis on the PRODUCT path ->
"edge_product" in reports/p39_diff.json.

VERDICT: CONVICTED BLOCKER (gate false). The M3.8 edge
augmentation was validated with WALL-GAP ports whose excitation
and current measurement span the full augmented x-lattice column
(strips + edge halves - nport_y_edges drives v[n+we] and sums
sol over edge rows). The product path's INTERIOR VIA ports
couple through junction charge built on strip rooftop divergence
only, so in the augmented space the port sees a fraction of the
line current and reads as an OPEN. This script reproduces the
numbers: thin stripline thru at 3 and 8 cells/width, plain vs
edge='unsafe' (solve_iports refuses plain edge=True). Session
diagnostics (2026-08-04): layout verified by kill/nocross
experiments (both recover plain bit-exact); Tikhonov on the edge
block up to 0.5x diag leaves |S21| <= 0.06 - not a conditioning
problem. Fix = edge-subspace via-junction columns + edge current
in the port measurement (queued as solver work)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))
sys.path.insert(0, str(ROOT / "validation"))

from gen_p38_thick_board import B_MM, ER, INSET_MM, NM, rect  # noqa: E402
from mom.board import board_to_mom_ml, solve_iports  # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, PortSpec, Stackup,
                        StackupLayer)

R = ROOT / "validation" / "reports"
F = 2.0e9
DX_MM = 0.2


def thin_geom(trace_mm, w_mm, y0, y1):
    length_mm = trace_mm + 2 * INSET_MM
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0,
                     kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(B_MM / 2 * NM), epsilon_r=ER),
        StackupLayer("B.Cu", LayerRole.COPPER, 0,
                     kicad_layer=34)))
    ym = (y0 + y1) / 2
    ports = tuple(PortSpec(
        name=t, x_nm=int(x * NM), y_nm=int(ym * NM),
        layer_name="In1.Cu", net="SIG")
        for t, x in (("a", INSET_MM + 0.3),
                     ("b", length_mm - INSET_MM - 0.3)))
    return BoardGeometry(
        source="synthetic://thin-edge", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (rect(0, 0, length_mm, 24.0),),
                                net="GND"),
            CopperLayerGeometry("In1.Cu",
                                (rect(INSET_MM, y0,
                                      length_mm - INSET_MM, y1),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu",
                                (rect(0, 0, length_mm, 24.0),),
                                net="GND")),
        nets=("SIG", "GND"), ports=ports)


def main():
    t0 = time.time()
    rows = []
    for cells, w, y0, y1 in ((3, 0.6, 11.8, 12.4),
                             (8, 1.6, 11.2, 12.8)):
        m = board_to_mom_ml(thin_geom(24.0, w, y0, y1),
                            dx_mm=DX_MM)
        row = {"cells_per_w": cells, "n_dofs": m.rz.n}
        for label, edge in (("plain", False),
                            ("edge_unsafe", "unsafe")):
            s, _ = solve_iports(m, F, edge=edge)
            row[label] = {"s11": round(abs(s[0, 0]), 4),
                          "s21": round(abs(s[1, 0]), 4)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = {
        "gate": False,
        "refuted": (
            "edge augmentation does not compose with interior "
            "via ports: via junction charge couples to strip "
            "divergence only, so the port measures a fraction "
            "of the augmented-space line current and reads as "
            "an open at EVERY width (thru fixture |S21| plain "
            "vs edge below). Wall-gap ports (the M3.8 "
            "validation context) drive and measure strips+edges "
            "together and remain the edge basis's only valid "
            "port type. Fix = edge-subspace via-junction "
            "columns + edge current in the measurement."),
        "thru_rows": rows,
        "tikhonov_note": ("session 2026-08-04: alpha up to "
                          "0.5x diag leaves |S21| <= 0.06 - "
                          "not a conditioning problem"),
        "wall_s": round(time.time() - t0, 1)}
    rp = R / "p39_diff.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p39_diff"}
    rep["edge_product"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"gate": False, "refuted": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
