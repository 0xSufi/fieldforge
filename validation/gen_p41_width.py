# SPDX-License-Identifier: Apache-2.0
"""Coarse-width bias gate: the NV12_L0L0 pair's cross-section as a
synthetic coupled stripline vs Cohn's exact Zdiff
-> reports/p41_width.json.

The real corridor (out/bridge3090_si, In2.Cu between In1/In3) is two
0.11 mm traces on a 0.9 mm pitch, 0.2207 mm of er 4.5 to each plane.
It was solved on square 0.05 mm cells: 2.2 cells per width, which the
cell-centre rasterizer turns into a trace 2 OR 3 cells wide (0.10 or
0.15 mm) depending on where it sits on the grid - Z0 lands 8% high
or 10% low. The real run drew 2 cells; both outcomes are reproduced
here by sliding the pair 0.02 mm.

Same extraction as the p39 diff_pair gate (L-2L, mixed-mode, z0line
scan), on these grids:

  square_005_2c  dx = 0.05 mm, pair placed so each trace is 2 cells
  square_005_3c  dx = 0.05 mm, pair placed so each trace is 3 cells
  square_2       2 cells per width, edges on grid lines
  aspect4        4 cells across, cells 4x longer along the route
  aspect8        8 cells across, cells 8x longer along the route

The anisotropic grids put the unknowns across the trace, where the
edge-peaked current needs them. Gates: aspect4 within 5% of Cohn (the
quality-plan criterion) for at most 1.1x the DOFs of the square
0.05 mm grid (it measures 1.06x: 7 edges per 0.11 mm of trace against
3 per 0.05 mm); 4 cells across at 16x aspect still within 5% on under
a third of those DOFs; aspect8 within 2% on fewer DOFs than square
cells at HALF its resolution; the error falls monotonically with
cells across; the long
pitch does not matter (4 cells across at 1x, 4x and 16x aspect agree
within 0.5%); the same pair turned 90 degrees picks the other axis
and agrees within 0.5%. CPU, about three minutes."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from gen_p39_diff import _mode_2ports, cohn_z0, z0_scan  # noqa: E402
from mom.board import board_to_mom_ml  # noqa: E402
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        LayerRole, Polygon, PortSpec, Stackup,
                        StackupLayer)

R = ROOT / "validation" / "reports"
NM = 1_000_000
W_MM = 0.11            # NV12_L0L0 trace width
PITCH_MM = 0.90        # centre to centre
S_MM = PITCH_MM - W_MM
B_MM = 0.441428        # In1.Cu sheet to In3.Cu sheet
ER = 4.5
BOX_W_MM = 36 * W_MM   # side walls 3.5 b from the pair
INSET_MM = 1.0
F = 2.0e9
L1_MM = 12.0


def rect(xa, ya, xb, yb):
    return Polygon(outline=tuple(
        (int(round(x * NM)), int(round(y * NM)))
        for x, y in ((xa, ya), (xb, ya), (xb, yb), (xa, yb))))


def pair_geom(trace_mm, w_mm=W_MM, pitch_mm=PITCH_MM, along="x",
              offset_mm=0.0):
    """Coupled stripline pair SIGP/SIGN between two ground planes.
    along='y' is the same board turned 90 degrees; offset_mm slides
    the pair sideways (off the box centre)."""
    length = trace_mm + 2 * INSET_MM
    half = B_MM / 2
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(round(half * NM)), epsilon_r=ER),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(round(half * NM)), epsilon_r=ER),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))

    def box(xa, ya, xb, yb):
        return rect(xa, ya, xb, yb) if along == "x" \
            else rect(ya, xa, yb, xb)

    mid = BOX_W_MM / 2 + offset_mm
    cy = {"SIGN": mid - pitch_mm / 2, "SIGP": mid + pitch_mm / 2}
    copper = [CopperLayerGeometry(
        n, (box(0, 0, length, BOX_W_MM),), net="GND")
        for n in ("F.Cu", "B.Cu")]
    ports = []
    for net, yc in cy.items():
        copper.append(CopperLayerGeometry(
            "In1.Cu", (box(INSET_MM, yc - w_mm / 2,
                           length - INSET_MM, yc + w_mm / 2),),
            net=net))
        for tag, x in (("a", INSET_MM + 0.25),
                       ("b", length - INSET_MM - 0.25)):
            px, py = (x, yc) if along == "x" else (yc, x)
            ports.append(PortSpec(
                name=f"{net}_{tag}", x_nm=int(round(px * NM)),
                y_nm=int(round(py * NM)), layer_name="In1.Cu",
                net=net))
    return BoardGeometry(
        source="synthetic://nv12-cross-section", stackup=st,
        outline=box(0, 0, length, BOX_W_MM),
        copper=tuple(copper), nets=("SIGP", "SIGN", "GND"),
        ports=tuple(ports))


def raster_cells(model):
    """Cells actually spanning one trace, counted on the mask."""
    mk = model.rz.rz[0].mask
    ax = (model.meta.get("aspect") or {}).get("axis", "x")
    line = mk[mk.shape[0] // 2] if ax == "x" else mk[:, mk.shape[1] // 2]
    return int(line.sum()) // 2


def zdiff_l2l(along="x", offset_mm=0.0, **kw):
    """(Zdiff, info) by L-2L on the fixture with bridge options kw."""
    ss, info = {}, {}
    for ll in (L1_MM, 2 * L1_MM):
        m = board_to_mom_ml(pair_geom(ll, along=along,
                                      offset_mm=offset_mm),
                            dense_cap=None, **kw)
        ss[ll] = _mode_2ports(m, F)
        if ll == L1_MM:
            pitch = (m.meta.get("dy_mm", m.meta["dx_mm"])
                     if (m.meta.get("aspect") or {}).get("axis",
                                                         "x") == "x"
                     else m.meta["dx_mm"])
            info = {"cells_across_w": m.meta["cells_across_w"],
                    "raster_cells": raster_cells(m),
                    "pitch_across_mm": round(pitch, 5),
                    "aspect": m.meta.get("aspect")}
        info[f"n_dofs_{ll:g}mm"] = m.rz.n
    zdd, _ = z0_scan(ss[L1_MM][0], ss[2 * L1_MM][0], L1_MM * 1e-3)
    return zdd, info


CASES = (
    ("square_005_2c", dict(dx_mm=0.05, offset_mm=0.02)),
    ("square_005_3c", dict(dx_mm=0.05)),
    ("square_2", dict(cells_per_w=2)),
    ("aspect4", dict(cells_per_w=4, aspect=4)),
    ("aspect8", dict(cells_per_w=8, aspect=8)),
    ("aspect16_4across", dict(cells_per_w=4, aspect=16)),
    ("square_4", dict(cells_per_w=4)),
)


def main():
    t0 = time.time()
    zdiff_ref = 2 * cohn_z0(W_MM, S_MM, B_MM, ER)[1]
    rows = {}
    for name, kw in CASES:
        t = time.time()
        z, info = zdiff_l2l(**kw)
        info.update(
            zdiff_ohm=round(z, 3),
            err_pct=round(100 * (z / zdiff_ref - 1), 2),
            # same error against Cohn at the width the grid drew:
            # what is left is the current discretization alone
            err_vs_raster_width_pct=round(100 * (z / (2 * cohn_z0(
                info["raster_cells"] * info["pitch_across_mm"],
                PITCH_MM - info["raster_cells"]
                * info["pitch_across_mm"], B_MM, ER)[1]) - 1), 2),
            wall_s=round(time.time() - t, 1))
        rows[name] = info
        print(f"{name:18s} {json.dumps(info)}", flush=True)
    # the same pair turned 90 degrees must pick the other axis
    zy, iy = zdiff_l2l(along="y", cells_per_w=4, aspect=4)
    rot = {"zdiff_ohm": round(zy, 3), "axis": iy["aspect"]["axis"],
           "rel_diff_vs_x": float(
               abs(zy / rows["aspect4"]["zdiff_ohm"] - 1))}
    e = {k: abs(v["err_pct"]) for k, v in rows.items()}
    n = {k: v[f"n_dofs_{2 * L1_MM:g}mm"] for k, v in rows.items()}
    gates = {
        "aspect4_within_5pct": e["aspect4"] <= 5.0,
        "aspect8_within_2pct": e["aspect8"] <= 2.0,
        "monotone": (min(e["square_005_2c"], e["square_005_3c"])
                     > e["square_2"] > e["aspect4"] > e["aspect8"]),
        "aspect4_dofs_within_1p1x_of_square_005": (
            n["aspect4"] <= 1.1 * n["square_005_2c"]),
        "aspect16_within_5pct_on_a_third_of_the_dofs": (
            e["aspect16_4across"] <= 5.0
            and n["aspect16_4across"] < n["square_005_2c"] / 3),
        "aspect8_fewer_dofs_than_square_4": (
            n["aspect8"] < n["square_4"]),
        "long_pitch_irrelevant": max(
            abs(rows[k]["zdiff_ohm"] / rows["aspect4"]["zdiff_ohm"] - 1)
            for k in ("aspect16_4across", "square_4")) <= 0.005,
        "rotation": (rot["axis"] == "y"
                     and rot["rel_diff_vs_x"] <= 0.005),
    }
    gates = {k: bool(v) for k, v in gates.items()}
    out = {"id": "p41_width",
           "fixture": {"w_mm": W_MM, "pitch_mm": PITCH_MM,
                       "s_mm": round(S_MM, 4), "b_mm": B_MM, "er": ER,
                       "f_ghz": F / 1e9, "l_mm": [L1_MM, 2 * L1_MM],
                       "extraction": "L-2L mixed-mode z0line scan"},
           "zdiff_cohn_ohm": round(zdiff_ref, 3),
           "cases": rows, "rotated_90": rot, "gates": gates,
           "dofs_vs_square_005_2c": {
               k: round(n[k] / n["square_005_2c"], 3) for k in n},
           "bias_pct_times_cells": {
               k: round(rows[k]["err_vs_raster_width_pct"]
                        * rows[k]["raster_cells"], 2)
               for k in ("square_2", "aspect4", "aspect8")},
           "wall_s": round(time.time() - t0, 1),
           "gate": bool(all(gates.values()))}
    (R / "p41_width.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in (
        "zdiff_cohn_ohm", "rotated_90", "gates",
        "bias_pct_times_cells", "gate")}, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
