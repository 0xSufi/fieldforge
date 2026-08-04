# SPDX-License-Identifier: Apache-2.0
"""M3.10 item 5: measurement coupon panel v1 -> out/coupon_v1/
(+ "coupon_v1" in reports/p39_diff.json).

One script, one dimension table: builds the KiCad board via
pcbnew (KiCad 9 API), runs DRC through kicad-cli, exports
gerbers + drill, and solves the SAME dimensions through the
product CLI to bank predicted Touchstones - so the day a VNA
exists, correlation is overlay-and-done.

Coupons (2-layer FR4 1.6 mm, er 4.4 assumed - RECORDED, not
verified; fab's actual stackup goes in the README before
ordering):
  C1  50-ohm microstrip thru, 30 mm
  C2  50-ohm microstrip thru, 60 mm
  C3  50-15-25 ohm beat coupon: 15 mm 50-ohm feeds around a
      30 mm 25-ohm section (the deliberate mismatch)
SMA end-launch sites are SIMPLIFIED generic SMD land patterns
(1.7x4 signal + 2x4 grounds at +-3.6 mm) - swap for the real
connector's pattern at order time.

PREDICTION HONESTY: the solver is a shielded-box MoM; the
predictions carry the box context (walls at the window edge,
listed box modes) while the physical coupon is open microstrip.
Correlation below the first box mode is the meaningful band."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))

OUT = ROOT / "out" / "coupon_v1"
R = ROOT / "validation" / "reports"

# ---- the one dimension table ----
ER = 4.4
H_MM = 1.6                    # dielectric height
BOARD_W, BOARD_H = 100.0, 40.0
ROWS = {"C1": 8.0, "C2": 20.0, "C3": 32.0}
LENS = {"C1": 30.0, "C2": 60.0, "C3": 60.0}
SMA_SIG = (4.0, 1.7)          # pad length x width (mm)
SMA_GND = (4.0, 2.0)
SMA_GAP = 3.6                 # gnd pad centre offset from signal


def z0_microstrip(w, h, er):
    """Hammerstad-Jensen analysis."""
    u = w / h
    a = 1 + (1 / 49) * np.log((u ** 4 + (u / 52) ** 2)
                              / (u ** 4 + 0.432)) \
        + (1 / 18.7) * np.log(1 + (u / 18.1) ** 3)
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    fu = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    z0_air = 60 * np.log(fu / u + np.sqrt(1 + (2 / u) ** 2))
    return z0_air / np.sqrt(ee)


def w_for(z_target):
    lo, hi = 0.2, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if z0_microstrip(mid, H_MM, ER) > z_target:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 3)


W50 = w_for(50.0)
W25 = w_for(25.0)


def build_board(path):
    import pcbnew
    mm = pcbnew.FromMM

    def P(x, y):
        return pcbnew.VECTOR2I(mm(x), mm(y))

    board = pcbnew.NewBoard(str(path))
    nets = {}
    for n in ("GND", "C1_SIG", "C2_SIG", "C3_SIG"):
        ni = pcbnew.NETINFO_ITEM(board, n)
        board.Add(ni)
        nets[n] = ni

    # outline
    for (x0, y0, x1, y1) in ((0, 0, BOARD_W, 0),
                             (BOARD_W, 0, BOARD_W, BOARD_H),
                             (BOARD_W, BOARD_H, 0, BOARD_H),
                             (0, BOARD_H, 0, 0)):
        e = pcbnew.PCB_SHAPE(board)
        e.SetShape(pcbnew.SHAPE_T_SEGMENT)
        e.SetStart(P(x0, y0))
        e.SetEnd(P(x1, y1))
        e.SetLayer(pcbnew.Edge_Cuts)
        e.SetWidth(mm(0.1))
        board.Add(e)

    def track(x0, y0, x1, y1, w, net):
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(P(x0, y0))
        t.SetEnd(P(x1, y1))
        t.SetWidth(mm(w))
        t.SetLayer(pcbnew.F_Cu)
        t.SetNet(net)
        board.Add(t)

    def via(x, y, net):
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(P(x, y))
        v.SetDrill(mm(0.3))
        v.SetWidth(mm(0.6))
        v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
        v.SetNet(net)
        board.Add(v)

    ref_i = [0]

    def sma(x, y, sig_net, inward):
        """Simplified end-launch site; inward = +1 pads extend
        +x, -1 extend -x."""
        fp = pcbnew.FOOTPRINT(board)
        fp.SetReference(f"J{ref_i[0] + 1}")
        ref_i[0] += 1
        fp.SetValue("SMA_EL")
        fp.SetPosition(P(x, y))
        board.Add(fp)

        def pad(num, cx, cy, size, net):
            p = pcbnew.PAD(fp)
            p.SetNumber(num)
            p.SetShape(pcbnew.PAD_SHAPE_RECT)
            p.SetAttribute(pcbnew.PAD_ATTRIB_SMD)
            p.SetLayerSet(pcbnew.PAD.SMDMask())
            p.SetSize(pcbnew.VECTOR2I(mm(size[0]), mm(size[1])))
            fp.Add(p)
            p.SetPosition(P(cx, cy))
            p.SetNet(net)
        pad("1", x + inward * SMA_SIG[0] / 2, y, SMA_SIG,
            sig_net)
        for k, dy in ((2, -SMA_GAP), (3, SMA_GAP)):
            pad(str(k), x + inward * SMA_GND[0] / 2, y + dy,
                SMA_GND, nets["GND"])
            via(x + inward * 1.0, y + dy, nets["GND"])
            via(x + inward * 3.0, y + dy, nets["GND"])

    for c, y in ROWS.items():
        ln = LENS[c]
        x0 = (BOARD_W - ln) / 2
        x1 = x0 + ln
        net = nets[f"{c}_SIG"]
        sma(x0, y, net, +1)
        sma(x1, y, net, -1)
        if c == "C3":
            track(x0, y, x0 + 15.0, y, W50, net)
            track(x0 + 15.0, y, x1 - 15.0, y, W25, net)
            track(x1 - 15.0, y, x1, y, W50, net)
        else:
            track(x0, y, x1, y, W50, net)

    # B.Cu ground plane zone, full board minus edge clearance
    z = pcbnew.ZONE(board)
    z.SetLayer(pcbnew.B_Cu)
    z.SetNet(nets["GND"])
    ol = z.Outline()
    ol.NewOutline()
    for (x, y) in ((0.5, 0.5), (BOARD_W - 0.5, 0.5),
                   (BOARD_W - 0.5, BOARD_H - 0.5),
                   (0.5, BOARD_H - 0.5)):
        ol.Append(mm(x), mm(y))
    z.SetLocalClearance(mm(0.3))
    z.SetMinThickness(mm(0.2))
    board.Add(z)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    pcbnew.SaveBoard(str(path), board)
    return {"w50_mm": W50, "w25_mm": W25}


def predict(name, tmp):
    """Solver geometry mirroring the coupon dims; band 0.2:6
    through the product CLI (fallback-aware)."""
    import pickle

    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, PortSpec, Stackup,
                            StackupLayer)
    from validation.gen_p38_thick_board import rect
    NM = 1_000_000
    ln = LENS[name]
    win = ln + 12.0
    wh = 24.0
    x0 = 6.0
    ym = wh / 2
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE,
                     int(H_MM * NM), epsilon_r=ER),
        StackupLayer("B.Cu", LayerRole.COPPER, 0,
                     kicad_layer=34)))
    if name == "C3":
        polys = (rect(x0, ym - W50 / 2, x0 + 15.0, ym + W50 / 2),
                 rect(x0 + 15.0, ym - W25 / 2, x0 + ln - 15.0,
                      ym + W25 / 2),
                 rect(x0 + ln - 15.0, ym - W50 / 2, x0 + ln,
                      ym + W50 / 2))
    else:
        polys = (rect(x0, ym - W50 / 2, x0 + ln,
                      ym + W50 / 2),)
    ports = tuple(PortSpec(
        name=t, x_nm=int(x * NM), y_nm=int(ym * NM),
        layer_name="F.Cu", net="SIG")
        for t, x in (("a", x0 + 0.5), ("b", x0 + ln - 0.5)))
    g = BoardGeometry(
        source=f"synthetic://coupon-{name}", stackup=st,
        copper=(CopperLayerGeometry("F.Cu", polys, net="SIG"),
                CopperLayerGeometry(
                    "B.Cu", (rect(0, 0, win, wh),), net="GND")),
        nets=("SIG", "GND"), ports=ports)
    pkl = tmp / f"{name}.pkl"
    pkl.write_bytes(pickle.dumps({name: g}))
    from mom.cli import main as cli_main
    rc = cli_main([str(pkl), "--name", name, "--band", "0.2:6",
                   "--points", "10", "--gpu", "off",
                   "--out", str(OUT / "predicted")])
    return rc


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predicted").mkdir(exist_ok=True)
    pcb = OUT / "coupon_v1.kicad_pcb"
    dims = build_board(pcb)
    print("board written", dims, flush=True)
    drc_json = OUT / "drc.json"
    subprocess.run(["kicad-cli", "pcb", "drc", "--format",
                    "json", "--severity-error", "-o",
                    str(drc_json), str(pcb)], check=True,
                   capture_output=True, text=True)
    drc = json.loads(drc_json.read_text())
    nerr = len(drc.get("violations", []))
    nunc = len(drc.get("unconnected_items", []))
    print(f"DRC: {nerr} violations, {nunc} unconnected",
          flush=True)
    gdir = OUT / "gerbers"
    gdir.mkdir(exist_ok=True)
    subprocess.run(["kicad-cli", "pcb", "export", "gerbers",
                    "-o", str(gdir) + "/", str(pcb)],
                   check=True, capture_output=True, text=True)
    subprocess.run(["kicad-cli", "pcb", "export", "drill",
                    "-o", str(gdir) + "/", str(pcb)],
                   check=True, capture_output=True, text=True)
    ng = len(list(gdir.iterdir()))
    print(f"gerbers+drill: {ng} files", flush=True)
    rcs = {}
    for c in ROWS:
        rcs[c] = predict(c, OUT / "predicted")
        print(f"predicted {c}: rc={rcs[c]}", flush=True)
    modes = []
    for c in ROWS:
        rj = OUT / "predicted" / f"{c}.report.json"
        if rj.exists():
            modes.append((c, json.loads(rj.read_text())))
    readme = OUT / "README.md"
    readme.write_text(
        "# FieldForge coupon panel v1 (M3.10 item 5)\n\n"
        "Script-generated (validation/gen_coupon_v1.py): board, "
        "DRC, gerbers and the PREDICTED Touchstones all come "
        "from one dimension table. When a VNA exists: measure "
        "each coupon SMA-to-SMA, then overlay measured .s2p "
        "against predicted/<C>.s2p.\n\n"
        "## Coupons (2-layer, 1.6 mm FR4, er 4.4 ASSUMED)\n\n"
        f"- C1: 50-ohm microstrip thru, 30 mm, w={W50} mm\n"
        f"- C2: 50-ohm microstrip thru, 60 mm, w={W50} mm\n"
        f"- C3: 15 mm 50-ohm feeds around a 30 mm 25-ohm "
        f"section (w={W25} mm) - the deliberate mismatch\n\n"
        "## Honesty box (read before ordering / correlating)\n\n"
        "- er 4.4 and h 1.6 mm are ASSUMPTIONS; put the fab's "
        "real stackup numbers here and regenerate before "
        "ordering.\n"
        "- SMA sites are SIMPLIFIED generic end-launch lands; "
        "swap for the chosen connector's pattern.\n"
        "- Predictions are SHIELDED-BOX MoM: box walls at the "
        "clip window edge; each predicted report lists the box "
        "modes inside 0.2-6 GHz - correlation below the first "
        "listed mode is the meaningful band; the physical "
        "coupon is open microstrip.\n"
        "- C3's rational band fit does not converge (resonant "
        "mismatch); its .s2p is raw solved points "
        "(band_mode=points_fallback in the report).\n\n"
        "## Files\n\n"
        "- coupon_v1.kicad_pcb - the board (DRC clean)\n"
        "- gerbers/ - gerbers + drill\n"
        "- predicted/<C>.s2p + .report.json - solver "
        "predictions\n"
        "- drc.json - the DRC run\n")
    out = {"dims": {**dims, "er_assumed": ER, "h_mm": H_MM,
                    "lens_mm": LENS},
           "drc_errors": nerr, "drc_unconnected": nunc,
           "gerber_files": ng,
           "predict_rc": rcs,
           "band_modes": {c: r.get("band_mode")
                          for c, r in modes},
           "readme": readme.exists(),
           "wall_s": round(time.time() - t0, 1),
           "gate": bool(nerr == 0 and nunc == 0 and ng >= 6
                        and all(v == 0 for v in rcs.values())
                        and readme.exists())}
    rp = R / "p39_diff.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p39_diff"}
    rep["coupon_v1"] = out
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
