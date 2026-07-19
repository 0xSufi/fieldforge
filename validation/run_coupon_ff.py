# SPDX-License-Identifier: Apache-2.0
"""FieldForge side of the P0.5 cross-check: coupon .kicad_pcb -> extraction
-> N single-excitation openEMS runs -> Touchstone.

Usage: python validation/run_coupon_ff.py {se|diff} [--fmax 20e9] [--threads 8]
Writes validation/reports/coupon_<kind>_ff.s2p / .s4p + run metadata JSON.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))

BOARDS = REPO / "validation" / "boards"
REPORTS = REPO / "validation" / "reports"


def coupon_ports(geometry, nets, ref_layer="B.Cu", length_mm=0.5):
    """Trace-end ports for the coupon nets, numbered left-before-right per
    net (matching make_coupon's SP numbering: odd=left/excite-side)."""
    from pyff.board_sim import BoardPort

    ports = []
    number = 0
    for net in nets:
        sites = [p for p in geometry.ports if p.net == net]
        if len(sites) != 2:
            raise RuntimeError(f"{net}: expected 2 trace endpoints, got {len(sites)}")
        # trace width from the copper polygons of this net (y extent of outline)
        polys = [c for c in geometry.copper if c.net == net and c.layer_name == "F.Cu"]
        ys = [v[1] for p in polys[0].polygons for v in p.outline]
        width_mm = (max(ys) - min(ys)) / 1e6
        for site in sorted(sites, key=lambda s: s.x_nm):
            number += 1
            direction = "+x" if number % 2 == 1 else "-x"
            ports.append(BoardPort(
                number=number,
                x_mm=site.x_nm / 1e6, y_mm=site.y_nm / 1e6,
                direction=direction, layer="F.Cu", ref_layer=ref_layer,
                width_mm=width_mm, length_mm=length_mm))
    return ports


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["se", "diff"])
    ap.add_argument("--fmax", type=float, default=20e9)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--lossless", action="store_true",
                    help="zero all loss tangents (apples-to-apples vs "
                         "gerber2ems, which ignores dielectric loss)")
    args = ap.parse_args()

    from pyff.board_sim import build_board_simspec
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    from pyff.openems import run_openems
    from pyff.touchstone import write_touchstone

    if args.kind == "se":
        board = BOARDS / "coupon_se" / "coupon_se.kicad_pcb"
        nets = ["SE"]
    else:
        board = BOARDS / "coupon_diff" / "coupon_diff.kicad_pcb"
        nets = ["DP_P", "DP_N"]

    print(f"extracting {board.name} ...")
    with headless_board(board) as (kicad, kboard):
        geometry, report = extract_geometry(kboard, nets + ["GND"],
                                            board_path=str(board))
    if args.lossless:
        from dataclasses import replace

        from pyff.model import Stackup

        geometry = replace(geometry, stackup=Stackup(layers=tuple(
            replace(l, loss_tangent=0.0) if l.loss_tangent else l
            for l in geometry.stackup.layers)))
        print("lossless mode: loss tangents zeroed (matching gerber2ems)")

    ports = coupon_ports(geometry, nets)
    print(f"{len(ports)} ports; stackup source={report.stackup_source}; "
          f"assumed={report.assumed_fields}")

    tag = f"{args.kind}_lossless" if args.lossless else args.kind
    results = []
    meta = {"runs": []}
    workroot = REPORTS / f"coupon_{tag}_work"
    for p in ports:
        spec = build_board_simspec(
            geometry, ports, excite_port=p.number, fmax_hz=args.fmax,
            name=f"coupon_{args.kind}")
        cells = (len(spec.grid_x) - 1) * (len(spec.grid_y) - 1) * (len(spec.grid_z) - 1)
        print(f"run exc{p.number}: grid {len(spec.grid_x)}x{len(spec.grid_y)}"
              f"x{len(spec.grid_z)} = {cells / 1e3:.0f}k cells")
        res = run_openems(spec, workroot / f"exc{p.number}",
                          threads=args.threads, timeout_s=7200)
        results.append(res)
        log = (workroot / f"exc{p.number}" / "runner.log").read_text()
        import re
        m = re.findall(r"Timestep:\s+(\d+).*\((-?[\d.]+)dB\)", log)
        meta["runs"].append({"excite": p.number,
                             "cells": cells,
                             "timesteps": int(m[-1][0]) if m else None,
                             "final_energy_db": float(m[-1][1]) if m else None})

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = write_touchstone(results, REPORTS / f"coupon_{tag}_ff.s2p",
                           name=f"coupon_{tag}_fieldforge")
    meta.update({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "board": str(board.relative_to(REPO)),
        "fmax_hz": args.fmax,
        "touchstone": out.name,
        "extraction": {"stackup_source": report.stackup_source,
                       "assumed": report.assumed_fields,
                       "counts": report.counts},
    })
    (REPORTS / f"coupon_{tag}_ff.json").write_text(
        json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
