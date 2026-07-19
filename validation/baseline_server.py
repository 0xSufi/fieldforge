# SPDX-License-Identifier: Apache-2.0
"""Record the 128-thread openEMS baseline on binyu@server (P0.8).

Runs the *identical* SE-coupon grid used for the dev-box entry, parses the
steady-state MC/s figure, and fills the 'openems-epyc-128t' entry in
validation/baselines.json. Run ON the server:

    python3 validation/baseline_server.py [--threads 128]
"""
import argparse
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))

BASELINES = REPO / "validation" / "baselines.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=128)
    args = ap.parse_args()

    from pyff.board_sim import build_board_simspec
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    from pyff.openems import run_openems

    board = REPO / "validation" / "boards" / "coupon_se" / "coupon_se.kicad_pcb"
    with headless_board(board) as (kicad, kboard):
        geometry, _ = extract_geometry(kboard, ["SE", "GND"], board_path=str(board))

    sys.path.insert(0, str(REPO / "validation"))
    from run_coupon_ff import coupon_ports

    ports = coupon_ports(geometry, ["SE"])
    spec = build_board_simspec(geometry, ports, excite_port=1, fmax_hz=20e9,
                               name="baseline")
    cells = (len(spec.grid_x) - 1) * (len(spec.grid_y) - 1) * (len(spec.grid_z) - 1)

    with TemporaryDirectory(prefix="ffbaseline-") as td:
        run_openems(spec, Path(td), threads=args.threads)
        log = (Path(td) / "runner.log").read_text()

    speeds = [float(m) for m in re.findall(r"Speed:\s+([\d.]+) MC/s", log)]
    if not speeds:
        raise RuntimeError("no speed lines in runner log")
    steady = sorted(speeds[len(speeds) // 2:])[len(speeds[len(speeds) // 2:]) // 2]

    data = json.loads(BASELINES.read_text())
    for e in data["entries"]:
        if e["id"] == "openems-epyc-128t":
            e.update({
                "threads": args.threads,
                "grid_cells": cells,
                "structure": "P0.5 SE coupon, identical grid to openems-devbox-8t",
                "mcells_per_s": round(steady, 1),
                "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "node_detail": platform.node(),
            })
            e.pop("blocked", None)
    BASELINES.write_text(json.dumps(data, indent=2) + "\n")
    print(f"baseline recorded: {steady:.1f} MC/s on {cells} cells "
          f"({args.threads} threads)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
