# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_cal.json — P1.2 item-2 port calibration.

Consumes run_board chain outputs (report.json per board) and evaluates the
acceptance instrument verbatim:
  EVERY excitation column power sum in [0.85, 1.05] (lossless runs) AND
  no measured port |Z0| outside 5..400 ohm.

Copies each board's report.json / sparams.png / touchstone into
reports/p12_cal_<name>/ as receipts.

Usage:
  python3 validation/gen_p12_cal.py NAME=path/to/chain_out [NAME=...]
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "validation" / "reports"
REPORT = OUT / "p12_cal.json"

PSUM_LO, PSUM_HI = 0.85, 1.05
Z0_LO, Z0_HI = 5.0, 400.0


def audit(name: str, src: Path) -> dict:
    d = json.loads((src / "report.json").read_text())
    q = d["quality"]
    psums = {k: v["power_sum_median"] for k, v in q["columns"].items()}
    z0s = q["port_z0_ohm"]
    psum_ok = all(PSUM_LO <= v <= PSUM_HI for v in psums.values())
    z0_ok = all(Z0_LO <= abs(v) <= Z0_HI for v in z0s.values())
    dst = OUT / f"p12_cal_{name}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("report.json", "sparams.png", d.get("touchstone", "")):
        if f and (src / f).exists():
            shutil.copy2(src / f, dst / f)
    return {
        "board": d["board"],
        "nets": d["nets"],
        "ports": d["ports"],
        "cells_per_run": d["runs"][0]["cells"] if d.get("runs") else None,
        "power_sum_medians": psums,
        "port_z0_ohm": z0s,
        "pass_power_sums": bool(psum_ok),
        "pass_z0_plausible": bool(z0_ok),
        "PASS": bool(psum_ok and z0_ok),
        "warnings": q.get("warnings", []),
        "receipts": str(dst.relative_to(REPO)),
        "source_generated_utc": d.get("generated_utc"),
    }


def main():
    boards = {}
    for arg in sys.argv[1:]:
        name, _, path = arg.partition("=")
        boards[name] = audit(name, Path(path))

    report = json.loads(REPORT.read_text()) if REPORT.exists() else {
        "id": "p12-cal",
        "title": "P1.2 port calibration v1 on real boards (openEMS engine)",
        "gate": ("every excitation column power sum in [0.85, 1.05] "
                 "(lossless) AND no measured port |Z0| outside 5-400 ohm"),
        "method": ("walked port sites on straight runs (extract."
                   "walk_to_port_site + refine_port_sites), per-port "
                   "nearest reference plane, in-line MSL ports with "
                   "Feed_R, S = B A^-1 multi-excitation, 50-ohm renorm "
                   "from band-median measured Z0"),
        "boards": {},
        "known_limitation": (
            "CPW-environment traces (pour-adjacent, e.g. StickHub /U1D) "
            "fundamentally mismeasure with in-line vertical-reference "
            "ports: the pour return current threads the current probe, "
            "so measured Z0 collapses to single-digit ohms. Honest FAIL "
            "is recorded; closing it needs CPW-aware port geometry "
            "(post-P1.2)."),
    }
    report["boards"].update(boards)
    report["generated_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items()
                          if kk in ("PASS", "pass_power_sums",
                                    "pass_z0_plausible", "power_sum_medians",
                                    "port_z0_ohm")}
                      for k, v in boards.items()}, indent=1))


if __name__ == "__main__":
    main()
