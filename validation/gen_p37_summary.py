# SPDX-License-Identifier: Apache-2.0
"""M3.8 item 4: synthesis - deltas of the thick+edge physics vs
the banked M3.7 rect-basis benchmarks -> "summary" in
reports/p37_thick.json.

Reads the section reports the item generators banked (thick_metal,
edge_basis, edge_pozar, rautio_t35, absweep_v2) plus p36_bench,
and writes the cross-cutting picture: what turning the new physics
ON changes on the published benchmarks, and the overall M3.8 gate
roll-up."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "validation" / "reports"


def main():
    p37 = json.loads((R / "p37_thick.json").read_text())
    p36 = json.loads((R / "p36_bench.json").read_text())
    missing = [k for k in ("thick_metal", "edge_basis",
                           "edge_pozar", "rautio_t35",
                           "absweep_v2") if k not in p37]
    if missing:
        print(f"missing sections: {missing}", file=sys.stderr)
        return 2
    eb = p37["edge_basis"]["ladder"]
    ep = p37["edge_pozar"]
    tm = p37["thick_metal"]
    rt = p37["rautio_t35"]
    ab = p37["absweep_v2"]
    summary = {
        "rautio_z0_err_pct_8cw": {
            "rect": eb[1]["err_rect_pct"],
            "edge": eb[1]["err_edge_pct"]},
        "rautio_z0_err_pct_4cw": {
            "rect": eb[0]["err_rect_pct"],
            "edge": eb[0]["err_edge_pct"]},
        "pozar_bw_err_pct": {
            "rect_interp_p36": p36["pozar87"]["bw_err_pct"],
            "rect_interp": ep["rect"]["bw_err_interp_pct"],
            "rect_model": ep["rect"]["bw_err_model_pct"],
            "edge_interp": ep["edge"]["bw_err_interp_pct"],
            "edge_model": ep["edge"]["bw_err_model_pct"]},
        "pozar_fc_err_pct": {
            "rect_p36": p36["pozar87"]["fc_err_pct"],
            "edge_model": ep["edge"]["fc_err_model_pct"]},
        "thick_z0_err_pct_worst": max(
            c["err_pct"] for c in tm["cases"]),
        "rautio_t35_z0_shift_ohm": {
            "solver": rt["shift_solver"],
            "wheeler": rt["shift_wheeler"]},
        "absweep_pts": {
            "pozar": ab["pozar"]["solved_points"],
            "branchline": ab["branchline"]["solved_points"]},
        "gates": {
            "thick_metal": tm["gate"],
            "edge_ladder": p37["edge_basis"]["gate"],
            "edge_pozar": ep["gate"],
            "absweep_v2": ab["gate"]},
    }
    summary["all_gates"] = all(summary["gates"].values())
    p37["summary"] = summary
    (R / "p37_thick.json").write_text(json.dumps(p37, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if summary["all_gates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
