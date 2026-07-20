# SPDX-License-Identifier: Apache-2.0
"""P2 kickoff: unattended auto-convergence on the battery geometries.

Usage: python3 validation/gen_p20_converge.py    (run on the rig)
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"


def main():
    from pyff.canon_battery import (case_coupled_msl, case_msl_through,
                                    case_patch, case_stepped_lpf,
                                    case_stripline_through)
    from pyff.converge import converge
    from pyff.ffdtd import FfdtdUnavailable, load_lib
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1

    cases = {
        "msl_through": case_msl_through,
        "coupled_msl": case_coupled_msl,
        "stepped_lpf": case_stepped_lpf,
        "patch": case_patch,
    }
    out = {}
    for name, fn in cases.items():
        print(f"=== {name} ===", flush=True)
        out[name] = converge(fn, tol_lin=0.03, max_levels=4)
    # stripline runs but its through is a known ports-lane defect:
    # convergence of a defective quantity is not meaningful - excluded
    # with the finding referenced, like via (no rasterizer support).
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()[0]
    report = {
        "id": "p20_converge",
        "title": "P2 auto-convergence loop on the canonical battery",
        "hardware": gpu,
        "tolerance_lin": 0.03,
        "bound_convention": "2x last level-to-level delta",
        "cases": out,
        "excluded": {"stripline_through": "ffdtd buried-strip through "
                     "defect open (ports lane) - converging a broken "
                     "quantity is meaningless",
                     "via_transition": "rasterizer lacks vias"},
        "all_pass": bool(all(c["converged"] for c in out.values())),
    }
    (R / "p20_converge.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: {"converged": v["converged"],
                          "bound_lin": v["bound_lin"],
                          "levels": len(v["levels"]),
                          "wall_s": v["total_wall_s"]}
                      for k, v in out.items()}, indent=2))
    print("ALL PASS" if report["all_pass"] else "FAILURES")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
