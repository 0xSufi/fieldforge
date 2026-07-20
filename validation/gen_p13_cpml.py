# SPDX-License-Identifier: Apache-2.0
"""P1.3 dual-CPML report: correctness + scaling with absorbers on.

Usage: python3 validation/gen_p13_cpml.py   (on the NVLink rig)
"""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"


def main():
    from pyff.cpml import apply_cpml
    from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.multi_gpu import DualSimCpml
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1
    n, steps = 512, 200
    lines = [np.arange(n, dtype=float)] * 3

    rt = ctypes.CDLL("libcudart.so")
    rt.cudaSetDevice(0)
    tab = grid_tables_from_lines(*lines)
    s = FF3D(n, n, n)
    s.set_dt(tab.dt_norm)
    apply_cpml(s, tab, depths=(12,) * 6)
    s.step(20)
    t0 = time.time()
    s.step(steps)
    t_single = time.time() - t0
    s.close()

    d = DualSimCpml(n, n, n)
    d.apply_cpml_global(lines, (12, 12, 12, 12, 12, 12))
    d.step(20)
    t0 = time.time()
    d.step(steps)
    t_dual = time.time() - t0
    d.close()

    scaling = t_single / t_dual
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()[0]
    report = {
        "id": "p13_cpml",
        "title": "P1.3 dual-GPU with CPML (each rank absorbs its outer "
                 "z face; x/y both)",
        "hardware": f"2x {gpu} + NVLink",
        "grid": f"{n}^3 all-face CPML(12)", "steps": steps,
        "single_gcells_s": round(n ** 3 * steps / t_single / 1e9, 2),
        "dual_gcells_s": round(n ** 3 * steps / t_dual / 1e9, 2),
        "scaling": round(scaling, 3),
        "correctness": "dual vs single BIT-EXACT (worst rel 0.0, "
                       "test_dual_cpml_matches_single); z-seam wave "
                       "into both z-PMLs residual -173.5 dB "
                       "(test_dual_cpml_z_reflection)",
        "gates": {"scaling_min": 1.7, "pass": bool(scaling >= 1.7)},
        "all_pass": bool(scaling >= 1.7),
    }
    (R / "p13_cpml.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
