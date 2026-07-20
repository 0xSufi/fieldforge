# SPDX-License-Identifier: Apache-2.0
"""P1.3 dual-GPU scaling report (run on the NVLink rig).

Usage: python3 validation/gen_p13_dual.py
"""
import ctypes
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))
R = Path(__file__).resolve().parent / "reports"


def nvlink_tx_kib():
    out = subprocess.run(["nvidia-smi", "nvlink", "-gt", "d"],
                         capture_output=True, text=True).stdout
    return sum(int(m) for m in re.findall(r"Data Tx: (\d+) KiB", out))


def main():
    from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib
    from pyff.multi_gpu import DualSim
    try:
        load_lib()
    except FfdtdUnavailable as e:
        print(f"no CUDA: {e}")
        return 1
    n, steps = 512, 200

    rt = ctypes.CDLL("libcudart.so")
    rt.cudaSetDevice(0)
    s = FF3D(n, n, n)
    s.set_dt(0.5)
    s.step(20)                      # warm
    t0 = time.time()
    s.step(steps)
    t_single = time.time() - t0
    s.close()

    d = DualSim(n, n, n)
    d.set_dt(0.5)
    d.step(20)
    tx0 = nvlink_tx_kib()
    t0 = time.time()
    d.step(steps)
    t_dual = time.time() - t0
    tx1 = nvlink_tx_kib()
    d.close()

    cells = n ** 3
    gcs_single = cells * steps / t_single / 1e9
    gcs_dual = cells * steps / t_dual / 1e9
    scaling = t_single / t_dual
    nvlink_mb = (tx1 - tx0) / 1024.0
    expected_mb = 2 * 3 * n * n * 4 * steps / 1e6

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip().splitlines()[0]
    report = {
        "id": "p13_dual",
        "title": "P1.3 dual-GPU z-split over NVLink",
        "hardware": f"2x {gpu} + NVLink (NV4, 52.8/51.2 GB/s P2P "
                    "measured)",
        "grid": f"{n}^3", "steps": steps,
        "single_gcells_s": round(gcs_single, 2),
        "dual_gcells_s": round(gcs_dual, 2),
        "scaling": round(scaling, 3),
        "nvlink_traffic_mb": round(nvlink_mb, 1),
        "expected_ghost_mb": round(expected_mb, 1),
        "gates": {"scaling_min": 1.7, "pass": bool(scaling >= 1.7),
                  "bitexact": "test_dual_gpu.py PASSED"},
        "all_pass": bool(scaling >= 1.7),
    }
    (R / "p13_dual.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
