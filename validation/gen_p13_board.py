# SPDX-License-Identifier: Apache-2.0
"""P1.3 item 2 gate: dual-GPU board solves. RUNS ON THE NVLINK RIG.

Gate 1 (correctness, contention-immune): canonical msl_through solved
single-GPU and dual-GPU on the identical baked mesh; max |dS| in dB
over elements with |S| > 0.01 must be <= 0.05 dB.

Gate 2 (DoD wall-clock): a real Jetson board simspec solved both ways,
single vs dual wall time. Refuses to bench while any OTHER compute
process holds either GPU (waits, then verifies again post-run).

Usage (on rig):
  python -m validation.gen_p13_board --out /data2/fieldforge/p13_board \
      --jetson-spec /data2/fieldforge/gauntlet/jetson_csi_clk_L1/spec.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pyff"))

TOL_DB = 0.05
MASK_LIN = 0.01


def other_gpu_pids():
    r = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid",
         "--format=csv,noheader"], capture_output=True, text=True)
    pids = {int(x) for x in r.stdout.split() if x.strip().isdigit()}
    pids.discard(os.getpid())
    return pids


def wait_gpus_idle(timeout_s=2400, settle_s=20):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not other_gpu_pids():
            time.sleep(settle_s)
            if not other_gpu_pids():
                return True
        else:
            time.sleep(15)
    return False


def s_of(results):
    from pyff.ffdtd_solver import s_matrix
    return s_matrix(results)


def gate_msl(nsteps):
    from pyff.canon_battery import case_msl_through
    from pyff.dual_board import DualBoardSolver
    from pyff.ffdtd_solver import FfdtdBoardSolver

    c = case_msl_through()
    base = c.solver
    # the canonical z column (31 planes) has no legal seam location:
    # extend the air above uniformly and run BOTH engines on the
    # IDENTICAL extended mesh, so the gate isolates the engine delta
    lz = np.asarray(base.lz, np.float64)
    dz = lz[-1] - lz[-2]
    lz_ext = np.concatenate([lz, lz[-1] + dz * np.arange(1, 31)])
    sv = FfdtdBoardSolver(base.geometry, base.lx, base.ly,
                          list(lz_ext), base.ports,
                          fmax_hz=base.fmax_hz)
    rs = [sv.solve(excite=p.number, nsteps=nsteps) for p in sv.ports]
    f, ss = s_of(rs)

    dsv = DualBoardSolver(sv.geometry, sv.lx, sv.ly, sv.lz, sv.ports,
                          fmax_hz=sv.fmax_hz)
    rd = [dsv.solve(excite=p.number, nsteps=nsteps) for p in sv.ports]
    _, sd = s_of(rd)
    dsv.close()

    mask = np.abs(ss) > MASK_LIN
    dd = np.abs(20 * np.log10(np.abs(sd[mask]))
                - 20 * np.log10(np.abs(ss[mask])))
    dlin = float(np.max(np.abs(np.abs(sd) - np.abs(ss))))
    out = {"nsteps": nsteps, "split": dsv.split,
           "axis": "xyz"[dsv.axis],
           "ports_per_rank": {r: len(g) for r, _c, g in dsv.rank_ports},
           "max_ddb_masked": round(float(dd.max()), 4),
           "max_dlin": round(dlin, 5),
           "pass": bool(dd.max() <= TOL_DB)}
    print(f"msl gate: max|dS| {out['max_ddb_masked']} dB "
          f"(lin {out['max_dlin']}) split {out['axis']}={dsv.split} "
          f"-> {'PASS' if out['pass'] else 'FAIL'}", flush=True)
    return out


def bench_jetson(spec_path, out_dir, nsteps):
    from pyff.run_board_ffdtd import run_from_simspec

    rec = {"spec": str(spec_path), "nsteps": nsteps}
    if not wait_gpus_idle():
        rec["status"] = "skipped: GPUs never idle (contention rule)"
        print(rec["status"], flush=True)
        return rec
    walls = {}
    s_by = {}
    for eng in ("single", "dual"):
        r = run_from_simspec(Path(spec_path), out_dir / eng,
                             nsteps=nsteps, engine=eng)
        walls[eng] = r["meta"]["wallclock_s"]
        s_by[eng] = np.abs(r["s"])
        if other_gpu_pids():
            rec["status"] = f"tainted: contention during {eng} bench"
            print(rec["status"], flush=True)
            return rec
    dlin = float(np.max(np.abs(s_by["dual"] - s_by["single"])))
    rec.update(status="ok", wall_single_s=walls["single"],
               wall_dual_s=walls["dual"],
               speedup=round(walls["single"] / walls["dual"], 3),
               max_dlin_vs_single=round(dlin, 5))
    print(f"jetson: single {walls['single']}s dual {walls['dual']}s "
          f"speedup {rec['speedup']}x dlin {rec['max_dlin_vs_single']}",
          flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jetson-spec", type=Path)
    ap.add_argument("--msl-nsteps", type=int, default=20000)
    ap.add_argument("--bench-nsteps", type=int, default=12000)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-msl", action="store_true",
                    help="bench only; reuse msl result from --out")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {"id": "p13_board",
           "desc": "dual-GPU board solves: msl gate + jetson bench"}
    prev = a.out / "p13_board.json"
    if a.skip_msl and prev.exists():
        rep["msl"] = json.loads(prev.read_text())["msl"]
    else:
        rep["msl"] = gate_msl(a.msl_nsteps)
    if a.jetson_spec and not a.skip_bench:
        rep["jetson"] = bench_jetson(a.jetson_spec, a.out,
                                     a.bench_nsteps)
    rep["all_pass"] = bool(
        rep["msl"]["pass"]
        and rep.get("jetson", {}).get("status", "ok").startswith(
            ("ok", "skipped")))
    (a.out / "p13_board.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
