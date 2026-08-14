# SPDX-License-Identifier: Apache-2.0
"""p40 K5 GPU driver (runs on the DEV box; solves on binyu@server).

The server hard-reboots under sustained GPU load (re-confirmed
2026-08-13, ~3 min into a dense fill), so this driver never asks it
for more than ONE point per ssh invocation:

  for each pending (mesh, freq) point:
    timeout ssh server p40_point_solve.py ... (short GPU burst)
    rsync the .npz back - the DEV copy is canonical
  on ssh death: poll until the box returns, count the crash;
  after MAX_CRASHES stop honestly (status CRASH_LIMIT) instead of
  crash-looping the machine.

Resume = re-run this driver: completed local .npz are skipped.
Order: dx50 dense first (fast, proves the cycle), then the
dx 0.025 product mesh on the spectral path. Ends by invoking the
assembler + receipt builder, leaving only the git commit.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KA = ROOT / "out" / "bridge3090_ka"
PTS = KA / "points"
RDIR = "~/fieldforge-p40"
MAX_CRASHES = 3
FS = np.linspace(0.2e9, 50e9, 64)

_ap = argparse.ArgumentParser()
_ap.add_argument("--host", default="binyu@server")
_ap.add_argument("--py",
                 default="/home/binyu/llm-env/bin/python3")
_ap.add_argument("--solver", default="dense-cpu")
_ap.add_argument("--reverse", action="store_true",
                 help="iterate points high-f first (second worker "
                      "meets the forward one in the middle; "
                      "existing .npz always skip)")
_ap.add_argument("--tag", default="gpu",
                 help="status file suffix")
ARGS = _ap.parse_args()
SERVER = ARGS.host
PY = ARGS.py
STATUS = KA / f"k5_{ARGS.tag}.status"


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with STATUS.open("a") as fh:
        fh.write(line + "\n")


def sh(cmd, timeout):
    return subprocess.run(cmd, shell=True, capture_output=True,
                          text=True, timeout=timeout + 30)


def server_up():
    try:
        r = sh(f"timeout 12 ssh -o ConnectTimeout=8 {SERVER} "
               f"echo UP", 15)
        return "UP" in r.stdout
    except Exception:                            # noqa: BLE001
        return False


def wait_server(max_s=1800):
    t0 = time.time()
    while time.time() - t0 < max_s:
        if server_up():
            return True
        time.sleep(60)
    return False


def main():
    PTS.mkdir(parents=True, exist_ok=True)
    r = sh(f"timeout 30 ssh {SERVER} 'ls "
           f"{RDIR}/out/bridge3090_ka/.bridge_cache/'", 40)
    caches = r.stdout.split()
    cache_prod = next(c for c in caches
                      if c.startswith("nvl_l0l0_pair_ka-"))
    cache_dx50 = next(c for c in caches
                      if c.startswith("nvl_l0l0_pair_ka_dx50-"))
    log(f"caches: prod={cache_prod} dx50={cache_dx50}")
    # SERVER GPU CONVICTED 2026-08-13: four hard reboots (boots
    # 19:22 / 19:58 / 20:49 / 20:55), every one during a c128 GPU
    # fill - uncapped, 150 W-capped, and with the host thread-
    # capped. Capped c64 GEMM ran 45 min stable, so the trip is
    # specific to the FP64 fill's load profile. No further GPU
    # attempts on this box; the EPYC (stable throughout) solves
    # the points instead.
    jobs = [("dx50", ARGS.solver, cache_dx50, 400),
            ("prod", ARGS.solver, cache_prod, 900)]
    if ARGS.reverse:
        jobs = jobs[::-1]
    crashes = 0
    for tag, solver, cache, tmo in jobs:
        order = list(enumerate(FS))
        if ARGS.reverse:
            order = order[::-1]
        for i, f in order:
            out = PTS / f"{tag}_{i:03d}.npz"
            if out.exists():
                continue
            rname = f"out/points/{tag}_{i:03d}.npz"
            cmd = (f"timeout {tmo} ssh -o ConnectTimeout=10 "
                   f"-o ServerAliveInterval=15 "
                   f"-o ServerAliveCountMax=4 {SERVER} "
                   # 150 W cap EVERY point: a reboot resets it,
                   # and uncapped = crash in <3 min (convicted x2)
                   f"'sudo -n nvidia-smi -pm 1 >/dev/null 2>&1; "
                   f"sudo -n nvidia-smi -pl 150 >/dev/null 2>&1; "
                   f"cd {RDIR} && OMP_NUM_THREADS=64 "
                   f"OPENBLAS_NUM_THREADS=64 "
                   f"CUDA_VISIBLE_DEVICES=0 "
                   f"{PY} validation/p40_point_solve.py "
                   f"--cache out/bridge3090_ka/.bridge_cache/"
                   f"{cache} --f-hz {f:.6e} --solver {solver} "
                   f"--out {rname} && sync'")
            t0 = time.time()
            try:
                res = sh(cmd, tmo)
            except subprocess.TimeoutExpired:
                res = None
            ok = res is not None and "POINT_OK" in res.stdout
            if ok:
                pull = sh(f"timeout 60 rsync -a {SERVER}:"
                          f"{RDIR}/{rname} {out}", 90)
                if pull.returncode == 0 and out.exists():
                    log(f"{tag} {i:03d} {f / 1e9:7.3f} GHz ok "
                        f"{time.time() - t0:6.1f}s "
                        f"{res.stdout.strip().splitlines()[-1]}")
                    continue
                log(f"{tag} {i:03d} PULL FAILED: {pull.stderr[-200:]}")
            if not server_up():
                crashes += 1
                log(f"SERVER DOWN after {tag} {i:03d} "
                    f"(crash #{crashes})")
                if crashes > MAX_CRASHES:
                    log("CRASH_LIMIT reached - stopping honestly")
                    return 2
                if not wait_server():
                    log("server did not return in 30 min - abort")
                    return 3
                log("server back - restarting scan (done points "
                    "skip; the crashed point retries)")
                return main()
            else:
                err = (res.stdout + res.stderr)[-400:] if res \
                    else "timeout"
                log(f"{tag} {i:03d} SOLVER ERROR (box up): {err}")
                log("SOLVER_ERROR - read the log before retrying")
                return 4
    log("all points solved - assembling")
    for script in ("p40_assemble.py", "gen_p40_product.py"):
        r = subprocess.run([sys.executable,
                            str(ROOT / "validation" / script)],
                           capture_output=True, text=True)
        log(f"{script} rc={r.returncode} "
            f"{r.stdout.strip().splitlines()[-1] if r.stdout else ''}")
        if r.returncode != 0:
            log(f"ASSEMBLE_FAIL {script}: {r.stderr[-400:]}")
            return 5
    log("K5_GPU_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
