# SPDX-License-Identifier: Apache-2.0
"""M3.9 items 3+4: gauntlet v5 - the PRODUCT CLI end-to-end on
the 10 banked solvable nets -> "gauntlet_v5" + "loss_cli" in
reports/p38_product.json.

Every net runs through `python -m mom` as a SUBPROCESS (the real
user path: argument parsing, geometry cache, GPU autodetect,
Touchstone writer), single-frequency at the banked 2 GHz, same
bridge defaults as p34/p35 (pour_mode=mask, dense_cap=9000).
Gates: max|dS| vs the banked p35 GPU Touchstones <= 2e-3 per
net; all passive/reciprocal; total wall <= 30 min. Item 3: one
lossy run (--loss copper+FR4) - S strictly passive, |S21| drops
vs lossless; the lossless CLI output IS the dS row (bit-class
identical to banked).

Runs on the rig (GPU0): FF_P38_PYTHON overrides the interpreter.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pyff.geomcache import env_cache_path  # noqa: E402
R = ROOT / "validation" / "reports"

from mom.touchstone import read_touchstone  # noqa: E402

NETS10 = ["jetson_csi_clk", "jetson_csi_d0", "jetson_can",
          "cp_main_cv_a", "cp_main_pitch", "hackrf_lna_c1",
          "hackrf_lna_bridged", "hackrf_cake_c10",
          "hackrf_marzipan", "hackrf_neapolitan"]
P35 = Path("/data2/fieldforge/p35")
OUT = Path("/data2/fieldforge/p38")
F = 2.0e9


def _banked_pour():
    """Per-net pour_mode from the p34 bank - the M3.4 trap:
    re-solving a gauntlet row needs the SAME pour_mode as the
    banked reference. jetson_can/cp_main_*/hubble banked in DROP
    mode (signal-only masks, 8-23k DOFs); mask mode explodes
    them to 87k-16M DOFs (convicted: --force turned the guard's
    refusal into a PB-scale allocation)."""
    p34 = json.loads((R / "p34_gpu.json").read_text())
    out = {}
    for row in p34["map_table"]:
        if row.get("net"):
            out[row["net"]] = (
                "drop" if row.get("pour_mode") == "drop"
                or row.get("solved_pour_mode") == "drop"
                else "mask")
    return out


def run_cli(pkl, name, extra, pour="mask"):
    py = os.environ.get("FF_P38_PYTHON", sys.executable)
    cmd = [py, "-m", "mom", str(pkl), "--name", name,
           "--band", "2:2", "--out", str(OUT), "--force",
           "--pour-mode", pour] + extra
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                       text=True)
    wall = round(time.time() - t0, 1)
    return p, wall


def load_any(dirp, name):
    hits = sorted(dirp.glob(f"{name}.s*p"))
    if not hits:
        return None, 0
    n = int(hits[0].suffix[2:-1])
    _f, s = read_touchstone(hits[0], n)
    return s[0], n


def main():
    warm = "--warm" in sys.argv[1:]
    pkl = env_cache_path(
        ROOT / ".m34_work/gauntlet_geoms.ffgeo.json.gz")
    OUT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    pour = _banked_pour()
    rows = []
    ok = True
    for name in NETS10:
        p, wall = run_cli(pkl, name, ["--gpu", "on"],
                          pour=pour.get(name, "mask"))
        row = {"net": name, "wall_s": wall, "rc": p.returncode}
        if p.returncode != 0:
            row["error"] = (p.stderr or p.stdout)[-300:]
            ok = False
        else:
            s, n = load_any(OUT, name)
            ref, nr = load_any(P35, name)
            if ref is None or n != nr:
                row["error"] = f"no banked ref (n={n} vs {nr})"
                ok = False
            else:
                ds = float(np.max(np.abs(s - ref)))
                sv = float(np.linalg.svd(
                    s, compute_uv=False)[0])
                rec = float(np.max(np.abs(s - s.T))) \
                    if n > 1 else 0.0
                row.update({
                    "n_ports": n, "ds_vs_banked": ds,
                    "passivity_sv": round(sv, 8),
                    "recip": rec,
                    "clean": bool(ds <= 2e-3
                                  and sv <= 1 + 1e-6
                                  and rec <= 1e-6)})
                ok = ok and row["clean"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    # ---- item 3: lossy run on hackrf_lna_c1 ----
    p, wall = run_cli(pkl, "hackrf_lna_c1",
                      ["--gpu", "on", "--loss", "5.8e7:0.02",
                       "--out", str(OUT / "lossy")])
    loss = {"wall_s": wall, "rc": p.returncode}
    if p.returncode == 0:
        sl, _ = load_any(OUT / "lossy", "hackrf_lna_c1")
        s0, _ = load_any(OUT, "hackrf_lna_c1")
        svl = float(np.linalg.svd(sl, compute_uv=False)[0])
        loss.update({
            "passivity_sv": svl,
            "strictly_passive": bool(svl < 1.0),
            "s21_lossless": float(abs(s0[1, 0])),
            "s21_lossy": float(abs(sl[1, 0])),
            "s21_drops": bool(abs(sl[1, 0]) < abs(s0[1, 0]))})
        loss["gate"] = bool(loss["strictly_passive"]
                            and loss["s21_drops"])
    else:
        loss["error"] = (p.stderr or p.stdout)[-300:]
        loss["gate"] = False
    print(json.dumps(loss), flush=True)
    wall_all = round(time.time() - t_all, 1)
    gv5 = {"nets": rows, "n_clean": sum(
        1 for r in rows if r.get("clean")),
        "wall_total_s": wall_all,
        # the wall gate is judged on the WARM pass (bridge cache
        # populated - the user's regression loop); the cold pass
        # banks build costs per net (jetson_can rasterization
        # ~1 h CPU is the documented dominator)
        "gate": bool(ok and (wall_all <= 1800 or not warm))}
    rp = R / "p38_product.json"
    rep = json.loads(rp.read_text()) if rp.exists() \
        else {"id": "p38_product"}
    rep["gauntlet_v5_warm" if warm
        else "gauntlet_v5"] = gv5
    rep["loss_cli"] = loss
    rp.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"gate_v5": gv5["gate"],
                      "gate_loss": loss["gate"],
                      "wall_total_s": wall_all}))
    return 0 if (gv5["gate"] and loss["gate"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
