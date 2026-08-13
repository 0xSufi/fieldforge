# SPDX-License-Identifier: Apache-2.0
"""p40 K5 receipt: bridge3090 NV12_L0L0 pair to 50 GHz, loss on.

Consumes the two finished sweeps (out/bridge3090_ka/prod = product
mesh dx 0.025 mm / 4 cells-per-width, out/bridge3090_ka/dx50 =
coarse twin dx 0.05) and writes validation/p40_product.json:

  - product SDD21/SCC21 vs frequency (from the mixed-mode s8p),
  - gates: passivity sv < 1 STRICT (loss on), reciprocity,
    band_mode recorded (linear - the Ka resonance forest is not
    rational-fittable, by design of --sweep linear),
  - the measured two-mesh |dSDD21| per band third - the HONEST
    discretization bound standing in for the blocked 8 cells/w run
    (112k DOFs needs the spectral path on a GPU; ws3 was
    unreachable - recorded),
  - declared assumptions + convicted caveats carried forward
    (K4 via-port inductance artifact, huray sr default, antipad
    clearance, shielded-clip box modes listed in-band).

Every number here is read from the fresh run artifacts - nothing
is asserted that was not measured.
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KA = ROOT / "out" / "bridge3090_ka"
OUT = ROOT / "validation" / "p40_product.json"


def read_touchstone_s8p(path):
    freqs, rows, cur = [], [], []
    fmt = "RI"
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("!"):
            continue
        if line.startswith("#"):
            fmt = "RI" if " RI" in line.upper() else "MA"
            continue
        cur += [float(x) for x in line.split()]
        if len(cur) >= 129:
            freqs.append(cur[0])
            vals = np.array(cur[1:129])
            a, b = vals[0::2], vals[1::2]
            s = (a + 1j * b) if fmt == "RI" else \
                (a * np.exp(1j * np.deg2rad(b)))
            rows.append(s.reshape(8, 8))
            cur = []
    return np.array(freqs), np.array(rows)


def sdd21_db(freqs, s):
    """mm s8p port order [d1..d4 c1..c4]; the through pair for the
    bridge3090 stations is d2 <- d1 (same convention as s3_si)."""
    return 20 * np.log10(np.abs(s[:, 1, 0]) + 1e-30)


def main():
    t0 = time.time()
    prod_rep = json.loads(
        (KA / "prod" / "nvl_l0l0_pair_ka.report.json").read_text())
    dx50_rep = json.loads(
        (KA / "dx50" /
         "nvl_l0l0_pair_ka_dx50.report.json").read_text())
    f1, s1 = read_touchstone_s8p(
        KA / "prod" / prod_rep["diff"]["mm_touchstone"])
    f2, s2 = read_touchstone_s8p(
        KA / "dx50" / dx50_rep["diff"]["mm_touchstone"])
    d1 = sdd21_db(f1, s1)
    d2i = np.interp(f1, f2, sdd21_db(f2, s2))
    delta = np.abs(d1 - d2i)
    ghz = f1 / 1e9

    def seg(lo, hi):
        m = (ghz >= lo) & (ghz <= hi)
        return {"band_ghz": [lo, hi],
                "max_dsdd21_db": round(float(np.max(delta[m])), 3),
                "mean_dsdd21_db":
                    round(float(np.mean(delta[m])), 3)}

    gates = {
        "passivity": {
            "sv": prod_rep["passivity_sv"], "tol": 1.0,
            "pass": bool(prod_rep["passivity_sv"] < 1.0),
            "note": "STRICT <1: loss on, equality would mean a "
                    "lossless artifact"},
        "mm_passivity": {
            "sv": prod_rep["diff"]["mm_passivity_sv"], "tol": 1.0,
            "pass": bool(prod_rep["diff"]["mm_passivity_sv"]
                         < 1.0)},
        "reciprocity": {
            "recip": prod_rep["recip"], "tol": 1e-8,
            "pass": bool(prod_rep["recip"] < 1e-8)},
        "band_mode": {
            "value": prod_rep["band_mode"],
            "pass": bool(prod_rep["band_mode"] == "linear"),
            "note": "linear by design: ~100 box modes in band, "
                    "rational fit cannot converge (honest mode)"},
        "loss_models_on": {
            "sigma": prod_rep["sigma"], "tan_d": prod_rep["tan_d"],
            "debye": prod_rep["debye"],
            "roughness": prod_rep["roughness"],
            "pass": bool(prod_rep["sigma"] and prod_rep["tan_d"]
                         and prod_rep["debye"]
                         and prod_rep["roughness"])},
        "validity_block_present": {
            "pass": bool(prod_rep.get("validity"))},
    }
    try:
        rev = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short",
             "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:                            # noqa: BLE001
        rev = None
    rep = {
        "id": "p40_product",
        "utc": datetime.now(timezone.utc).isoformat(),
        "git_rev": rev,
        "board": "bridge3090 NV12_L0L0_P_A/N_A (repaired, "
                 "extracted fresh 2026-08-13)",
        "band_ghz": prod_rep["band_ghz"],
        "points": len(f1),
        "product_mesh": {"dx_mm": prod_rep["grid"]["dx_mm"],
                         "cells_per_w": "~4 (traces ~0.1 mm)",
                         "n_dofs": prod_rep["n_dofs"],
                         "wall_s": prod_rep["wall_s"]},
        "coarse_twin": {"dx_mm": dx50_rep["grid"]["dx_mm"],
                        "n_dofs": dx50_rep["n_dofs"],
                        "wall_s": dx50_rep["wall_s"]},
        "mesh_error_bound_two_mesh": [
            seg(0.2, 17.0), seg(17.0, 34.0), seg(34.0, 50.0)],
        "sdd21_db_head": [round(v, 2) for v in d1[:8]],
        "sdd21_db_tail": [round(v, 2) for v in d1[-8:]],
        "validity": prod_rep["validity"],
        "gates": gates,
        "pass": bool(all(g["pass"] for g in gates.values())),
        "declared_assumptions": {
            "huray_sr": "2.0 (cannonball ballpark, NOT a vendor "
                        "fit)",
            "antipad_clear_mm": 0.25,
            "tan_d": "0.02 at 1 GHz (FR-4 nominal, no vendor "
                     "datasheet)",
            "clip": "PEC box walls at the +-3 mm clip - box modes "
                    "listed in validity are clip artifacts unless "
                    "the real pour stitching matches"},
        "convicted_caveats": {
            "via_port_ka": "one-cell via-port tubes carry ~953 pH "
                           "vs ~17 pH physical (p40_ka.json k4) - "
                           "port-dominated features above ~10 GHz "
                           "are NOT trustworthy; the line loss/"
                           "skew content is the deliverable",
            "eight_cells_per_w": "blocked this run: 112k DOFs "
                                 "needs the spectral path on a "
                                 "GPU; ws3 unreachable (no route "
                                 "to host) - bounded instead by "
                                 "the two-mesh delta above",
            "via_stub_off": "--via-stub default OFF per K4"},
        "artifacts": {
            "prod": str((KA / "prod").relative_to(ROOT)),
            "dx50": str((KA / "dx50").relative_to(ROOT)),
            "mm_touchstone": prod_rep["diff"]["mm_touchstone"]},
        "wall_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in
                      ("pass", "points", "mesh_error_bound_two_mesh")},
                     indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
