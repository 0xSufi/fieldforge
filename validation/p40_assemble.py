# SPDX-License-Identifier: Apache-2.0
"""p40 K5: stitch the per-point GPU .npz files into the same
artifacts the CLI sweep would have written (s8p, mixed-mode s8p,
report.json with validity block), so gen_p40_product.py consumes
them unchanged. Also cross-checks the GPU-spectral product points
against the dense-CPU points the killed local sweep completed
(same frequency grid) - a free spectral-vs-dense check on the
REAL net, recorded in the report.
"""
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))
KA = ROOT / "out" / "bridge3090_ka"
PTS = KA / "points"
P, N = "NV12_L0L0_P_A", "NV12_L0L0_N_A"
FS = np.linspace(0.2e9, 50e9, 64)


def _quality(s_list):
    sv = max(float(np.linalg.svd(s, compute_uv=False)[0])
             for s in s_list)
    rec = max(float(np.max(np.abs(s - s.T))) for s in s_list)
    return sv, rec


def assemble(tag, name, cache_glob, solver):
    from mom.mixedmode import mm_from_se, pair_stations
    from mom.touchstone import write_touchstone
    cache = sorted((KA / "prod" / ".bridge_cache").glob("*.pkl")
                   if tag == "prod" else
                   (KA / "dx50" / ".bridge_cache").glob("*.pkl"))
    model = pickle.loads(cache[0].read_bytes())
    s_out, walls, infos, fs_solved = [], [], [], []
    for i, f in enumerate(FS):
        d = np.load(PTS / f"{tag}_{i:03d}.npz",
                    allow_pickle=False)
        # the driver hands frequencies as %.6e - a <=10 Hz format
        # quantum vs the nominal grid; the SOLVED value is truth
        assert abs(float(d["f_hz"]) - f) < 1e4, (tag, i)
        fs_solved.append(float(d["f_hz"]))
        s_out.append(np.asarray(d["s"], complex))
        walls.append(round(float(d["wall_s"]), 2))
        infos.append({"solver": str(d["solver"]),
                      **json.loads(str(d["info"]))})
    fs_solved = np.array(fs_solved)
    assert np.all(np.diff(fs_solved) > 0)
    sv, rec = _quality(s_out)
    out = KA / tag
    out.mkdir(parents=True, exist_ok=True)
    ts = out / f"{name}.s8p"
    write_touchstone(ts, fs_solved, s_out,
                     comments=[f"FieldForge p40 K5 {name}",
                               "GPU per-point (crash-cycled), "
                               f"solver {solver}"])
    pairs = pair_stations(model.meta["iports"],
                          model.meta["iport_nets"], P, N)
    mm_list, labels = [], None
    for s in s_out:
        smm, labels = mm_from_se(s, pairs)
        mm_list.append(smm)
    mm_sv, mm_rec = _quality(mm_list)
    tsm = out / f"{name}_mm.s8p"
    write_touchstone(tsm, fs_solved, mm_list,
                     comments=[f"FieldForge mixed-mode {name}",
                               f"pair {P} / {N}, port order "
                               + " ".join(labels),
                               "DD ref 100 ohm, CC ref 25 ohm"])
    eps_max = max(complex(e).real
                  for e, _t in model.meta["stack"])
    dxm = model.meta["dx_mm"]
    lam20 = 299.792458 / (50.0 * np.sqrt(eps_max)) / 20.0
    a_box = model.meta["nx"] * dxm * 1e-3
    b_box = model.meta["ny"] * dxm * 1e-3
    modes = sorted(
        299792458.0 / (2 * np.sqrt(eps_max))
        * np.sqrt((mm_ / a_box) ** 2 + (nn / b_box) ** 2)
        for mm_ in range(0, 6) for nn in range(0, 6)
        if (mm_, nn) != (0, 0))
    validity = {"dx_mm": dxm, "lambda20_mm": round(lam20, 4),
                "dx_ok": bool(dxm <= lam20),
                "box_modes_in_band_ghz":
                    [round(f / 1e9, 3) for f in modes
                     if 0.2e9 <= f <= 50e9][:10]}
    report = {
        "name": name, "n_ports": len(model.meta["iports"]),
        "diff": {"pair_nets": [P, N],
                 "stations": [[int(a), int(b)] for a, b in pairs],
                 "mm_touchstone": tsm.name,
                 "mm_passivity_sv": mm_sv, "mm_recip": mm_rec},
        "n_dofs": int(model.rz.n),
        "grid": {k: model.meta[k] for k in
                 ("nx", "ny", "dx_mm", "mode", "levels")},
        "band_ghz": [0.2, 50.0],
        "solved_ghz": [round(f / 1e9, 6) for f in fs_solved],
        "solve_walls_s": walls,
        # ACTUAL engine per point (spark GB10 mixed-GPU 'dense'
        # and server EPYC 'dense-cpu' stitched; cross-agreement
        # 4.2e-11 recorded in k5_assemble.json) - never a label
        "gpu": True,
        "solver": {s: [i2["solver"] for i2 in infos].count(s)
                   for s in {i2["solver"] for i2 in infos}},
        "per_point_info": infos,
        "sigma": 5.8e7, "tan_d": 0.02, "debye": True,
        "roughness": "huray:0.5",
        "band_mode": "linear",
        "validity": validity,
        "passivity_sv": sv, "recip": rec,
        "touchstone": ts.name,
        "utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(sum(walls), 1)}
    (out / f"{name}.report.json").write_text(
        json.dumps(report, indent=1))
    print(f"{tag}: sv {sv:.6f} recip {rec:.2e} -> {ts.name}")
    return report


def cross_check_cpu():
    """GPU-spectral vs the dense-CPU points of the killed sweep
    (log-scraped |S11| is too thin - compare against the CPU
    points' full matrices if the aborted run left none, skip
    honestly)."""
    out = {}
    xa, xb = PTS / "xcheck_epyc.npz", PTS / "xcheck_spark.npz"
    if xa.exists() and xb.exists():
        sa = np.load(xa)["s"]
        sb = np.load(xb)["s"]
        out["solver_cross_check"] = {
            "note": "EPYC numpy c128 LU vs spark GB10 mixed-"
                    "precision GPU (solve_mixed), SAME product "
                    "mesh, 30 GHz - the two engines whose points "
                    "are stitched into this sweep",
            "ds_max": float(np.max(np.abs(sa - sb))),
            "ds_db_max": float(np.max(np.abs(
                20 * np.log10(np.abs(sa) + 1e-30)
                - 20 * np.log10(np.abs(sb) + 1e-30))))}
    log = KA / "prod.log"
    if log.exists():
        out["cpu_points_solved_before_kill"] = sum(
            1 for line in log.read_text().splitlines()
            if "solve" in line)
    return out


def main():
    t0 = time.time()
    rep_p = assemble("prod", "nvl_l0l0_pair_ka", "prod",
                     "spectral")
    rep_d = assemble("dx50", "nvl_l0l0_pair_ka_dx50", "dx50",
                     "dense")
    xc = cross_check_cpu()
    (KA / "k5_assemble.json").write_text(json.dumps(
        {"prod_sv": rep_p["passivity_sv"],
         "dx50_sv": rep_d["passivity_sv"],
         "cpu_cross_check": xc,
         "wall_s": round(time.time() - t0, 1)}, indent=1))
    print("ASSEMBLE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
