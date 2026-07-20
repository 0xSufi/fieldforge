# SPDX-License-Identifier: Apache-2.0
"""Generate validation/reports/p12_ports.{json,png} — GPU ports + DFT gates.

Runs the P1.2 item-4 acceptance instruments end to end on the LOCAL node:
  1. GPU end-fed microstrip coupon -> S -> Z0 vs Hammerstad-Jensen (2% gate)
  2. GPU end-fed stripline coupon  -> S -> Z0 vs Cohn/Wheeler-thick (2% gate)
  3. Lossless passivity: per-coupon power-sum medians (0.97..1.03 gate)
  4. openEMS on the SAME microstrip coupon geometry and byte-identical mesh
     lines -> |dS21| vs the GPU result, 1-3 GHz (0.5 dB gate)

Usage: python3 validation/gen_p12_ports.py [--threads 6] [--skip-openems]
Merges per-node entries so dev-box and server runs accumulate.
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pyff"))
sys.path.insert(0, str(REPO / "tests"))

OUT = REPO / "validation" / "reports"
REPORT = OUT / "p12_ports.json"
BAND = (1e9, 3e9)


def gpu_name():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader"], capture_output=True,
            text=True).stdout.strip().splitlines()[0]
    except Exception:
        return "no-gpu"


def band_median(freq, y):
    m = (freq >= BAND[0]) & (freq <= BAND[1])
    return float(np.median(y[m]))


def s21_db(freq, s):
    return 20 * np.log10(np.abs(s[:, 1, 0]) + 1e-15)


def run_gpu_coupons():
    from test_cuda_ports import (_z0_from_s, endfed_microstrip,
                                 endfed_stripline)

    from pyff.analytic import microstrip_z0, stripline_z0_thick
    from pyff.ffdtd_solver import s_matrix

    subprocess.run(["cmake", "--build", str(REPO / "core" / "build"), "-j"],
                   check=True, capture_output=True)

    msl_solver = endfed_microstrip()
    msl = [msl_solver.solve(excite=1, nsteps=40000),
           msl_solver.solve(excite=2, nsteps=40000)]
    f_msl, s_msl = s_matrix(msl)

    spl_solver, w_over_b, t_over_b = endfed_stripline()
    nsteps = int(3e-9 / spl_solver.t.dt_seconds)
    spl = [spl_solver.solve(excite=1, nsteps=nsteps),
           spl_solver.solve(excite=2, nsteps=nsteps)]
    f_spl, s_spl = s_matrix(spl)

    def psum(freq, s):
        return band_median(freq,
                           np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2)

    res = {
        "microstrip": {
            "z0_gpu": _z0_from_s(f_msl, s_msl),
            "z0_ref_hammerstad_jensen": microstrip_z0(3.0 / 1.6, 4.3),
            "power_sum_median": psum(f_msl, s_msl),
            "cells": int(np.prod([len(msl_solver.lx), len(msl_solver.ly),
                                  len(msl_solver.lz)])),
            "nsteps": 40000,
        },
        "stripline": {
            "z0_gpu": _z0_from_s(f_spl, s_spl),
            "z0_ref_wheeler_thick": stripline_z0_thick(w_over_b, t_over_b,
                                                       4.3),
            "w_over_b": w_over_b,
            "t_over_b": t_over_b,
            "power_sum_median": psum(f_spl, s_spl),
            "nsteps": nsteps,
        },
    }
    for k, ref in (("microstrip", "z0_ref_hammerstad_jensen"),
                   ("stripline", "z0_ref_wheeler_thick")):
        e = res[k]
        e["z0_err_pct"] = 100 * (e["z0_gpu"] - e[ref]) / e[ref]
        e["pass_2pct"] = bool(abs(e["z0_err_pct"]) < 2.0)
        e["pass_power"] = bool(0.97 < e["power_sum_median"] < 1.03)
    return res, (f_msl, s_msl), msl_solver


def run_openems_crosscheck(msl_solver, f_gpu, s_gpu, threads):
    """openEMS on the identical coupon geometry + identical mesh lines."""
    from test_cuda_ports import endfed_microstrip  # noqa: F401 (same coupon)

    from pyff.board_sim import BoardPort, _msl_port
    from pyff.openems import run_openems
    from pyff.simspec import SimSpec
    from pyff.touchstone import assemble_network

    L, w = 14.0, 3.0
    bports = [BoardPort(1, -L / 2, 0.0, "+x", "F.Cu", "B.Cu", w),
              BoardPort(2, L / 2, 0.0, "-x", "F.Cu", "B.Cu", w)]
    results = []
    work = OUT / "p12_ports_oems"
    for exc in (1, 2):
        spec = SimSpec(
            name=f"p12_msl_exc{exc}", geometry=msl_solver.geometry,
            grid_x=list(msl_solver.lx), grid_y=list(msl_solver.ly),
            grid_z=list(msl_solver.lz),
            ports=[_msl_port(p, msl_solver.geometry, excite=(p.number == exc))
                   for p in bports],
            fmax_hz=6e9)
        results.append(run_openems(spec, work / f"exc{exc}", threads=threads))
    net = assemble_network(results, name="p12_msl")
    f_o = net.f
    s_o = net.s
    db_o = s21_db(f_o, s_o)
    db_g = s21_db(f_gpu, s_gpu)
    m = (f_o >= BAND[0]) & (f_o <= BAND[1])
    db_g_i = np.interp(f_o[m], f_gpu, db_g)
    diff = np.abs(db_g_i - db_o[m])
    return {
        "median_abs_ds21_db": float(np.median(diff)),
        "p95_abs_ds21_db": float(np.percentile(diff, 95)),
        "pass_halfdb": bool(np.median(diff) < 0.5),
        "openems_s21_db_band_median": float(np.median(db_o[m])),
        "gpu_s21_db_band_median": float(np.median(db_g_i)),
        "threads": threads,
        "timesteps": [
            int(r.freq_hz.size and getattr(r, "timesteps", 0)) or None
            for r in results],
    }, (f_o, s_o)


def run_dielectric_loss():
    """Item-5 dielectric half: two-length attenuation vs constant-sigma
    reference at the measured eps_eff (mirrors TestDielectricLoss)."""
    from test_cuda_ports import _plane_sep_mm, endfed_microstrip

    TAND, ER = 0.1, 4.3
    runs = []
    for L in (14.0, 40.0):
        solver = endfed_microstrip(L=L, tand=TAND)
        r = solver.solve(excite=1, nsteps=40000)
        s21 = r["ports"][2]["b"] / r["ports"][1]["a"]
        runs.append((r["freq_hz"], s21, _plane_sep_mm(solver, L),
                     solver.loss_f0_hz))
    (f, sa, da, f0), (_, sb, db_, _) = runs
    band = (f >= BAND[0]) & (f <= BAND[1])
    dL = db_ - da
    alpha = (20 * np.log10(np.abs(sa[band]))
             - 20 * np.log10(np.abs(sb[band]))) / dL
    dphi = (np.unwrap(np.angle(sb)) - np.unwrap(np.angle(sa)))[band]
    c0_mm = 2.99792458e11
    ee = (-dphi / dL * c0_mm / (2 * np.pi * f[band])) ** 2
    aref = 8.686 * (np.pi * f0 / c0_mm) * ER * (ee - 1) \
        / (np.sqrt(ee) * (ER - 1)) * TAND
    ratio = float(np.median(alpha / aref))
    return {
        "tand": TAND,
        "alpha_meas_db_per_mm": float(np.median(alpha)),
        "alpha_ref_db_per_mm": float(np.median(aref)),
        "ratio": ratio,
        "eps_eff_trl_median": float(np.median(ee)),
        "pass_15pct": bool(abs(ratio - 1.0) < 0.15),
        "note": ("constant-sigma dielectric (kappa exact at f0=fmax/2); "
                 "reference evaluated at measured eps_eff; "
                 "two-length method, dL=%.3f mm" % dL),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--skip-openems", action="store_true")
    args = ap.parse_args()

    gates, (f_gpu, s_gpu), msl_solver = run_gpu_coupons()
    gates["dielectric_loss"] = run_dielectric_loss()
    curves = {"gpu": (f_gpu, s_gpu)}
    if not args.skip_openems:
        gates["gpu_vs_openems"], curves["openems"] = run_openems_crosscheck(
            msl_solver, f_gpu, s_gpu, args.threads)

    node = f"{gpu_name()} / {platform.node()}"
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {
        "id": "p12-ports",
        "title": "P1.2 GPU wave-sampling ports + on-the-fly DFT",
        "gate": ("microstrip+stripline Z0 within 2% of analytic; lossless "
                 "power sums 0.97-1.03; GPU-vs-openEMS median |dS21| "
                 "< 0.5 dB on byte-identical mesh lines (1-3 GHz)"),
        "topology": ("end-fed columns (trace terminates at port); exact "
                     "discrete Ampere loop, dual-spacing legs; "
                     "S = B A^-1 from N single-excitation runs"),
        "nodes": {},
    }
    gates["generated_utc"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    # per-section merge: --skip-openems keeps a stored crosscheck entry
    report["nodes"][node] = {**report["nodes"].get(node, {}), **gates}
    REPORT.write_text(json.dumps(report, indent=1) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, (f, s) in curves.items():
        axes[0].plot(f / 1e9, s21_db(f, s), label=f"S21 {label}")
        axes[0].plot(f / 1e9, 20 * np.log10(np.abs(s[:, 0, 0]) + 1e-15),
                     "--", alpha=0.6, label=f"S11 {label}")
    axes[0].set(xlabel="GHz", ylabel="dB", title="canonical microstrip",
                xlim=(0.2, 6), ylim=(-60, 3))
    axes[0].legend(fontsize=7)
    names = ["microstrip", "stripline"]
    meas = [gates[n]["z0_gpu"] for n in names]
    refs = [gates["microstrip"]["z0_ref_hammerstad_jensen"],
            gates["stripline"]["z0_ref_wheeler_thick"]]
    x = np.arange(2)
    axes[1].bar(x - 0.17, meas, 0.34, label="GPU measured")
    axes[1].bar(x + 0.17, refs, 0.34, label="analytic")
    axes[1].set_xticks(x, names)
    axes[1].set(ylabel="Z0 (ohm)", title="Z0 gates (2%)")
    for i, n in enumerate(names):
        axes[1].text(i, meas[i] + 0.5, f"{gates[n]['z0_err_pct']:+.2f}%",
                     ha="center", fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"p12 ports — {node}", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "p12_ports.png", dpi=110)
    print(json.dumps({k: v for k, v in gates.items()
                      if k != "generated_utc"}, indent=1))


if __name__ == "__main__":
    main()
