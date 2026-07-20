# SPDX-License-Identifier: Apache-2.0
"""P1.1 cross-check: ffdtd (CUDA) vs openEMS on the identical graded grid.

Shared structure: a sealed PEC cavity meshed with pyff.mesh graded lines
(smoothness <= 1.5). Both solvers get the same lines, a point Ez soft
source, and a point Ez probe. Resonance peak frequencies are the gate
(waveform-independent); envelope agreement is documented.

Regenerate:  python validation/report_ffdtd_crosscheck.py
Gate: every matched peak within 0.5%.
"""
import ctypes
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "pyff"))
sys.path.insert(0, str(REPO / "tests"))
REPORTS = REPO / "validation" / "reports"

C0_MM = 299_792_458_000.0
GATE_PCT = 0.5


def shared_lines():
    from pyff.mesh import smooth_mesh_lines

    lx = smooth_mesh_lines([0.0, 0.37, 13.2, 20.0], max_res=1.0)
    ly = smooth_mesh_lines([0.0, 5.05, 16.0], max_res=0.9)
    lz = smooth_mesh_lines([0.0, 1.3, 12.0], max_res=1.1)
    return lx, ly, lz


def run_ffdtd(lx, ly, lz, steps=60000):
    from test_cuda_3d import FF3D, gaussian_derivative, _graded_sim

    lib = ctypes.CDLL(str(REPO / "core" / "build" / "libffdtd.so"))
    for fn, res in (("ff_yee3d_create", ctypes.c_int),
                    ("ff_yee3d_set_dt", ctypes.c_int),
                    ("ff_yee3d_set_graded", ctypes.c_int),
                    ("ff_yee3d_run_probe", ctypes.c_int),
                    ("ff_yee3d_read", ctypes.c_int),
                    ("ff_cuda_device_count", ctypes.c_int)):
        getattr(lib, fn).restype = res
    if lib.ff_cuda_device_count() < 1:
        raise RuntimeError("no CUDA device")

    sim, t = _graded_sim(lib, lx, ly, lz)
    src_i = int(np.argmin(np.abs(lx - 4.0)))
    src_j = int(np.argmin(np.abs(ly - 5.0)))
    src_k = int(np.argmin(np.abs(lz - 3.0)))
    prb_i = int(np.argmin(np.abs(lx - 15.0)))
    prb_j = int(np.argmin(np.abs(ly - 12.0)))
    prb_k = int(np.argmin(np.abs(lz - 9.0)))
    src = gaussian_derivative(steps, 400, 30)
    out = sim.run_probe(steps, (FF3D.EZ, src_i, src_j, src_k, src),
                        (FF3D.EZ, prb_i, prb_j, prb_k))
    sim.close()
    dt_s = t.dt_seconds
    return np.asarray(out, dtype=float), dt_s


def run_openems(lx, ly, lz, workdir: Path, nsteps=60000):
    job = {
        "lines_x_mm": list(map(float, lx)),
        "lines_y_mm": list(map(float, ly)),
        "lines_z_mm": list(map(float, lz)),
        "src_mm": [4.0, 5.0, 3.0],
        "probe_mm": [15.0, 12.0, 9.0],
        "f0_hz": 15e9, "fc_hz": 13e9,
        "nsteps": nsteps,
    }
    jp = workdir / "job.json"
    jp.write_text(json.dumps(job))
    env = dict(os.environ)
    lib = str(Path.home() / "opt" / "openEMS" / "lib")
    env["LD_LIBRARY_PATH"] = lib + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = str(REPO / "pyff") + ":" + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-m", "pyff.solvers.openems_probe_runner",
                    str(jp), str(workdir)], env=env, check=True,
                   capture_output=True, text=True, timeout=3600)
    data = np.loadtxt(workdir / "probe.csv", delimiter=",", skiprows=1)
    t, v = data[:, 0], data[:, 1]
    return v, float(np.median(np.diff(t)))


def peaks_hz(sig, dt_s, fmax_hz):
    n = len(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(n, d=dt_s)
    m = (freqs <= fmax_hz) & (freqs > 1e9)
    spec, freqs = spec[m], freqs[m]
    floor = np.max(spec) * 0.04
    out = []
    for i in range(2, len(spec) - 2):
        if spec[i] > floor and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1] \
                and spec[i] > spec[i - 2] and spec[i] > spec[i + 2]:
            y0, y1, y2 = np.log(spec[i - 1: i + 2])
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            out.append(freqs[i] + d * (freqs[1] - freqs[0]))
    return np.array(out), (freqs, spec)


def main() -> int:
    lx, ly, lz = shared_lines()
    ff_sig, ff_dt = run_ffdtd(lx, ly, lz)
    with TemporaryDirectory(prefix="ffxc-") as td:
        oe_sig, oe_dt = run_openems(lx, ly, lz, Path(td))

    fmax = 20e9
    ff_pk, (ff_f, ff_s) = peaks_hz(ff_sig[800:], ff_dt, fmax)
    oe_pk, (oe_f, oe_s) = peaks_hz(oe_sig[800:], oe_dt, fmax)

    matches = []
    for p in ff_pk:
        if len(oe_pk):
            q = oe_pk[np.argmin(np.abs(oe_pk - p))]
            matches.append({"ffdtd_ghz": p / 1e9, "openems_ghz": q / 1e9,
                            "delta_pct": 100 * abs(p - q) / p})
    worst = max(m["delta_pct"] for m in matches)
    ok = worst < GATE_PCT and len(matches) >= 3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.plot(np.arange(len(oe_sig)) * oe_dt * 1e9, oe_sig / np.max(np.abs(oe_sig)),
             label="openEMS", lw=0.7)
    ax1.plot(np.arange(len(ff_sig)) * ff_dt * 1e9, ff_sig / np.max(np.abs(ff_sig)),
             "--", label="ffdtd (CUDA)", lw=0.7)
    ax1.set_xlim(0, 4)
    ax1.set_xlabel("t (ns)")
    ax1.set_title("probe Ez (normalized; different excitation waveforms)")
    ax1.legend(fontsize=8)
    ax2.semilogy(oe_f / 1e9, oe_s / np.max(oe_s), label="openEMS")
    ax2.semilogy(ff_f / 1e9, ff_s / np.max(ff_s), "--", label="ffdtd")
    for m in matches:
        ax2.axvline(m["ffdtd_ghz"], color="gray", alpha=0.2)
    ax2.set_xlabel("f (GHz)")
    ax2.set_title(f"resonance spectra - worst peak delta {worst:.3f}% "
                  f"({'PASS' if ok else 'FAIL'} @ {GATE_PCT}%)")
    ax2.legend(fontsize=8)
    for a in (ax1, ax2):
        a.grid(alpha=0.3)
    fig.suptitle("P1.1: ffdtd vs openEMS, identical graded mesh (PEC cavity)")
    fig.tight_layout()
    png = REPORTS / "p11_crosscheck.png"
    fig.savefig(png, dpi=140)

    report = {
        "report": "p11_crosscheck",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "structure": "20x16x12 mm PEC cavity, pyff.mesh graded lines "
                     f"({len(lx)}x{len(ly)}x{len(lz)})",
        "nodes": "ffdtd on dev-box P5000; openEMS 4t dev box",
        "gate_pct": GATE_PCT,
        "matches": matches,
        "worst_delta_pct": worst,
        "pass": bool(ok),
        "plot": png.name,
    }
    (REPORTS / "p11_crosscheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"matches": len(matches), "worst_delta_pct": worst,
                      "pass": ok}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
