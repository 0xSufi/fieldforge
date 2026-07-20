# SPDX-License-Identifier: Apache-2.0
"""MSL conductor-loss validation scenario (P1.2 SIBC sub-item).

50-ohm microstrip (h = 0.6 mm, w = 1.2 mm, eps_r = 4.3 lossless,
35 um copper): alpha_c measured three ways -
  1. ffdtd: SIBC-sheet run minus PEC-control run (differencing removes
     radiation + numerical loss common to both),
  2. Wheeler incremental-inductance closed form (numeric recession),
  3. openEMS ConductingSheet twin (report-time cross-check).
"""

from __future__ import annotations

import numpy as np

from .analytic import microstrip_eps_eff, microstrip_z0
from .cpml import apply_cpml
from .ffdtd import FF3D
from .ffdtd_driver import grid_tables_from_lines
from .ffdtd_sibc import SibcGPU
from .sibc import ETA0, MU0, fit_sibc

C0 = 299_792_458_000.0  # mm/s
SCALE = 0.1             # mm/cell

H_CELLS, W_CELLS = 6, 12          # 0.6 mm substrate, 1.2 mm strip
EPS_R = 4.3
SIGMA = 5.8e7
K_GND, K_STRIP = 2, 8             # sheet planes
NX, NY, NZ = 1700, 120, 50
SRC_X, P1_X, P2_X = 150, 350, 1450


def wheeler_alpha_c(f_hz, w_mm=W_CELLS * SCALE, h_mm=H_CELLS * SCALE,
                    eps_r=EPS_R, sigma=SIGMA):
    """Closed-form conductor attenuation [Np/mm] via numeric Wheeler
    incremental inductance: recede strip edges (w -> w - d) and both
    horizontal current-carrying faces (h -> h + d), evaluate the vacuum
    Z0 shift. Sanity anchor: ~0.06 dB/cm at 10 GHz for this geometry."""
    f = np.asarray(f_hz, dtype=np.float64)
    rs = np.sqrt(np.pi * f * MU0 / sigma)          # ohm/sq
    z0 = microstrip_z0(w_mm / h_mm, eps_r)
    d = 1e-4 * h_mm
    z0v = microstrip_z0(w_mm / h_mm, 1.0)
    # every metal FACE recedes by d: strip edges w -> w-2d, both
    # horizontal gaps h -> h+2d (verified exact on the parallel-plate
    # limit alpha = Rs/(eta0 d))
    z0v_r = microstrip_z0((w_mm - 2 * d) / (h_mm + 2 * d), 1.0)
    dz_dn = (z0v_r - z0v) / (d * 1e-3)             # ohm/m of recession
    alpha_np_m = rs * dz_dn / (2.0 * z0 * ETA0)
    return alpha_np_m / 1000.0                     # Np/mm


def _msl_sim(lossy: bool):
    """Both runs use SIBC sheets so they are STRUCTURALLY IDENTICAL;
    the control uses sigma x1e6 (near-PEC, Rs/1000). A PEC-cell control
    additionally pins Ez and has different line parameters - its ripple
    pattern differs and differencing then swamps the ~0.1 dB conductor
    signal (measured: control-vs-sheet deltas of the wrong sign)."""
    lines = [np.arange(n, dtype=float) * SCALE for n in (NX, NY, NZ)]
    tab = grid_tables_from_lines(*lines)
    sim = FF3D(NX, NY, NZ)
    sim.set_dt(tab.dt_norm)

    yc = NY // 2
    y0, y1 = yc - W_CELLS // 2, yc + W_CELLS // 2
    mat = np.zeros((NZ, NY, NX), dtype=np.uint8)
    mat[K_GND + 1:K_STRIP, :, :] = 1               # substrate cells
    sim.set_materials(mat.ravel(),
                      np.array([1.0, EPS_R], dtype=np.float32))
    apply_cpml(sim, tab, depths=(12, 12, 12, 12, 0, 12))

    sigma = SIGMA if lossy else SIGMA * 1e6
    fit = fit_sibc(sigma, 5e8, 3e10, SCALE, n_poles=8)
    mask = np.zeros((NX, NY, NZ), dtype=bool)
    mask[:, :, K_GND] = True
    mask[:, y0:y1, K_STRIP] = True
    sib = SibcGPU(sim, tab, fit, mask)
    return sim, sib, tab, yc


def _gate(r, pre=500, post=900):
    """Tukey time-gate around the direct-pulse arrival (argmax of the
    smoothed envelope): kills echo/standing-wave ripple that otherwise
    swamps the ~0.1-0.5 dB conductor-loss signal."""
    env = np.convolve(np.abs(r), np.ones(51) / 51, mode="same")
    pk = int(np.argmax(env))
    w = np.zeros(len(r))
    a, b = max(0, pk - pre), min(len(r), pk + post)
    n = b - a
    w[a:b] = 0.5 * (1 - np.cos(2 * np.pi * np.arange(n) / max(n - 1, 1)))
    # flat top, cosine edges (Tukey 0.3)
    edge = int(0.15 * n)
    w[a:b] = 1.0
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(edge) / edge))
    w[a:a + edge] = ramp
    w[b - edge:b] = ramp[::-1]
    return r * w


def msl_alpha_ffdtd(ns=6000):
    """Returns (f_hz[band], alpha_cond [Np/mm]) via SIBC minus a
    structurally-matched near-PEC SIBC control, with time-gated probes."""
    out = {}
    for lossy in (True, False):
        sim, sib, tab, yc = _msl_sim(lossy)
        dt = tab.dt_norm
        tu = SCALE / C0
        tt = np.arange(ns)
        fcn = 1.05e10 * tu
        bwn = 1.9e10 * tu
        t0 = 3.2 / bwn
        src = (np.exp(-(((tt * dt - t0) * bwn / 2) ** 2))
               * np.sin(2 * np.pi * fcn * tt * dt)).astype(np.float32)
        s = (FF3D.EZ, SRC_X, yc, K_GND + 3, src)
        r1 = sib.run_probe(ns, s, (FF3D.EZ, P1_X, yc, K_GND + 3))
        sim.close()
        sib.close()
        sim2, sib2, _, _ = _msl_sim(lossy)
        r2 = sib2.run_probe(ns, s, (FF3D.EZ, P2_X, yc, K_GND + 3))
        sim2.close()
        sib2.close()
        F1 = np.fft.rfft(_gate(r1.astype(np.float64)))
        F2 = np.fft.rfft(_gate(r2.astype(np.float64)))
        fax = np.fft.rfftfreq(ns, d=dt) / tu
        out[lossy] = (fax, np.log(np.abs(F1 / F2)))
    fax = out[True][0]
    band = (fax > 2e9) & (fax < 2e10)
    L_mm = (P2_X - P1_X) * SCALE
    alpha = (out[True][1][band] - out[False][1][band]) / (P2_X - P1_X)
    return fax[band], alpha / SCALE  # Np/mm


def msl_alpha_openems(out_dir, threads=6, nsteps_max=120000,
                      post_only=False):
    """openEMS twin: ConductingSheet vs Metal, MSL ports; returns
    (f_hz, alpha_cond [Np/mm]). Report-time only (minutes, CPU)."""
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from pathlib import Path

    res = {}
    for lossy in (True, False):
        fdtd = openEMS(NrTS=nsteps_max, EndCriteria=1e-4)
        fdtd.SetGaussExcite(1.05e10, 0.95e10)
        fdtd.SetBoundaryCond(["PML_8"] * 4 + ["PEC", "PML_8"])
        csx = ContinuousStructure()
        fdtd.SetCSX(csx)
        grid = csx.GetGrid()
        grid.SetDeltaUnit(1e-3)
        for ax, n in (("x", NX), ("y", NY), ("z", NZ)):
            grid.AddLine(ax, (np.arange(n) * SCALE).tolist())
        sub = csx.AddMaterial("substrate", epsilon=EPS_R)
        z_gnd, z_strip = K_GND * SCALE, K_STRIP * SCALE
        x1, y1 = (NX - 1) * SCALE, (NY - 1) * SCALE
        sub.AddBox([0, 0, z_gnd], [x1, y1, z_strip], priority=1)
        if lossy:
            cu = csx.AddConductingSheet("copper", conductivity=SIGMA,
                                        thickness=35e-6)
        else:
            cu = csx.AddMetal("copper")
        cu.AddBox([0, 0, z_gnd], [x1, y1, z_gnd], priority=10)
        yc = (NY // 2) * SCALE
        w2 = (W_CELLS // 2) * SCALE
        cu.AddBox([0, yc - w2, z_strip], [x1, yc + w2, z_strip],
                  priority=10)
        ports = []
        for q, (px, dirn) in enumerate([(P1_X * SCALE, "y"),
                                        (P2_X * SCALE, "y")]):
            ports.append(fdtd.AddMSLPort(
                q + 1, cu, [px, yc - w2, z_strip],
                [px + 40 * SCALE, yc + w2, z_gnd], "x", "z",
                excite=-1 if q == 0 else 0, FeedShift=10 * SCALE,
                MeasPlaneShift=20 * SCALE, priority=5))
        d = Path(out_dir) / ("sheet" if lossy else "pec")
        d.mkdir(parents=True, exist_ok=True)
        if not post_only:
            fdtd.Run(str(d), cleanup=True)
        f = np.linspace(2e9, 2e10, 120)
        for p in ports:
            p.CalcPort(str(d), f)
        s21 = ports[1].uf_ref / ports[0].uf_inc
        res[lossy] = (f, np.log(np.abs(s21)))
    L_mm = (P2_X - P1_X) * SCALE
    alpha = -(res[True][1] - res[False][1]) / L_mm
    return res[True][0], alpha


def msl_alpha_ffdtd_v2(ns=6000, nx=2600, src_x=150, p1_x=350,
                       p2_x=2250):
    """v2 HYBRID: thin-sheet E_t pin (v1 machinery, sigma x1e12) + per-
    face Leontovich damping (Sibc2). Measured alpha/Wheeler median
    0.979 (v1 single-E_t: 1.32; PEC-cell v2: 1.22). Returns
    (f_hz[band], alpha [Np/mm])."""
    import ctypes

    from .ffdtd import FF3D, load_lib, _fp
    from .ffdtd_sibc import Sibc2GPU, SibcGPU

    lib = load_lib()
    lib.ff_sibc_hybrid_run_probe.restype = ctypes.c_int

    def one(lossy, probe_x):
        lines = [np.arange(n, dtype=float) * SCALE
                 for n in (nx, NY, NZ)]
        tab = grid_tables_from_lines(*lines)
        sim = FF3D(nx, NY, NZ)
        sim.set_dt(tab.dt_norm)
        yc = NY // 2
        y0, y1 = yc - W_CELLS // 2, yc + W_CELLS // 2
        mat = np.zeros((NZ, NY, nx), dtype=np.uint8)
        mat[K_GND + 1:K_STRIP, :, :] = 1
        sim.set_materials(mat.ravel(),
                          np.array([1.0, EPS_R], np.float32))
        apply_cpml(sim, tab, depths=(12, 12, 12, 12, 0, 12))
        mask = np.zeros((nx, NY, NZ), dtype=bool)
        mask[:, :, K_GND] = True
        mask[:, y0:y1, K_STRIP] = True
        pin = SibcGPU(sim, tab,
                      fit_sibc(SIGMA * 1e12, 5e8, 3e10, SCALE, 8), mask)
        damp = Sibc2GPU(sim, tab,
                        fit_sibc(SIGMA if lossy else SIGMA * 1e6,
                                 5e8, 3e10, SCALE, 8), mask)
        dt = tab.dt_norm
        tu = SCALE / C0
        tt = np.arange(ns)
        fcn, bwn = 1.05e10 * tu, 1.9e10 * tu
        t0 = 3.2 / bwn
        src = (np.exp(-(((tt * dt - t0) * bwn / 2) ** 2))
               * np.sin(2 * np.pi * fcn * tt * dt)).astype(np.float32)
        out = np.zeros(ns, dtype=np.float32)
        rc = lib.ff_sibc_hybrid_run_probe(
            pin.ctx, damp.ctx, sim.ctx, ns, FF3D.EZ, src_x, yc,
            K_GND + 3, _fp(src), FF3D.EZ, probe_x, yc, K_GND + 3,
            _fp(out))
        assert rc == 0, rc
        sim.close()
        pin.close()
        damp.close()
        return out, tab

    res = {}
    for lossy in (True, False):
        r1, tab = one(lossy, p1_x)
        r2, _ = one(lossy, p2_x)
        res[lossy] = (np.fft.rfft(_gate(r1.astype(np.float64))),
                      np.fft.rfft(_gate(r2.astype(np.float64))))
    tu = SCALE / C0
    fax = np.fft.rfftfreq(ns, d=tab.dt_norm) / tu
    band = (fax > 5e9) & (fax < 2e10)
    L = p2_x - p1_x
    alpha = ((np.log(np.abs(res[True][0] / res[True][1]))
              - np.log(np.abs(res[False][0] / res[False][1])))[band]
             / L) / SCALE
    return fax[band], alpha


def sqrtf_ratio(f_hz, alpha, alpha_ref):
    """Matched sqrt(f) estimator: both measured and reference alpha are
    regressed (through origin) onto sqrt(f); the ratio of slopes is a
    single band-integrated attenuation ratio that averages out per-bin
    harness ripple (per-bin medians swing +-20% with windowing)."""
    x = np.sqrt(f_hz)
    k_m = float(np.sum(alpha * x) / np.sum(x * x))
    k_r = float(np.sum(alpha_ref * x) / np.sum(x * x))
    return k_m / k_r
