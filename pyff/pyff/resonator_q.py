# SPDX-License-Identifier: Apache-2.0
"""Resonator-Q conductor-loss measurement (P1.2-sibc closure, task #9).

Half-wave microstrip resonator in a SEALED PEC box (no CPML, lossless
dielectric): radiation Q and absorber loss are removed from the budget
by construction, so the ring-down decay is conductor loss + numerical
dissipation, and a near-PEC control isolates the numerics:

    1/Qc = 1/Q_lossy - 1/Q_control,   alpha = beta / (2 Qc)

with beta = pi / L_res for the fundamental. Q comes from the
log-envelope slope of the bandpass-isolated ring-down - window-immune,
unlike the two-probe transmission harness whose time-gate x dispersion
systematics measured +-25% (p12_sibc).
"""

from __future__ import annotations

import numpy as np

from .ffdtd import FF3D, load_lib, _fp
from .ffdtd_driver import grid_tables_from_lines
from .ffdtd_sibc import Sibc2GPU, SibcGPU
from .sibc import fit_sibc

C0 = 299_792_458_000.0
SCALE = 0.1
NY, NZ = 120, 50
K_GND, K_STRIP = 2, 8
W_CELLS = 12
EPS_R = 4.3
SIGMA = 5.8e7


def ring_down(l_res_cells, sigma, nsteps, ctypes_lib=None,
              edge_gamma=None):
    """Run the sealed-box resonator; returns (probe_trace, dt_seconds,
    f0_est_hz)."""
    import ctypes
    lib = ctypes_lib or load_lib()
    lib.ff_sibc_hybrid_run_probe.restype = ctypes.c_int

    nx = l_res_cells + 120                # margins inside the PEC box
    lines = [np.arange(n, dtype=float) * SCALE for n in (nx, NY, NZ)]
    tab = grid_tables_from_lines(*lines)
    sim = FF3D(nx, NY, NZ)                # sealed: no CPML anywhere
    sim.set_dt(tab.dt_norm)
    yc = NY // 2
    y0, y1 = yc - W_CELLS // 2, yc + W_CELLS // 2
    x0 = (nx - l_res_cells) // 2
    x1 = x0 + l_res_cells
    mat = np.zeros((NZ, NY, nx), dtype=np.uint8)
    mat[K_GND + 1:K_STRIP, :, :] = 1
    sim.set_materials(mat.ravel(), np.array([1.0, EPS_R], np.float32))
    mask = np.zeros((nx, NY, NZ), dtype=bool)
    mask[:, :, K_GND] = True              # ground sheet full extent
    mask[x0:x1, y0:y1, K_STRIP] = True    # open-ended strip resonator
    pin = SibcGPU(sim, tab, fit_sibc(SIGMA * 1e12, 5e8, 3e10, SCALE, 8),
                  mask)
    damp = Sibc2GPU(sim, tab, fit_sibc(sigma, 5e8, 3e10, SCALE, 8), mask)
    edge = None
    if edge_gamma is not None:
        from .ffdtd_sibc import Sibc3GPU
        strip_only = np.zeros_like(mask)
        strip_only[x0:x1, y0:y1, K_STRIP] = True
        edge = Sibc3GPU(sim, tab, fit_sibc(sigma, 5e8, 3e10, SCALE, 8),
                        strip_only, gamma=edge_gamma)

    # eps_eff estimate for the excitation center frequency
    from .analytic import microstrip_eps_eff
    eeff = microstrip_eps_eff(W_CELLS / (K_STRIP - K_GND - 1), EPS_R)
    f0 = C0 / (2.0 * l_res_cells * SCALE * np.sqrt(eeff))

    dt = tab.dt_norm
    tu = SCALE / C0
    n_src = 4000
    tt = np.arange(nsteps)
    fn = f0 * tu
    bw = 0.25 * fn
    t0 = 3.2 / bw
    src = np.zeros(nsteps, dtype=np.float32)
    src[:n_src] = (np.exp(-(((tt[:n_src] * dt - t0) * bw / 2) ** 2))
                   * np.sin(2 * np.pi * fn * tt[:n_src] * dt))

    out = np.zeros(nsteps, dtype=np.float32)
    lib.ff_sibc_hybrid3_run_probe.restype = __import__("ctypes").c_int
    rc = lib.ff_sibc_hybrid3_run_probe(
        pin.ctx, damp.ctx, edge.ctx if edge else None, sim.ctx, nsteps,
        FF3D.EZ, x0 + l_res_cells // 4, yc, K_GND + 3, _fp(src),
        FF3D.EZ, x0 + l_res_cells // 3, yc, K_GND + 3, _fp(out))
    assert rc == 0, rc
    sim.close()
    pin.close()
    damp.close()
    if edge:
        edge.close()
    dt_s = dt * SCALE / C0
    return out, dt_s, f0


def q_from_ringdown(trace, dt_s, f0, fit_skip=8000):
    """Bandpass at the actual resonance, log-envelope slope -> Q.

    Returns (Q, f_res_hz). f_res found from the tail spectrum peak
    (predicted f0 is only the excitation center)."""
    n = len(trace)
    tail = trace[fit_skip:].astype(np.float64)
    F = np.fft.rfft(tail * np.hanning(len(tail)))
    fax = np.fft.rfftfreq(len(tail), d=dt_s)
    sel = (fax > 0.5 * f0) & (fax < 1.6 * f0)
    f_res = fax[sel][np.argmax(np.abs(F[sel]))]

    # bandpass +-15% around f_res, envelope from the analytic signal
    Ffull = np.fft.rfft(trace.astype(np.float64))
    ffull = np.fft.rfftfreq(n, d=dt_s)
    Ffull[(ffull < 0.85 * f_res) | (ffull > 1.15 * f_res)] = 0.0
    z = np.fft.irfft(Ffull, n)
    from numpy import hanning  # noqa: F401  (doc anchor)
    env = np.abs(z + 1j * np.imag(np.fft.ifft(
        np.fft.fft(z) * (-1j * np.sign(np.fft.fftfreq(n))))))
    w = slice(fit_skip, n - 2000)
    t = np.arange(n)[w] * dt_s
    y = np.log(np.maximum(env[w], 1e-30))
    k = np.polyfit(t, y, 1)[0]            # 1/s (negative)
    tau = -1.0 / k if k < 0 else np.inf
    Q = np.pi * f_res * tau
    return float(Q), float(f_res)


def alpha_from_q(l_res_cells, q_lossy, q_control):
    """1/Qc = 1/Ql - 1/Qctl; alpha = beta/(2 Qc) [Np/mm]."""
    inv = 1.0 / q_lossy - 1.0 / q_control
    if inv <= 0:
        return np.inf
    qc = 1.0 / inv
    beta = np.pi / (l_res_cells * SCALE)
    return beta / (2.0 * qc)
