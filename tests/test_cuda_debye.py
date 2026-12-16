# SPDX-License-Identifier: Apache-2.0
"""P1.2 GPU Debye dispersion gates.

Quasi-1D bulk-medium plane wave (periodic y/z, CPML x ends) through a
12-pole FR-4 fit: measured attenuation alpha(f) vs the fit's own
analytic dispersion (fit error cancels - this gates the DISCRETE
scheme). Trapezoidal ADE coupling; the 1D NumPy study measured 1.6%
max; 3D gate: median <= 3%, p95 <= 5% over 5-26 GHz. Causality: group
delay positive on SNR-valid bins. Plus monotone energy decay.
"""
import numpy as np
import pytest

from pyff.cpml import apply_cpml
from pyff.debye import fit_debye
from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib
from pyff.ffdtd_debye import DebyeGPU
from pyff.ffdtd_driver import grid_tables_from_lines

pytestmark = pytest.mark.cuda

C0 = 299_792_458_000.0  # mm/s


@pytest.fixture(scope="module", autouse=True)
def cuda():
    try:
        load_lib()
    except FfdtdUnavailable as e:
        pytest.skip(str(e))


SCALE_MM = 0.25


def _bulk_run(nx=4000, ns=9000):
    fit = fit_debye(1e8, 3e10, 4.3, 0.02)
    lines = np.arange(nx, dtype=float) * SCALE_MM
    tab = grid_tables_from_lines(lines, np.arange(4.0) * SCALE_MM,
                                 np.arange(4.0) * SCALE_MM)
    sim = FF3D(nx, 4, 4, periodic=(0, 1, 1))
    sim.set_dt(tab.dt_norm)
    mat = np.ones(nx * 4 * 4, dtype=np.uint8)
    sim.set_materials(mat, np.array([1.0, fit.eps_inf], dtype=np.float32))
    apply_cpml(sim, tab, depths=(12, 12, 0, 0, 0, 0))
    deb = DebyeGPU(sim, tab, fit, 0, 4, mat_id=1)

    tt = np.arange(ns)
    dt = tab.dt_norm
    fc = 1.6e10 * SCALE_MM / C0
    bw = 2.6e10 * SCALE_MM / C0
    t0 = 3.2 / bw
    src = (np.exp(-(((tt * dt - t0) * bw / 2) ** 2))
           * np.sin(2 * np.pi * fc * tt * dt)).astype(np.float32)

    p1, p2 = 900, 1700
    r1 = deb.run_probe(ns, (FF3D.EY, 300, 1, 1, src), (FF3D.EY, p1, 1, 1))
    # second run for probe 2 (probe ABI is single-point)
    sim2 = FF3D(nx, 4, 4, periodic=(0, 1, 1))
    sim2.set_dt(tab.dt_norm)
    sim2.set_materials(mat, np.array([1.0, fit.eps_inf], dtype=np.float32))
    apply_cpml(sim2, tab, depths=(12, 12, 0, 0, 0, 0))
    deb2 = DebyeGPU(sim2, tab, fit, 0, 4, mat_id=1)
    r2 = deb2.run_probe(ns, (FF3D.EY, 300, 1, 1, src), (FF3D.EY, p2, 1, 1))
    deb.close()
    sim.close()
    deb2.close()
    sim2.close()
    return fit, tab, r1, r2, p2 - p1


def test_alpha_and_causality_vs_analytic():
    fit, tab, r1, r2, L = _bulk_run()
    ns = len(r1)
    F1 = np.fft.rfft(r1.astype(np.float64))
    F2 = np.fft.rfft(r2.astype(np.float64))
    fax = np.fft.rfftfreq(ns, d=tab.dt_norm) * C0 / SCALE_MM
    band = (fax > 5e9) & (fax < 2.6e10)

    alpha_sim = np.log(np.abs(F1[band] / F2[band])) / L
    wn = 2 * np.pi * fax[band] * SCALE_MM / C0
    alpha_an = -(wn * np.sqrt(fit.eps(fax[band]))).imag
    rel = np.abs(alpha_sim - alpha_an) / alpha_an
    print(f"alpha rel err: median {np.median(rel) * 100:.2f}% "
          f"p95 {np.percentile(rel, 95) * 100:.2f}%")
    assert np.median(rel) <= 0.03, np.median(rel)
    assert np.percentile(rel, 95) <= 0.05, np.percentile(rel, 95)

    snr_ok = np.abs(F2[band]) > 1e-3 * np.abs(F2[band]).max()
    # angle(F1/F2) = +k L under numpy's e^{+j w t} FFT convention, so
    # group delay over L is +d(phase)/dw (measured +1660 normalized
    # units ~ L * sqrt(eps_eff), the physical transit time)
    phase = np.unwrap(np.angle(F1[band] / F2[band]))
    tg = np.gradient(phase, wn)
    assert bool((tg[snr_ok] > 0).all()), "negative group delay in-band"
    # and it should be within 20% of the analytic group delay
    tg_an = np.gradient(
        (wn * np.sqrt(fit.eps(fax[band]))).real * L, wn)
    ok = snr_ok & (fax[band] > 8e9)
    dev = np.abs(tg[ok] - tg_an[ok]) / tg_an[ok]
    assert float(np.median(dev)) < 0.2, np.median(dev)


def test_dispersive_energy_decays():
    fit = fit_debye(1e8, 3e10, 4.3, 0.02)
    n = 48
    lines = np.arange(n, dtype=float) * SCALE_MM
    tab = grid_tables_from_lines(lines, lines, lines)
    sim = FF3D(n, n, n)
    sim.set_dt(tab.dt_norm)
    sim.set_materials(np.ones(n ** 3, dtype=np.uint8),
                      np.array([1.0, fit.eps_inf], dtype=np.float32))
    deb = DebyeGPU(sim, tab, fit, 0, n, mat_id=1)
    ns = 120
    tt = np.arange(ns)
    src = (-(tt - 60) / 14 * np.exp(-(((tt - 60) / 14) ** 2))).astype(
        np.float32)
    deb.run_probe(ns, (FF3D.EZ, 24, 24, 24, src), (FF3D.EZ, 24, 24, 24))
    es = []
    for _ in range(12):
        deb.run_probe(60, (FF3D.EZ, 0, 0, 0, np.zeros(60, np.float32)),
                      (FF3D.EZ, 24, 24, 24))
        es.append(sim.energy())
    deb.close()
    sim.close()
    es = np.array(es)
    assert bool(np.all(np.diff(es) < 0)), es
    assert es[-1] / es[0] < 0.2, es[-1] / es[0]  # PEC box: only the loss
