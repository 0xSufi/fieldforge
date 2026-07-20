# SPDX-License-Identifier: Apache-2.0
"""Debye fit-tool gates (CPU, unit tier)."""
import numpy as np

from pyff.debye import ade_coefficients, fit_debye


def test_fr4_fit_flatness():
    fit = fit_debye(1e8, 3e10, 4.3, 0.02)
    f = np.logspace(8, np.log10(3e10), 200)
    td = fit.tan_delta(f)
    assert np.max(np.abs(td - 0.02)) / 0.02 < 0.05, td
    # anchored exactly at the reference frequency
    assert abs(fit.eps(1e9).real - 4.3) < 1e-6
    assert abs(fit.tan_delta(np.array([1e9]))[0] - 0.02) < 1e-6


def test_fit_is_causal_by_construction():
    fit = fit_debye(1e8, 3e10, 4.3, 0.02)
    f = np.logspace(7, 12, 300)
    e = fit.eps(f)
    assert bool((e.imag < 0).all())                # lossy everywhere
    assert bool((np.diff(e.real) < 1e-12).all())   # eps' monotone down
    assert bool((fit.d >= 0).all())                # passive poles


def test_other_materials():
    for er, td_t in ((3.0, 0.001), (10.2, 0.0023), (4.6, 0.025)):
        fit = fit_debye(1e8, 3e10, er, td_t)
        f = np.logspace(8, np.log10(3e10), 100)
        td = fit.tan_delta(f)
        assert np.max(np.abs(td - td_t)) / td_t < 0.05, (er, td_t)


def test_ade_coefficients_sane():
    fit = fit_debye(1e8, 3e10, 4.3, 0.02)
    A, C = ade_coefficients(fit, dt_norm=0.5, scale_mm=0.25)
    assert bool((A > 0).all()) and bool((A < 1).all())
    assert bool((C >= 0).all())
    assert len(A) == len(fit.tau_s)
