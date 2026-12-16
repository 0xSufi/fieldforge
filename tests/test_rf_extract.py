# SPDX-License-Identifier: Apache-2.0
"""p24 extraction math must return a KNOWN series L exactly."""
import numpy as np

from pyff.rf_extract import series_branch_L, s_to_y

Z0 = 50.0


def _series_element_s(f, Z):
    """Exact 2-port S of a series impedance Z between Z0 ports."""
    s = np.zeros((len(f), 2, 2), complex)
    s[:, 0, 0] = s[:, 1, 1] = Z / (Z + 2 * Z0)
    s[:, 0, 1] = s[:, 1, 0] = 2 * Z0 / (Z + 2 * Z0)
    return s


def test_series_L_recovers_5nH():
    f = np.linspace(0.5e9, 5e9, 10)
    L = 5e-9
    Z = 1j * 2 * np.pi * f * L
    s = _series_element_s(f, Z)
    Lx = series_branch_L(f, s)
    assert np.allclose(Lx, 5e-9, rtol=1e-9), Lx


def test_series_RL_recovers_L_and_sign():
    f = np.linspace(0.5e9, 5e9, 10)
    Z = 3.0 + 1j * 2 * np.pi * f * 2e-9
    s = _series_element_s(f, Z)
    Lx = series_branch_L(f, s)
    assert np.allclose(Lx, 2e-9, rtol=1e-9)
    y = s_to_y(s)
    assert np.allclose(np.real(-1 / y[:, 0, 1]), 3.0, rtol=1e-9)
