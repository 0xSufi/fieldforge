# SPDX-License-Identifier: Apache-2.0
"""Interior via-port de-embedding (M3.7 item 3).

The series-V via port (mom.via interior ports) carries a port
discontinuity - to leading order a series reactance (the via stub
inductance) plus a shunt susceptance at the junction cell. L-2L
calibration on a uniform through line determines gamma with NO
port model (mom.ports.gamma_from_l2l); the port error box is then
fitted as a symmetric two-parameter network (series jX, shunt jB)
that reproduces BOTH measured thru standards, and de-embedding
applies the inverse boxes to a DUT measured with the same port
construction.
"""
from __future__ import annotations

import numpy as np

from .ports import s_from_y, t_from_s


def _abcd_series(x):
    return np.array([[1.0, 1j * x], [0.0, 1.0]])


def _abcd_shunt(b):
    return np.array([[1.0, 0.0], [1j * b, 1.0]])


def _abcd_line_g(gamma, length, z0):
    gl = gamma * length
    return np.array(
        [[np.cosh(gl), z0 * np.sinh(gl)],
         [np.sinh(gl) / z0, np.cosh(gl)]])


def _s_of_abcd(m, z0=50.0):
    a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    den = a + b / z0 + c * z0 + d
    return np.array([[(a + b / z0 - c * z0 - d) / den,
                      2 * (a * d - b * c) / den],
                     [2 / den, (-a + b / z0 - c * z0 + d) / den]])


def _model_s(x, bsh, gamma, length, z0line):
    """Symmetric port boxes around a gamma-line: input box =
    series jX then shunt jB; output box mirrored."""
    a_in = _abcd_series(x) @ _abcd_shunt(bsh)
    a_out = _abcd_shunt(bsh) @ _abcd_series(x)
    return _s_of_abcd(a_in @ _abcd_line_g(gamma, length, z0line)
                      @ a_out)


def fit_via_port(s_l, s_2l, gamma, l1, z0line):
    """(x, b, resid): least-squares symmetric port model fitted to
    the L and 2L thru standards."""
    from scipy.optimize import least_squares

    def resid(p):
        x, bsh = p
        r = []
        for s_m, ll in ((s_l, l1), (s_2l, 2 * l1)):
            d = _model_s(x, bsh, gamma, ll, z0line) - s_m
            r += [d.real.ravel(), d.imag.ravel()]
        return np.concatenate(r)

    sol = least_squares(resid, x0=[1.0, 1e-4], method="lm")
    x, bsh = sol.x
    return float(x), float(bsh), float(
        np.linalg.norm(sol.fun) / np.sqrt(sol.fun.size))


def deembed_via_ports(s_meas, x, bsh):
    """Strip the fitted symmetric boxes off a measured 2-port."""
    a_in = _abcd_series(x) @ _abcd_shunt(bsh)
    a_out = _abcd_shunt(bsh) @ _abcd_series(x)
    t_in = _t_of_abcd(a_in)
    t_out = _t_of_abcd(a_out)
    t_m = t_from_s(s_meas)
    t_d = np.linalg.solve(t_in, t_m) @ np.linalg.inv(t_out)
    return _s_of_t(t_d)


def _t_of_abcd(m, z0=50.0):
    return t_from_s(_s_of_abcd(m, z0))


def _s_of_t(t):
    s21 = 1.0 / t[1, 1]
    s11 = t[0, 1] / t[1, 1]
    s22 = -t[1, 0] / t[1, 1]
    s12 = t[0, 0] - t[0, 1] * t[1, 0] / t[1, 1]
    return np.array([[s11, s12], [s21, s22]])
