# SPDX-License-Identifier: Apache-2.0
"""RF parameter extraction from S-parameters (shared by p24 + tests)."""
from __future__ import annotations

import numpy as np


def s_to_y(s, z0=50.0):
    """2-port S -> Y, textbook per-element form. s: (..., 2, 2)."""
    s11, s12 = s[..., 0, 0], s[..., 0, 1]
    s21, s22 = s[..., 1, 0], s[..., 1, 1]
    d = ((1 + s11) * (1 + s22) - s12 * s21) * z0
    y = np.empty_like(s)
    y[..., 0, 0] = ((1 - s11) * (1 + s22) + s12 * s21) / d
    y[..., 0, 1] = -2 * s12 / d
    y[..., 1, 0] = -2 * s21 / d
    y[..., 1, 1] = ((1 + s11) * (1 - s22) + s12 * s21) / d
    return y


def series_branch_L(f_hz, s, z0=50.0):
    """Series-branch inductance of the pi-model: Z_series = -1/Y12,
    L(f) = Im(Z_series)/omega. Returns L(f) array (H)."""
    y = s_to_y(np.asarray(s), z0)
    z_series = -1.0 / y[..., 0, 1]
    return np.imag(z_series) / (2 * np.pi * np.asarray(f_hz))
