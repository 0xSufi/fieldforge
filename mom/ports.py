# SPDX-License-Identifier: Apache-2.0
"""Two-port S-parameters for the shielded rooftop solver (M3.2c).

Ports are wall-attached delta gaps (mom.rooftop.wall_port_rhs) on the
x0 / xa walls. A gap with no excitation is a short (strip bonded to
the wall), so solving Z I = V_q with unit gap voltage at port q gives
column q of the 2x2 short-circuit admittance Y directly:
Y[p, q] = I_gap_p.

The gap discontinuity is, to leading order, a SHUNT capacitance
(established by the M3.2b Z0 gate: an admittance-linear fit lands on
Cohn's exact stripline Z0 within ~1%, a series-L fit misses by 30%
near the half-wave pole). De-embedding therefore subtracts j w Cp
per port, with Cp fitted from a thru line; the line's gamma comes
from the L/2L eigenvalue method, which needs no port model at all.
"""
from __future__ import annotations

import numpy as np


def two_port_y(rz, freq, ports=None):
    """2x2 Y of a structure with wall gaps at both x-walls. Port
    convention: V = strip minus wall, I into the network. At the xa
    wall +x current EXITS the network and the mirror flips the gap
    polarity, so port 2's row and column carry a minus sign.
    ports: optional ((side, level), (side, level)) for multi-level
    solvers (MultiRooftopZ); default single-level x0/xa."""
    z = rz.assemble(freq)
    if ports is None:
        v1, s1 = rz.wall_port_rhs('x0')
        v2, s2 = rz.wall_port_rhs('xa')
        sgn = [1.0, -1.0]
    else:
        (sd1, lv1), (sd2, lv2) = ports
        v1, s1 = rz.wall_port_rhs(sd1, lv1)
        v2, s2 = rz.wall_port_rhs(sd2, lv2)
        sgn = [1.0 if sd1 == 'x0' else -1.0,
               1.0 if sd2 == 'x0' else -1.0]
    sol = np.linalg.solve(z, np.stack([sgn[0] * v1, sgn[1] * v2],
                                      axis=1))
    return np.array(
        [[sgn[0] * rz.port_current(sol[:, 0], s1),
          sgn[0] * rz.port_current(sol[:, 1], s1)],
         [sgn[1] * rz.port_current(sol[:, 0], s2),
          sgn[1] * rz.port_current(sol[:, 1], s2)]])


def nport_y(rz, freq, ports, xp=np):
    """N x N wall-gap Y (M3.7). ports = [(side, level, ysel), ...]
    with ysel = (j0, j1) cell-row window or None for the whole
    wall. Same convention as two_port_y: unexcited gaps are
    shorts; xa-wall ports carry the mirror sign on row+column.
    xp=cupy fills and solves on the GPU (equilibrated c64 FGMRES,
    mom.gpu.solve_mixed)."""
    vs, sels, sgn = [], [], []
    for side, level, ysel in ports:
        v, s = rz.wall_port_rhs(side, level=level, ysel=ysel) \
            if hasattr(rz, 'rz') else \
            rz.wall_port_rhs(side, ysel=ysel)
        vs.append(v)
        sels.append(s)
        sgn.append(1.0 if side == 'x0' else -1.0)
    rhs = np.stack([g * v for g, v in zip(sgn, vs)], axis=1)
    z = rz.assemble(freq, xp=xp)
    if xp is np:
        sol = np.linalg.solve(z, rhs)
    else:
        from .gpu import solve_mixed
        sol, _, _ = solve_mixed(z, xp.asarray(rhs), xp)
        sol = xp.asnumpy(sol)
    del z
    np_ = len(ports)
    y = np.empty((np_, np_), complex)
    for p in range(np_):
        for q in range(np_):
            y[p, q] = sgn[p] * rz.port_current(sol[:, q], sels[p])
    return y


def s_from_y(y, z0=50.0):
    eye = np.eye(y.shape[0])
    return np.linalg.solve(eye + z0 * y, eye - z0 * y)


def deembed_shunt_c(y, freq, cp):
    """Remove the per-port gap capacitance from a measured Y."""
    return y - 1j * 2 * np.pi * freq * cp * np.eye(y.shape[0])


def t_from_s(s):
    s11, s12, s21, s22 = s[0, 0], s[0, 1], s[1, 0], s[1, 1]
    return np.array([[(s12 * s21 - s11 * s22) / s21, s11 / s21],
                     [-s22 / s21, 1.0 / s21]])


def gamma_from_l2l(s_l, s_2l, dl):
    """Propagation constant from thru lines of length L and 2L with
    identical ports: eig(T_2L T_L^-1) = {e^{-gamma dL}, e^{+gamma
    dL}}, dL = L2 - L1. No port model needed. Returns gamma with
    Re >= 0 branch."""
    m = t_from_s(s_2l) @ np.linalg.inv(t_from_s(s_l))
    ev = np.linalg.eigvals(m)
    # e^{-gamma dl} has phase -beta dl < 0 (valid for beta dl < pi);
    # magnitude can't disambiguate the lossless case (|ev| = 1).
    lam = ev[np.argmin(np.angle(ev))]
    return -np.log(lam) / dl
