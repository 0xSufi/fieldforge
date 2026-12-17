# SPDX-License-Identifier: Apache-2.0
"""CPML profile builder (Roden & Gedney CFS-PML, kappa = 1 in v1).

Normalized units (c = 1, eta0 = 1) matching the ffdtd kernels. All the
physics lives here; the kernels only see per-node (b, c) tables where c
already includes dt / local spacing, so graded grids need no kernel-side
special casing.

Grading: sigma(rho) = sigma_max * rho^m with rho the depth fraction
(0 at the interface, 1 at the outer wall) and
sigma_max = -(m + 1) ln(R0) / (2 * delta); alpha(rho) = alpha_max (1 - rho)
(CFS term). alpha is a corner frequency, f_a = alpha c / (2 pi unit):
well above it the slab absorbs, well below it the slab only stretches
space and hands waves back. The unit is the SMALLEST CELL, so one fixed
number means a different corner on every mesh - see
CpmlParams.for_band.

Slab convention (matches ff_yee3d_set_cpml): a lo face of D cells covers
nodes [0, D); a hi face of D cells is passed as slab depth D + 1 so the
half-node H layer just inside the interface is included (its E interface
node gets c = 0 and is a no-op).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ffdtd_driver import C0_MM, GridTables


@dataclass
class CpmlParams:
    m: float = 3.0
    R0: float = 1e-6
    # 0.2 per cell is a corner of 270 GHz on a 0.035 mm cell: use
    # for_band() for anything with a physical scale
    alpha_max: float = 0.2

    @classmethod
    def for_band(cls, fmax_hz: float, scale_mm: float,
                 corner: float = 0.05) -> "CpmlParams":
        """Parameters for a mesh whose normalized unit is scale_mm, with
        the CFS corner at `corner` * fmax - below the band, so the slab
        absorbs all of it. Results do not depend on the exact corner
        (0 to 0.17 fmax agree to 1e-4 in S)."""
        return cls(alpha_max=2.0 * np.pi * corner * fmax_hz
                   * scale_mm / C0_MM)


def _face(x, xh, dual, primal, dt, interface, delta, sign, p):
    """(b, c) E- and H-node profiles for one face; sign=+1 measures depth
    toward -x (lo face), -1 toward +x (hi face)."""
    rho_e = np.clip(sign * (interface - x) / delta, 0.0, 1.0)
    rho_h = np.clip(sign * (interface - xh) / delta, 0.0, 1.0)
    smax = -(p.m + 1.0) * np.log(p.R0) / (2.0 * delta)

    def bc(rho, spacing):
        sig = smax * rho ** p.m
        alp = np.where(rho > 0.0, p.alpha_max * (1.0 - rho), 0.0)
        b = np.exp(-(sig + alp) * dt)
        denom = sig + alp
        c = np.where(sig > 0.0, sig * (b - 1.0) / np.where(denom > 0, denom, 1.0),
                     0.0) * dt / spacing
        return b, c

    be, ce = bc(rho_e, dual)
    bh, ch = bc(rho_h, primal)
    return be, ce, bh, ch


def axis_cpml_tables(primal, dual, dt, d_lo, d_hi, p: CpmlParams):
    """Full-axis (be, ce, bh, ch) float32 tables for one graded axis."""
    primal = np.asarray(primal, dtype=np.float64)
    dual = np.asarray(dual, dtype=np.float64)
    n = len(primal)
    x = np.concatenate([[0.0], np.cumsum(primal[:-1])])
    xh = x + primal / 2.0
    be = np.ones(n)
    ce = np.zeros(n)
    bh = np.ones(n)
    ch = np.zeros(n)
    if d_lo > 0:
        x_if = x[d_lo]
        b1, c1, b2, c2 = _face(x, xh, dual, primal, dt, x_if,
                               x_if - x[0], +1.0, p)
        sl = slice(0, d_lo + 1)
        be[sl], ce[sl], bh[sl], ch[sl] = b1[sl], c1[sl], b2[sl], c2[sl]
    if d_hi > 0:
        x_if = x[n - 1 - d_hi]
        b1, c1, b2, c2 = _face(x, xh, dual, primal, dt, x_if,
                               x[n - 1] - x_if, -1.0, p)
        sl = slice(n - 1 - d_hi, n)
        be[sl], ce[sl], bh[sl], ch[sl] = b1[sl], c1[sl], b2[sl], c2[sl]
    return (be.astype(np.float32), ce.astype(np.float32),
            bh.astype(np.float32), ch.astype(np.float32))


def apply_cpml(sim, tables: GridTables, depths=(12, 12, 12, 12, 12, 12),
               params: CpmlParams | None = None):
    """Compute profiles from GridTables and install them on an FF3D sim.

    depths = cells per face (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi); 0
    disables a face (mandatory for periodic axes).
    """
    p = params or CpmlParams()
    dt = tables.dt_norm
    out = []
    for ax, (dl, dh) in zip((tables.x, tables.y, tables.z),
                            ((depths[0], depths[1]), (depths[2], depths[3]),
                             (depths[4], depths[5]))):
        out.extend(axis_cpml_tables(ax.primal, ax.dual, dt, dl, dh, p))
    slab = (depths[0], depths[1] + 1 if depths[1] else 0,
            depths[2], depths[3] + 1 if depths[3] else 0,
            depths[4], depths[5] + 1 if depths[5] else 0)
    sim.set_cpml(slab, out)
