# SPDX-License-Identifier: Apache-2.0
"""ffdtd (CUDA) driver helpers: SimSpec/mesh-line grids -> kernel tables.

The kernels are unit-free; this module owns the unit/normalization policy:
spacings are normalized so the smallest primal cell is 1.0 and the physical
scale is returned separately, so time axes and frequencies can be mapped
back to SI by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C0_MM = 299_792_458_000.0  # mm/s


@dataclass
class GradedAxis:
    primal: np.ndarray   # cell sizes (n-1 entries padded to n; last repeats)
    dual: np.ndarray     # E-update spacings (n entries; ends use half-cells)


@dataclass
class GridTables:
    x: GradedAxis
    y: GradedAxis
    z: GradedAxis
    scale_mm: float      # physical size of one normalized unit
    dt_norm: float       # timestep in normalized units (c=1)

    @property
    def dt_seconds(self) -> float:
        return self.dt_norm * self.scale_mm / C0_MM


def _axis(lines: np.ndarray, scale: float) -> GradedAxis:
    d = np.diff(lines) / scale
    primal = np.append(d, d[-1]).astype(np.float32)
    dual = np.empty(len(lines), dtype=np.float32)
    dual[1:-1] = 0.5 * (d[:-1] + d[1:])
    dual[0] = d[0]        # unused by the PEC update ranges; keep sane
    dual[-1] = d[-1]
    return GradedAxis(primal=primal, dual=dual)


def grid_tables_from_lines(lx, ly, lz, courant: float = 0.9) -> GridTables:
    """Mesh-line arrays (mm, ascending) -> normalized kernel tables + dt.

    dt uses the conservative graded CFL bound built from the per-axis
    minimum spacings.
    """
    lx, ly, lz = (np.asarray(a, dtype=np.float64) for a in (lx, ly, lz))
    for name, a in (("x", lx), ("y", ly), ("z", lz)):
        if len(a) < 3 or np.any(np.diff(a) <= 0):
            raise ValueError(f"{name} lines must be ascending with >=3 entries")
    mins = [np.min(np.diff(a)) for a in (lx, ly, lz)]
    scale = float(min(mins))          # smallest cell becomes 1.0
    axes = [_axis(a, scale) for a in (lx, ly, lz)]
    inv2 = sum(1.0 / float(np.min(np.diff(a) / scale)) ** 2
               for a in (lx, ly, lz))
    dt = courant / np.sqrt(inv2)
    return GridTables(x=axes[0], y=axes[1], z=axes[2],
                      scale_mm=scale, dt_norm=float(dt))


def slice_grid_tables(lines_mm, axis: int, lo: int, hi: int) -> GridTables:
    """Tables for lines [lo, hi) of one axis (a rank's slab), in the
    units of the WHOLE grid: its smallest cell and its timestep.

    Tables built from the slab's own lines are normalized to the slab's
    smallest cell. When the grid's finest cells all fall in the other
    slab that is a different unit, and the absorber coefficients made
    from it are wrong by the ratio - unstable (z-split board, 2026-12)."""
    whole = grid_tables_from_lines(*lines_mm)
    lines = [np.asarray(a, dtype=np.float64) for a in lines_mm]
    lines[axis] = lines[axis][lo:hi]
    axes = [_axis(a, whole.scale_mm) for a in lines]
    return GridTables(*axes, scale_mm=whole.scale_mm,
                      dt_norm=whole.dt_norm)


@dataclass
class CpmlAxis:
    be: np.ndarray
    ce: np.ndarray
    bh: np.ndarray
    ch: np.ndarray


def cpml_tables(n: int, d_lo: int, d_hi: int, dt: float,
                spacing_e: np.ndarray | None = None,
                spacing_h: np.ndarray | None = None,
                m: float = 3.0, r0: float = 1e-6,
                alpha: float = 0.05) -> CpmlAxis:
    """Per-axis CPML b/c coefficient tables (kappa = 1, Roden-Gedney).

    Kernel convention (core/src/yee3d.cu): psi = b*psi + c*raw_diff and the
    field gets psi added directly, so c = (dt/dx_local) * sigma/(sigma+alpha)
    * (b-1) with b = exp(-(sigma+alpha)*dt). sigma is polynomial-graded
    (u^m) from the inner PML edge to sigma_max = (m+1)*ln(1/r0)/(2*d) in
    normalized units (eta0 = c = 1, reference cell = 1).

    E-side entries live on integer nodes, H-side on half-integer nodes;
    spacing arrays (normalized cell sizes) default to 1.
    """
    se = np.ones(n) if spacing_e is None else np.asarray(spacing_e, float)
    sh = np.ones(n) if spacing_h is None else np.asarray(spacing_h, float)

    def depth(pos: float) -> float:
        """Depth fraction u in [0,1]: 0 at inner PML edge, 1 at the wall."""
        u = 0.0
        if d_lo > 0 and pos < d_lo:
            u = max(u, (d_lo - pos) / d_lo)
        if d_hi > 0 and pos > (n - 1) - d_hi:
            u = max(u, (pos - ((n - 1) - d_hi)) / d_hi)
        return min(u, 1.0)

    def coeffs(pos: float, dx_local: float):
        d_here = d_lo if pos < n / 2 else d_hi
        if d_here <= 0:
            return 1.0, 0.0
        sigma_max = (m + 1.0) * np.log(1.0 / r0) / (2.0 * d_here)
        u = depth(pos)
        if u <= 0.0:
            return 1.0, 0.0
        sigma = sigma_max * u ** m
        b = float(np.exp(-(sigma + alpha) * dt))
        c = (dt / dx_local) * sigma / (sigma + alpha) * (b - 1.0)
        return b, float(c)

    be = np.ones(n, np.float32)
    ce = np.zeros(n, np.float32)
    bh = np.ones(n, np.float32)
    ch = np.zeros(n, np.float32)
    for i in range(n):
        be[i], ce[i] = coeffs(float(i), float(se[i]))
        bh[i], ch[i] = coeffs(i + 0.5, float(sh[i]))
    return CpmlAxis(be=be, ce=ce, bh=bh, ch=ch)


def grid_tables_from_simspec(spec_or_path, courant: float = 0.9) -> GridTables:
    """SimSpec (object or JSON path) -> kernel tables, grids taken verbatim."""
    from .simspec import SimSpec

    spec = spec_or_path if hasattr(spec_or_path, "grid_x") \
        else SimSpec.from_json(spec_or_path)
    return grid_tables_from_lines(spec.grid_x, spec.grid_y, spec.grid_z,
                                  courant=courant)
