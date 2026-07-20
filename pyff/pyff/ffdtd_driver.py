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


def grid_tables_from_simspec(spec_or_path, courant: float = 0.9) -> GridTables:
    """SimSpec (object or JSON path) -> kernel tables, grids taken verbatim."""
    from .simspec import SimSpec

    spec = spec_or_path if hasattr(spec_or_path, "grid_x") \
        else SimSpec.from_json(spec_or_path)
    return grid_tables_from_lines(spec.grid_x, spec.grid_y, spec.grid_z,
                                  courant=courant)
