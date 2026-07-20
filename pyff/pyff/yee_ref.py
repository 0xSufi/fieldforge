# SPDX-License-Identifier: Apache-2.0
"""float64 NumPy Yee reference (graded + materials) — arbitration ground
truth for the CUDA engines. Implements exactly the kernel conventions of
core/src/yee3d.cu (PEC box, update ranges, dual/primal spacing tables).

Slow (pure NumPy) - use small grids. Both CUDA engines must track this
to float32-accumulation level (~1e-6 x field scale over ~100 steps);
their mutual distance may drift larger (different-but-valid float32
orderings) and is NOT a correctness signal.
"""

from __future__ import annotations

import numpy as np


def yee_reference64(nx, ny, nz, tables, nsteps, src, mat=None, eps_r=None,
                    kappa=None):
    """Run nsteps; returns [ex, ey, ez, hx, hy, hz] float64 arrays.

    src = (comp, i, j, k, wave); mat is (nx, ny, nz) uint8 or None;
    eps_r < 0 marks PEC (ca = cb = 0).
    """
    dt = float(tables.dt_norm)
    f = np.zeros((6, nx, ny, nz))
    ex, ey, ez, hx, hy, hz = f
    cex = (dt / tables.x.dual.astype(np.float64))[:, None, None]
    cey = (dt / tables.y.dual.astype(np.float64))[None, :, None]
    cez = (dt / tables.z.dual.astype(np.float64))[None, None, :]
    chx = (dt / tables.x.primal.astype(np.float64))[:, None, None]
    chy = (dt / tables.y.primal.astype(np.float64))[None, :, None]
    chz = (dt / tables.z.primal.astype(np.float64))[None, None, :]

    if mat is not None:
        eps = np.asarray(eps_r, dtype=np.float64)
        kap = (np.asarray(kappa, dtype=np.float64) if kappa is not None
               else np.zeros_like(eps))
        ca_t = np.where(eps < 0, 0.0, (1.0 - kap) / (1.0 + kap))
        cb_t = np.where(eps < 0, 0.0, 1.0 / (np.abs(eps) * (1.0 + kap)))
        ca = ca_t[mat]
        cb = cb_t[mat]
    else:
        ca = np.ones((nx, ny, nz))
        cb = np.ones((nx, ny, nz))

    comp, si, sj, sk, wave = src
    assert comp == 2, "reference supports Ez soft sources"

    for t in range(nsteps):
        hx[:, :-1, :-1] += (ey[:, :-1, 1:] - ey[:, :-1, :-1]) * chz[:, :, :-1] \
                         - (ez[:, 1:, :-1] - ez[:, :-1, :-1]) * chy[:, :-1, :]
        hy[:-1, :, :-1] += (ez[1:, :, :-1] - ez[:-1, :, :-1]) * chx[:-1, :, :] \
                         - (ex[:-1, :, 1:] - ex[:-1, :, :-1]) * chz[:, :, :-1]
        hz[:-1, :-1, :] += (ex[:-1, 1:, :] - ex[:-1, :-1, :]) * chy[:, :-1, :] \
                         - (ey[1:, :-1, :] - ey[:-1, :-1, :]) * chx[:-1, :, :]
        v = (hz[:-1, 1:-1, 1:-1] - hz[:-1, :-2, 1:-1]) * cey[:, 1:-1, :] \
          - (hy[:-1, 1:-1, 1:-1] - hy[:-1, 1:-1, :-2]) * cez[:, :, 1:-1]
        ex[:-1, 1:-1, 1:-1] = ca[:-1, 1:-1, 1:-1] * ex[:-1, 1:-1, 1:-1] \
            + cb[:-1, 1:-1, 1:-1] * v
        v = (hx[1:-1, :-1, 1:-1] - hx[1:-1, :-1, :-2]) * cez[:, :, 1:-1] \
          - (hz[1:-1, :-1, 1:-1] - hz[:-2, :-1, 1:-1]) * cex[1:-1, :, :]
        ey[1:-1, :-1, 1:-1] = ca[1:-1, :-1, 1:-1] * ey[1:-1, :-1, 1:-1] \
            + cb[1:-1, :-1, 1:-1] * v
        v = (hy[1:-1, 1:-1, :-1] - hy[:-2, 1:-1, :-1]) * cex[1:-1, :, :] \
          - (hx[1:-1, 1:-1, :-1] - hx[1:-1, :-2, :-1]) * cey[:, 1:-1, :]
        ez[1:-1, 1:-1, :-1] = ca[1:-1, 1:-1, :-1] * ez[1:-1, 1:-1, :-1] \
            + cb[1:-1, 1:-1, :-1] * v
        ez[si, sj, sk] += wave[t]

    return [ex, ey, ez, hx, hy, hz]
