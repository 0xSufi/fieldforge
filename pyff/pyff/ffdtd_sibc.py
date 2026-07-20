# SPDX-License-Identifier: Apache-2.0
"""ctypes binding for the GPU SIBC sheet module (ff_sibc ABI).

Builds the z-normal sheet-cell list from a boolean mask and installs the
vector-fitted surface impedance (pyff.sibc.fit_sibc). Sheet cells must
NOT be PEC in the material map (the override replaces the Yee update)
and must sit at k >= 1 (the Js stencil reads the plane below).
"""

from __future__ import annotations

import ctypes

import numpy as np

from .ffdtd import _fp, FF3D
from .ffdtd_driver import GridTables
from .sibc import SibcFit


class SibcGPU:
    def __init__(self, sim: FF3D, tables: GridTables, fit: SibcFit,
                 mask_xyz: np.ndarray):
        """mask_xyz: bool (nx, ny, nz) - True where sheet E-nodes live."""
        self.lib = sim.lib
        self.sim = sim
        for fn in ("ff_sibc_create", "ff_sibc_apply", "ff_sibc_run_probe"):
            getattr(self.lib, fn).restype = ctypes.c_int
        nx, ny, nz = sim.nx, sim.ny, sim.nz
        assert mask_xyz.shape == (nx, ny, nz)
        idx = np.argwhere(mask_xyz)
        assert len(idx) > 0 and idx[:, 2].min() >= 1, "sheets need k >= 1"
        cells = (idx[:, 0].astype(np.int64)
                 + nx * (idx[:, 1].astype(np.int64)
                         + ny * idx[:, 2].astype(np.int64)))
        cells = np.ascontiguousarray(np.sort(cells), dtype=np.int64)
        zs0, A, B = fit.ade(tables.dt_norm)
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_sibc_create(
            ctypes.byref(self.ctx), sim.ctx,
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            len(cells), ctypes.c_float(zs0), _fp(A), _fp(B), len(A))
        if rc != 0:
            raise RuntimeError(f"ff_sibc_create rc={rc}")

    def apply(self):
        assert self.lib.ff_sibc_apply(self.ctx) == 0

    def run_probe(self, nsteps, src, probe):
        comp, i, j, k, wave = src
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        pcomp, pi, pj, pk = probe
        out = np.zeros(nsteps, dtype=np.float32)
        rc = self.lib.ff_sibc_run_probe(
            self.ctx, self.sim.ctx, nsteps, comp, i, j, k, _fp(wave),
            pcomp, pi, pj, pk, _fp(out))
        assert rc == 0, rc
        return out

    def close(self):
        if self.ctx:
            self.lib.ff_sibc_destroy(self.ctx)
            self.ctx = None
