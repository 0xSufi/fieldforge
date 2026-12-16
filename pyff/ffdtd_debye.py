# SPDX-License-Identifier: Apache-2.0
"""ctypes binding for the GPU Debye module (ff_debye ABI).

Attaches multi-pole dispersion to an FF3D simulation over a z-slab.
The dispersive cells' base material must carry eps_r = fit.eps_inf;
the poles add the dispersive part (pyff.debye.fit_debye).
"""

from __future__ import annotations

import ctypes

import numpy as np

from .debye import DebyeFit, ade_coefficients
from .ffdtd import _fp, FF3D
from .ffdtd_driver import GridTables


class DebyeGPU:
    def __init__(self, sim: FF3D, tables: GridTables, fit: DebyeFit,
                 z0: int, z1: int, mat_id: int):
        self.lib = sim.lib
        self.sim = sim
        for fn in ("ff_debye_create", "ff_debye_pre", "ff_debye_post",
                   "ff_debye_run_probe"):
            getattr(self.lib, fn).restype = ctypes.c_int
        A, C = ade_coefficients(fit, tables.dt_norm, tables.scale_mm)
        A = np.ascontiguousarray(A, dtype=np.float32)
        C = np.ascontiguousarray(C, dtype=np.float32)
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_debye_create(
            ctypes.byref(self.ctx), sim.ctx, z0, z1, mat_id,
            ctypes.c_float(fit.eps_inf), _fp(A), _fp(C), len(A))
        if rc != 0:
            raise RuntimeError(f"ff_debye_create rc={rc}")

    def pre(self):
        assert self.lib.ff_debye_pre(self.ctx) == 0

    def post(self):
        assert self.lib.ff_debye_post(self.ctx) == 0

    def run_probe(self, nsteps, src, probe):
        comp, i, j, k, wave = src
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        pcomp, pi, pj, pk = probe
        out = np.zeros(nsteps, dtype=np.float32)
        rc = self.lib.ff_debye_run_probe(
            self.ctx, self.sim.ctx, nsteps, comp, i, j, k, _fp(wave),
            pcomp, pi, pj, pk, _fp(out))
        assert rc == 0, rc
        return out

    def close(self):
        if self.ctx:
            self.lib.ff_debye_destroy(self.ctx)
            self.ctx = None
