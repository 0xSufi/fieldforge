# SPDX-License-Identifier: Apache-2.0
"""ctypes binding for the fused z-march engine (ff_march3d ABI).

Same normalized-unit conventions as pyff.ffdtd.FF3D; non-periodic only.
The march engine is the throughput path: identical physics to the naive
kernels (gated by tests/test_cuda_march.py), ~halved DRAM traffic.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .ffdtd import _fp, load_lib


class FFMarch:
    EX, EY, EZ, HX, HY, HZ = range(6)

    def __init__(self, nx, ny, nz, courant=0.98, lib=None):
        self.lib = lib or load_lib()
        for fn in ("ff_march3d_create", "ff_march3d_step", "ff_march3d_read",
                   "ff_march3d_set_materials", "ff_march3d_set_dt",
                   "ff_march3d_set_graded"):
            getattr(self.lib, fn).restype = ctypes.c_int
        self.lib.ff_march3d_bench.restype = ctypes.c_double
        self.nx, self.ny, self.nz = nx, ny, nz
        self.n = nx * ny * nz
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_march3d_create(ctypes.byref(self.ctx), nx, ny, nz,
                                        ctypes.c_float(courant))
        if rc != 0:
            raise RuntimeError(f"ff_march3d_create rc={rc}")

    def set_dt(self, dt_norm: float):
        assert self.lib.ff_march3d_set_dt(self.ctx,
                                          ctypes.c_float(dt_norm)) == 0

    def set_graded(self, de_x=None, de_y=None, de_z=None,
                   dh_x=None, dh_y=None, dh_z=None):
        arrs = [np.ascontiguousarray(a, dtype=np.float32)
                if a is not None else None
                for a in (de_x, de_y, de_z, dh_x, dh_y, dh_z)]
        assert self.lib.ff_march3d_set_graded(
            self.ctx, *[_fp(a) for a in arrs]) == 0

    def set_materials(self, mat, eps_r, kappa=None):
        mat = np.ascontiguousarray(mat, dtype=np.uint8)
        eps = np.ascontiguousarray(eps_r, dtype=np.float32)
        kap = (np.ascontiguousarray(kappa, dtype=np.float32)
               if kappa is not None else None)
        assert self.lib.ff_march3d_set_materials(
            self.ctx, mat.ctypes.data_as(ctypes.c_char_p), _fp(eps),
            _fp(kap), len(eps)) == 0

    def step(self, nsteps, src=None):
        if src is None:
            assert self.lib.ff_march3d_step(self.ctx, nsteps, -1, -1, -1, -1,
                                            None) == 0
        else:
            comp, i, j, k, wave = src
            wave = np.ascontiguousarray(wave, dtype=np.float32)
            assert len(wave) >= nsteps
            assert self.lib.ff_march3d_step(self.ctx, nsteps, comp, i, j, k,
                                            _fp(wave)) == 0

    def read(self, comp):
        out = np.zeros(self.n, dtype=np.float32)
        assert self.lib.ff_march3d_read(self.ctx, comp, _fp(out)) == 0
        return out.reshape(self.nz, self.ny, self.nx).transpose(2, 1, 0)

    def bench(self, nx, ny, nz, nsteps=50):
        return float(self.lib.ff_march3d_bench(nx, ny, nz, nsteps))

    def close(self):
        if self.ctx:
            self.lib.ff_march3d_destroy(self.ctx)
            self.ctx = None
