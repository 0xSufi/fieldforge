# SPDX-License-Identifier: Apache-2.0
"""ctypes binding for the ffdtd CUDA core (promoted from test_cuda_3d in
P1.2 so drivers, tests, and run_board share one wrapper).

Import is safe without CUDA; ``load_lib`` raises ``FfdtdUnavailable`` when
nvcc/cmake or a device is missing, and callers (tests) turn that into a
skip.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np

import os

CORE = Path(__file__).resolve().parent.parent.parent / "core"
BUILD = Path(os.environ.get("FFDTD_BUILD_DIR", CORE / "build"))

_F = ctypes.POINTER(ctypes.c_float)


class FfdtdUnavailable(RuntimeError):
    pass


def _fp(a):
    return a.ctypes.data_as(_F) if a is not None else None


_lib_cache: ctypes.CDLL | None = None


def load_lib(build: bool = True) -> ctypes.CDLL:
    """Build (cached cmake) and load libffdtd.so; verify a CUDA device."""
    global _lib_cache
    if _lib_cache is not None:
        return _lib_cache
    if shutil.which("nvcc") is None or shutil.which("cmake") is None:
        # no toolchain: a prebuilt libffdtd.so (same-arch GPU, static
        # cudart) is a first-class citizen - canary boxes ship it
        if (BUILD / "libffdtd.so").exists():
            build = False
        else:
            raise FfdtdUnavailable("needs nvcc + cmake (or a prebuilt "
                                   f"libffdtd.so in {BUILD})")
    if build:
        for cmd in (["cmake", "-S", str(CORE), "-B", str(BUILD),
                     "-DCMAKE_BUILD_TYPE=Release"],
                    ["cmake", "--build", str(BUILD), "-j"]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise FfdtdUnavailable(f"build failed: {r.stderr[-2000:]}")
    lib = ctypes.CDLL(str(BUILD / "libffdtd.so"))
    for fn in ("ff_yee3d_create", "ff_yee3d_step", "ff_yee3d_run_probe",
               "ff_yee3d_read", "ff_yee3d_set_materials", "ff_yee3d_set_dt",
               "ff_yee3d_set_graded", "ff_yee3d_set_cpml",
               "ff_cuda_device_count"):
        getattr(lib, fn).restype = ctypes.c_int
    lib.ff_yee3d_bench.restype = ctypes.c_double
    if lib.ff_cuda_device_count() < 1:
        raise FfdtdUnavailable("no CUDA device")
    _lib_cache = lib
    return lib


class FF3D:
    """One FDTD simulation context over the ff_yee3d C ABI."""

    EX, EY, EZ, HX, HY, HZ = range(6)

    def __init__(self, nx, ny, nz, courant=0.98, periodic=(0, 0, 0),
                 lib: ctypes.CDLL | None = None):
        self.lib = lib or load_lib()
        self.nx, self.ny, self.nz = nx, ny, nz
        self.n = nx * ny * nz
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_yee3d_create(ctypes.byref(self.ctx), nx, ny, nz,
                                      ctypes.c_float(courant),
                                      *map(int, periodic))
        if rc != 0:
            raise RuntimeError(f"ff_yee3d_create rc={rc}")

    def set_dt(self, dt_norm: float):
        rc = self.lib.ff_yee3d_set_dt(self.ctx, ctypes.c_float(dt_norm))
        assert rc == 0, rc

    def set_graded(self, de_x=None, de_y=None, de_z=None,
                   dh_x=None, dh_y=None, dh_z=None):
        arrs = [np.ascontiguousarray(a, dtype=np.float32)
                if a is not None else None
                for a in (de_x, de_y, de_z, dh_x, dh_y, dh_z)]
        rc = self.lib.ff_yee3d_set_graded(self.ctx, *[_fp(a) for a in arrs])
        assert rc == 0, rc

    def set_materials(self, mat, eps_r, kappa=None):
        """eps_r < 0 marks PEC (E pinned to zero in those cells)."""
        mat = np.ascontiguousarray(mat, dtype=np.uint8)
        eps = np.ascontiguousarray(eps_r, dtype=np.float32)
        kap = (np.ascontiguousarray(kappa, dtype=np.float32)
               if kappa is not None else None)
        rc = self.lib.ff_yee3d_set_materials(
            self.ctx, mat.ctypes.data_as(ctypes.c_char_p), _fp(eps),
            _fp(kap), len(eps))
        assert rc == 0, rc

    def set_cpml(self, depths, tables):
        """depths = (dx_lo, dx_hi, dy_lo, dy_hi, dz_lo, dz_hi);
        tables = 12 float arrays (be,ce,bh,ch per axis, full axis length)."""
        tabs = [np.ascontiguousarray(t, dtype=np.float32) for t in tables]
        assert len(tabs) == 12
        rc = self.lib.ff_yee3d_set_cpml(self.ctx, *map(int, depths),
                                        *[_fp(t) for t in tabs])
        assert rc == 0, f"ff_yee3d_set_cpml rc={rc}"

    def step(self, nsteps, src=None):
        if src is None:
            rc = self.lib.ff_yee3d_step(self.ctx, nsteps, -1, -1, -1, -1, None)
        else:
            comp, i, j, k, wave = src
            wave = np.ascontiguousarray(wave, dtype=np.float32)
            assert len(wave) >= nsteps
            rc = self.lib.ff_yee3d_step(self.ctx, nsteps, comp, i, j, k,
                                        _fp(wave))
        assert rc == 0, rc

    def run_probe(self, nsteps, src, probe):
        comp, i, j, k, wave = src
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        pcomp, pi, pj, pk = probe
        out = np.zeros(nsteps, dtype=np.float32)
        rc = self.lib.ff_yee3d_run_probe(self.ctx, nsteps, comp, i, j, k,
                                         _fp(wave), pcomp, pi, pj, pk,
                                         _fp(out))
        assert rc == 0, rc
        return out

    def read(self, comp):
        out = np.zeros(self.n, dtype=np.float32)
        rc = self.lib.ff_yee3d_read(self.ctx, comp, _fp(out))
        assert rc == 0, rc
        return out.reshape(self.nz, self.ny, self.nx).transpose(2, 1, 0)

    def energy(self) -> float:
        return sum(float(np.sum(self.read(c).astype(np.float64) ** 2))
                   for c in range(6))

    def close(self):
        if self.ctx:
            self.lib.ff_yee3d_destroy(self.ctx)
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
