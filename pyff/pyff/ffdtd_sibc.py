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


class Sibc2GPU:
    """v2 face-split SIBC: sheet cells must be PEC in the material map;
    per-face Leontovich damping applied to the adjacent H planes after
    each step (ff_sibc2 ABI). Fixes v1's two-face overcount."""

    def __init__(self, sim: FF3D, tables: GridTables, fit: SibcFit,
                 mask_xyz: np.ndarray):
        self.lib = sim.lib
        self.sim = sim
        for fn in ("ff_sibc2_create", "ff_sibc2_apply",
                   "ff_sibc2_run_probe"):
            getattr(self.lib, fn).restype = ctypes.c_int
        nx, ny, nz = sim.nx, sim.ny, sim.nz
        idx = np.argwhere(mask_xyz)
        assert len(idx) > 0 and idx[:, 2].min() >= 1
        ks = idx[:, 2].astype(np.int64)
        cells = (idx[:, 0].astype(np.int64)
                 + nx * (idx[:, 1].astype(np.int64) + ny * ks))
        order = np.argsort(cells)
        cells = np.ascontiguousarray(cells[order])
        ks = ks[order]
        dt = tables.dt_norm
        # dt/dz at the half-cells above (primal[ks]) and below (primal[ks-1])
        prim = np.asarray(tables.z.primal, dtype=np.float64)
        czt = np.ascontiguousarray(dt / prim[ks], dtype=np.float32)
        czb = np.ascontiguousarray(dt / prim[ks - 1], dtype=np.float32)
        zs0, A, B = fit.ade(dt)
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_sibc2_create(
            ctypes.byref(self.ctx), sim.ctx,
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            _fp(czt), _fp(czb), len(cells), ctypes.c_float(zs0),
            _fp(A), _fp(B), len(A))
        if rc != 0:
            raise RuntimeError(f"ff_sibc2_create rc={rc}")

    def run_probe(self, nsteps, src, probe):
        comp, i, j, k, wave = src
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        pcomp, pi, pj, pk = probe
        out = np.zeros(nsteps, dtype=np.float32)
        rc = self.lib.ff_sibc2_run_probe(
            self.ctx, self.sim.ctx, nsteps, comp, i, j, k, _fp(wave),
            pcomp, pi, pj, pk, _fp(out))
        assert rc == 0, rc
        return out

    def close(self):
        if self.ctx:
            self.lib.ff_sibc2_destroy(self.ctx)
            self.ctx = None


class Sibc3GPU:
    """v3 edge-column damping: Hz at the strip's side-edge columns
    (both z sides of the sheet), gamma-scaled sqrt(f) convolution.
    Composes AFTER Sibc2GPU each step.

    gamma = 3.35 CALIBRATED by the resonator-Q instrument: alpha/Wheeler
    = 0.991/0.992 at two lengths (3.7/2.7 GHz) - one constant closes
    both frequencies (the falsifiable check). gamma > 1 because Hz at
    the half-cell-offset edge column under-reads the true edge-surface
    tangential H. KNOWN SCOPE: calibrated at w/cell = 12; universality
    across mesh densities is a gauntlet-era convergence check."""

    def __init__(self, sim: FF3D, tables: GridTables, fit: SibcFit,
                 strip_mask_xyz: np.ndarray, gamma: float = 3.35):
        self.lib = sim.lib
        self.sim = sim
        for fn in ("ff_sibc3_create", "ff_sibc3_apply"):
            getattr(self.lib, fn).restype = ctypes.c_int
        nx, ny, nz = sim.nx, sim.ny, sim.nz
        m = strip_mask_xyz
        # edge columns: strip cells whose +-y neighbor is off-strip
        edge = np.zeros_like(m)
        edge[:, 1:, :] |= m[:, 1:, :] & ~m[:, :-1, :]
        edge[:, :-1, :] |= m[:, :-1, :] & ~m[:, 1:, :]
        idx = np.argwhere(edge)
        assert len(idx) > 0 and idx[:, 2].min() >= 1
        ks = idx[:, 2].astype(np.int64)
        cells = (idx[:, 0].astype(np.int64)
                 + nx * (idx[:, 1].astype(np.int64) + ny * ks))
        order = np.argsort(cells)
        cells = np.ascontiguousarray(cells[order])
        dt = tables.dt_norm
        dual_y = np.asarray(tables.y.dual, dtype=np.float64)
        jj = idx[:, 1].astype(np.int64)[order]
        cyl = np.ascontiguousarray(
            gamma * dt / dual_y[jj], dtype=np.float32)
        zs0, A, B = fit.ade(dt)
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        self.ctx = ctypes.c_void_p()
        rc = self.lib.ff_sibc3_create(
            ctypes.byref(self.ctx), sim.ctx,
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            _fp(cyl), len(cells), ctypes.c_float(zs0), _fp(A), _fp(B),
            len(A))
        if rc != 0:
            raise RuntimeError(f"ff_sibc3_create rc={rc}")

    def apply(self):
        assert self.lib.ff_sibc3_apply(self.ctx) == 0

    def close(self):
        if self.ctx:
            self.lib.ff_sibc3_destroy(self.ctx)
            self.ctx = None
