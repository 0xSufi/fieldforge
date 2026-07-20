# SPDX-License-Identifier: Apache-2.0
"""Dual-GPU domain decomposition over NVLink (P1.3, ff-p12-main).

z-split with ONE ghost E-plane per side. Per step:
    step_h(rank0) + step_h(rank1)      [async, overlap]  -> sync both
    step_e(rank0) + step_e(rank1)      [async, overlap]  -> sync both
    exchange E ghosts over cudaMemcpyPeer (NVLink P2P):
        rank0 plane S-1 -> rank1 ghost 0
        rank1 plane 1   -> rank0 ghost S_local

No H exchange is needed: each rank computes its boundary H itself from
the exchanged E (H(k) consumes E(k), E(k+1); E(k) consumes H(k),
H(k-1) - the dependency chain closes with E ghosts alone). Seam
arithmetic is identical to the single-GPU kernels, so interior fields
are expected BIT-EQUAL to a single-GPU reference (gated).

v1 scope: PEC box (no CPML), uniform/graded + materials fine. CPML in
decomposition: z-outer faces only per rank - next block.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .ffdtd import FF3D, _fp, load_lib

_rt = ctypes.CDLL("libcudart.so")


def _dev(d):
    assert _rt.cudaSetDevice(d) == 0


class DualSim:
    def __init__(self, nx, ny, nz, courant=0.98, devices=(0, 1),
                 split=None):
        self.lib = load_lib()
        for fn in ("ff_yee3d_step_h", "ff_yee3d_step_e", "ff_yee3d_sync",
                   "ff_halo_pack", "ff_halo_unpack"):
            getattr(self.lib, fn).restype = ctypes.c_int
        self.nx, self.ny, self.nz = nx, ny, nz
        self.devices = devices
        self.split = split if split is not None else nz // 2
        nz0 = self.split + 1                  # + ghost top
        nz1 = (nz - self.split) + 1           # + ghost bottom
        self.local_nz = (nz0, nz1)

        _dev(devices[0])
        _rt.cudaDeviceEnablePeerAccess(devices[1], 0)
        self.s0 = FF3D(nx, ny, nz0, courant=courant, lib=self.lib)
        _dev(devices[1])
        _rt.cudaDeviceEnablePeerAccess(devices[0], 0)
        self.s1 = FF3D(nx, ny, nz1, courant=courant, lib=self.lib)

        plane_b = 3 * nx * ny * 4
        self.bufs = []
        for d in devices:
            _dev(d)
            p = ctypes.c_void_p()
            assert _rt.cudaMalloc(ctypes.byref(p), plane_b) == 0
            self.bufs.append(p)
        self.plane_b = plane_b

    def set_dt(self, dt):
        for d, s in ((self.devices[0], self.s0), (self.devices[1], self.s1)):
            _dev(d)
            s.set_dt(dt)

    def set_materials_global(self, mat_xyz, eps_r, kappa=None):
        """mat_xyz: (nx, ny, nz) uint8 global volume, split per rank
        (ghost planes carry the neighbor's material)."""
        m = np.asarray(mat_xyz, dtype=np.uint8)
        S = self.split
        m0 = np.ascontiguousarray(
            m[:, :, :S + 1].transpose(2, 1, 0)).ravel()
        m1 = np.ascontiguousarray(
            m[:, :, S - 1:].transpose(2, 1, 0)).ravel()
        _dev(self.devices[0])
        self.s0.set_materials(m0, eps_r, kappa)
        _dev(self.devices[1])
        self.s1.set_materials(m1, eps_r, kappa)

    def _exchange_e(self):
        d0, d1 = self.devices
        S = self.split
        # rank0 plane S-1 -> rank1 ghost 0
        _dev(d0)
        assert self.lib.ff_halo_pack(self.s0.ctx, 0, S - 1,
                                     self.bufs[0]) == 0
        _rt.cudaMemcpyPeer(self.bufs[1], d1, self.bufs[0], d0,
                           self.plane_b)
        _dev(d1)
        assert self.lib.ff_halo_unpack(self.s1.ctx, 0, 0,
                                       self.bufs[1]) == 0
        # rank1 plane 1 -> rank0 ghost S_local
        assert self.lib.ff_halo_pack(self.s1.ctx, 0, 1, self.bufs[1]) == 0
        _rt.cudaMemcpyPeer(self.bufs[0], d0, self.bufs[1], d1,
                           self.plane_b)
        _dev(d0)
        assert self.lib.ff_halo_unpack(self.s0.ctx, 0, S,
                                       self.bufs[0]) == 0

    def step(self, nsteps, src=None):
        """src = (comp, i, j, k_global, wave) - injected on the owning
        rank at its local k."""
        d0, d1 = self.devices
        S = self.split
        for t in range(nsteps):
            _dev(d0)
            assert self.lib.ff_yee3d_step_h(self.s0.ctx) == 0
            _dev(d1)
            assert self.lib.ff_yee3d_step_h(self.s1.ctx) == 0
            _dev(d0)
            sc = (-1, -1, -1, -1, 0.0)
            sc1 = (-1, -1, -1, -1, 0.0)
            if src is not None:
                comp, i, j, kg, wave = src
                v = float(wave[t])
                if kg < S:
                    sc = (comp, i, j, kg, v)
                else:
                    sc1 = (comp, i, j, kg - S + 1, v)
            assert self.lib.ff_yee3d_step_e(
                self.s0.ctx, sc[0], sc[1], sc[2], sc[3],
                ctypes.c_float(sc[4])) == 0
            _dev(d1)
            assert self.lib.ff_yee3d_step_e(
                self.s1.ctx, sc1[0], sc1[1], sc1[2], sc1[3],
                ctypes.c_float(sc1[4])) == 0
            _dev(d0)
            assert self.lib.ff_yee3d_sync(self.s0.ctx) == 0
            _dev(d1)
            assert self.lib.ff_yee3d_sync(self.s1.ctx) == 0
            self._exchange_e()
        _dev(d0)
        self.lib.ff_yee3d_sync(self.s0.ctx)
        _dev(d1)
        self.lib.ff_yee3d_sync(self.s1.ctx)

    def read_global(self, comp):
        _dev(self.devices[0])
        a = self.s0.read(comp)
        _dev(self.devices[1])
        b = self.s1.read(comp)
        return np.concatenate([a[:, :, :self.split], b[:, :, 1:]], axis=2)

    def close(self):
        _dev(self.devices[0])
        self.s0.close()
        _dev(self.devices[1])
        self.s1.close()
        for d, p in zip(self.devices, self.bufs):
            _dev(d)
            _rt.cudaFree(p)
        self.bufs = []


def _local_tables(lines_mm, lo, hi, global_dt):
    """GridTables for a z-slice [lo, hi) of the global lines, with the
    GLOBAL dt (CFL must be domain-wide, not per-rank)."""
    from .ffdtd_driver import grid_tables_from_lines
    t = grid_tables_from_lines(lines_mm[0], lines_mm[1],
                               lines_mm[2][lo:hi])
    t.dt_norm = global_dt
    return t


class DualSimCpml(DualSim):
    """DualSim + CPML: each rank absorbs its OUTER z face only; x/y
    faces on both ranks; ghost planes never inside a PML (asserted).
    Rank-local psi state at ghost rows only ever touches ghost fields,
    which the exchange overwrites - interiors match single-GPU."""

    def set_graded_global(self, lines_mm):
        """Per-rank graded spacing tables: global x/y, z = SLICES of the
        GLOBAL z tables (mandatory for board grids). Recomputing tables
        from sliced lines would edge-pad the seam-adjacent entries, and
        the recomputed boundary H divides by exactly those - correct on
        uniform grids by coincidence, wrong on graded ones."""
        from .ffdtd_driver import grid_tables_from_lines
        g = grid_tables_from_lines(*lines_mm)
        # set_graded bakes CURRENT dt into the device tables (dt/dx) -
        # the global dt must be in place first, not the ctor default
        self.set_dt(g.dt_norm)
        S = self.split
        zd = np.asarray(g.z.dual, np.float32)
        zp = np.asarray(g.z.primal, np.float32)
        for d, s, sl in ((self.devices[0], self.s0, np.s_[:S + 1]),
                         (self.devices[1], self.s1, np.s_[S - 1:])):
            _dev(d)
            s.set_graded(g.x.dual, g.y.dual, zd[sl],
                         g.x.primal, g.y.primal, zp[sl])
        return g

    def apply_cpml_global(self, lines_mm, depths, params=None):
        from .cpml import apply_cpml
        from .ffdtd_driver import grid_tables_from_lines
        dxl, dxh, dyl, dyh, dzl, dzh = depths
        S = self.split
        nz = self.nz
        assert dzl < S - 1 and dzh < nz - S - 1, \
            "z PML must not reach the seam ghosts"
        g = grid_tables_from_lines(*lines_mm)
        self.set_dt(g.dt_norm)
        t0 = _local_tables(lines_mm, 0, S + 1, g.dt_norm)
        t1 = _local_tables(lines_mm, S - 1, nz, g.dt_norm)
        _dev(self.devices[0])
        apply_cpml(self.s0, t0, depths=(dxl, dxh, dyl, dyh, dzl, 0),
                   params=params)
        _dev(self.devices[1])
        apply_cpml(self.s1, t1, depths=(dxl, dxh, dyl, dyh, 0, dzh),
                   params=params)
        return g
