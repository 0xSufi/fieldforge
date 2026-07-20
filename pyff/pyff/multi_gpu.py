# SPDX-License-Identifier: Apache-2.0
"""Dual-GPU domain decomposition over NVLink (P1.3 z-split; P2 axis-
agnostic - flat boards want an x-split: nx 568 >> nz 55 on the Jetson
gauntlet grids, and the forced 47/13 z-split capped dual at 1.277x).

Split along `axis` (0=x, 1=y, 2=z) with ONE ghost E-plane per side.
Per step:
    step_h(rank0) + step_h(rank1)      [async, overlap]  -> sync both
    step_e(rank0) + step_e(rank1)      [async, overlap]  -> sync both
    exchange E ghosts over cudaMemcpyPeer (NVLink P2P):
        rank0 plane S-1 -> rank1 ghost 0
        rank1 plane 1   -> rank0 ghost S_local

No H exchange is needed: each rank computes its boundary H itself from
the exchanged E (H(k) consumes E(k), E(k+1); E(k) consumes H(k),
H(k-1) - the dependency chain closes with E ghosts alone; the same
chain holds along any axis). Seam arithmetic is identical to the
single-GPU kernels, so interior fields are BIT-EQUAL to a single-GPU
reference (gated per axis).
"""

from __future__ import annotations

import ctypes

import numpy as np

from .ffdtd import FF3D, _fp, load_lib

_rt = ctypes.CDLL("libcudart.so")


def _dev(d):
    assert _rt.cudaSetDevice(d) == 0


def _axslice(axis, sl):
    """Index tuple selecting `sl` on `axis`, everything else full."""
    out = [slice(None)] * 3
    out[axis] = sl
    return tuple(out)


class DualSim:
    def __init__(self, nx, ny, nz, courant=0.98, devices=(0, 1),
                 split=None, axis=2):
        self.lib = load_lib()
        for fn in ("ff_yee3d_step_h", "ff_yee3d_step_e", "ff_yee3d_sync",
                   "ff_halo_pack", "ff_halo_unpack",
                   "ff_halo_pack_axis", "ff_halo_unpack_axis"):
            getattr(self.lib, fn).restype = ctypes.c_int
        self.nx, self.ny, self.nz = nx, ny, nz
        self.devices = devices
        self.axis = axis
        dims = [nx, ny, nz]
        n_ax = dims[axis]
        self.split = split if split is not None else n_ax // 2
        n0 = self.split + 1                   # + ghost hi side
        n1 = (n_ax - self.split) + 1          # + ghost lo side
        self.local_n = (n0, n1)
        dims0 = list(dims)
        dims0[axis] = n0
        dims1 = list(dims)
        dims1[axis] = n1

        _dev(devices[0])
        _rt.cudaDeviceEnablePeerAccess(devices[1], 0)
        self.s0 = FF3D(*dims0, courant=courant, lib=self.lib)
        _dev(devices[1])
        _rt.cudaDeviceEnablePeerAccess(devices[0], 0)
        self.s1 = FF3D(*dims1, courant=courant, lib=self.lib)

        others = [d for q, d in enumerate(dims) if q != axis]
        plane_b = 3 * others[0] * others[1] * 4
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
        along self.axis (ghost planes carry the neighbor's material)."""
        m = np.asarray(mat_xyz, dtype=np.uint8)
        S, ax = self.split, self.axis
        m0 = np.ascontiguousarray(
            m[_axslice(ax, slice(None, S + 1))].transpose(2, 1, 0)).ravel()
        m1 = np.ascontiguousarray(
            m[_axslice(ax, slice(S - 1, None))].transpose(2, 1, 0)).ravel()
        _dev(self.devices[0])
        self.s0.set_materials(m0, eps_r, kappa)
        _dev(self.devices[1])
        self.s1.set_materials(m1, eps_r, kappa)

    def _exchange_e(self):
        d0, d1 = self.devices
        S, ax = self.split, self.axis
        lib = self.lib
        # rank0 plane S-1 -> rank1 ghost 0
        _dev(d0)
        assert lib.ff_halo_pack_axis(self.s0.ctx, 0, ax, S - 1,
                                     self.bufs[0]) == 0
        _rt.cudaMemcpyPeer(self.bufs[1], d1, self.bufs[0], d0,
                           self.plane_b)
        _dev(d1)
        assert lib.ff_halo_unpack_axis(self.s1.ctx, 0, ax, 0,
                                       self.bufs[1]) == 0
        # rank1 plane 1 -> rank0 ghost S_local
        assert lib.ff_halo_pack_axis(self.s1.ctx, 0, ax, 1,
                                     self.bufs[1]) == 0
        _rt.cudaMemcpyPeer(self.bufs[0], d0, self.bufs[1], d1,
                           self.plane_b)
        _dev(d0)
        assert lib.ff_halo_unpack_axis(self.s0.ctx, 0, ax, S,
                                       self.bufs[0]) == 0

    def step(self, nsteps, src=None):
        """src = (comp, i, j, k, wave) with GLOBAL indices - injected on
        the rank owning the split-axis coordinate, at its local index."""
        d0, d1 = self.devices
        S, ax = self.split, self.axis
        for t in range(nsteps):
            _dev(d0)
            assert self.lib.ff_yee3d_step_h(self.s0.ctx) == 0
            _dev(d1)
            assert self.lib.ff_yee3d_step_h(self.s1.ctx) == 0
            _dev(d0)
            sc = (-1, -1, -1, -1, 0.0)
            sc1 = (-1, -1, -1, -1, 0.0)
            if src is not None:
                comp, i, j, k, wave = src
                v = float(wave[t])
                pos = [i, j, k]
                if pos[ax] < S:
                    sc = (comp, pos[0], pos[1], pos[2], v)
                else:
                    pos[ax] = pos[ax] - S + 1
                    sc1 = (comp, pos[0], pos[1], pos[2], v)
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
        ax = self.axis
        return np.concatenate(
            [a[_axslice(ax, slice(None, self.split))],
             b[_axslice(ax, slice(1, None))]], axis=ax)

    def close(self):
        _dev(self.devices[0])
        self.s0.close()
        _dev(self.devices[1])
        self.s1.close()
        for d, p in zip(self.devices, self.bufs):
            _dev(d)
            _rt.cudaFree(p)
        self.bufs = []


def _local_tables(lines_mm, axis, lo, hi, global_dt):
    """GridTables for a slice [lo, hi) of the split axis's lines, with
    the GLOBAL dt (CFL must be domain-wide, not per-rank)."""
    from .ffdtd_driver import grid_tables_from_lines
    lines = list(lines_mm)
    lines[axis] = lines[axis][lo:hi]
    t = grid_tables_from_lines(*lines)
    t.dt_norm = global_dt
    return t


class DualSimCpml(DualSim):
    """DualSim + CPML: each rank absorbs its OUTER split-axis face
    only; the other four faces on both ranks; ghost planes never
    inside a PML (asserted). Rank-local psi state at ghost rows only
    ever touches ghost fields, which the exchange overwrites -
    interiors match single-GPU."""

    def set_graded_global(self, lines_mm):
        """Per-rank graded spacing tables: full tables on the two
        non-split axes, SLICES of the GLOBAL split-axis tables.
        Recomputing tables from sliced lines would edge-pad the
        seam-adjacent entries, and the recomputed boundary H divides by
        exactly those - correct on uniform grids by coincidence, wrong
        on graded ones."""
        from .ffdtd_driver import grid_tables_from_lines
        g = grid_tables_from_lines(*lines_mm)
        # set_graded bakes CURRENT dt into the device tables (dt/dx) -
        # the global dt must be in place first, not the ctor default
        self.set_dt(g.dt_norm)
        S, ax = self.split, self.axis
        axes = [g.x, g.y, g.z]
        for d, s, sl in ((self.devices[0], self.s0, np.s_[:S + 1]),
                         (self.devices[1], self.s1, np.s_[S - 1:])):
            _dev(d)
            duals = [np.asarray(a.dual, np.float32) for a in axes]
            prims = [np.asarray(a.primal, np.float32) for a in axes]
            duals[ax] = duals[ax][sl]
            prims[ax] = prims[ax][sl]
            s.set_graded(*duals, *prims)
        return g

    def apply_cpml_global(self, lines_mm, depths, params=None):
        from .cpml import apply_cpml
        from .ffdtd_driver import grid_tables_from_lines
        S, ax = self.split, self.axis
        n_ax = [self.nx, self.ny, self.nz][ax]
        d_lo, d_hi = depths[2 * ax], depths[2 * ax + 1]
        assert d_lo < S - 1 and d_hi < n_ax - S - 1, \
            "split-axis PML must not reach the seam ghosts"
        g = grid_tables_from_lines(*lines_mm)
        self.set_dt(g.dt_norm)
        t0 = _local_tables(lines_mm, ax, 0, S + 1, g.dt_norm)
        t1 = _local_tables(lines_mm, ax, S - 1, n_ax, g.dt_norm)
        dep0 = list(depths)
        dep0[2 * ax + 1] = 0                  # hi face is the seam
        dep1 = list(depths)
        dep1[2 * ax] = 0                      # lo face is the seam
        _dev(self.devices[0])
        apply_cpml(self.s0, t0, depths=tuple(dep0), params=params)
        _dev(self.devices[1])
        apply_cpml(self.s1, t1, depths=tuple(dep1), params=params)
        return g
