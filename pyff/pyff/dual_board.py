# SPDX-License-Identifier: Apache-2.0
"""Dual-GPU board solves (P1.3 item 2).

Composes the ports lane's FfdtdBoardSolver setup pathway (_prepare /
_attach_ports / _extract, shared since the lane adoption) with
DualSimCpml:
  - _prepare() runs ONCE on the full grid: materials volume WITH the
    port resistor columns painted in, plus ctx-independent port cell
    descriptors,
  - graded tables / materials / CPML applied globally per rank,
  - choose_split puts every port column on ONE rank (rank0 preferred,
    rank1 for stackups high in z, with indices shifted rank-local),
  - ports attach to the owning rank's engine context,
  - per step: H phase both ranks -> E phase both -> sync -> E-halo
    exchange -> ff_ports_step_hook(pctx, src[t], 1) on the owner,
    exactly the ff_ports_run body with the engine step swapped for the
    dual loop.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .multi_gpu import DualSimCpml, _dev


def choose_split(nz, port_k_ranges, prefer=None, zpml=(12, 12)):
    """Pick a z-split so every port column [k_lo, k_hi] lives entirely
    on ONE rank (ghost planes excluded) and neither rank's z CPML
    reaches the seam. Prefers ports-on-rank0 (seam above them); falls
    back to ports-on-rank1 (seam below) for stackups high in the z
    column. Returns (split, owner_rank)."""
    lo = min(k[0] for k in port_k_ranges)
    hi = max(k[1] for k in port_k_ranges)
    dzl, dzh = zpml
    mid = prefer if prefer is not None else nz // 2
    # seam constraints from apply_cpml_global: dzl < S-1, dzh < nz-S-1
    # rank0 owns ports: seam >= 2 planes above the topmost port cell
    lo_b0, hi_b0 = max(hi + 3, dzl + 2), nz - dzh - 2
    if lo_b0 <= hi_b0:
        return min(max(mid, lo_b0), hi_b0), 0
    # rank1 owns ports: seam >= 2 planes below the lowest port cell
    lo_b1, hi_b1 = dzl + 2, min(lo - 2, nz - dzh - 2)
    if lo_b1 <= hi_b1:
        return min(max(mid, lo_b1), hi_b1), 1
    raise ValueError(
        f"no legal z-split: ports span k={lo}..{hi}, z-CPML {zpml}, "
        f"nz={nz} - no seam room above OR below the ports (extend the "
        f"air column)")


class DualBoardSolver:
    """FfdtdBoardSolver.solve() semantics on two GPUs over NVLink."""

    def __init__(self, geometry, lx, ly, lz, ports, fmax_hz,
                 devices=(0, 1), cpml_depth=None):
        from .ffdtd import load_lib
        from .ffdtd_solver import FfdtdBoardSolver
        lib = load_lib()
        assert hasattr(lib, "ff_ports_step_hook"), \
            "libffdtd predates the ports step hook - rebuild core"
        lib.ff_ports_step_hook.restype = ctypes.c_int
        lib.ff_ports_step_hook.argtypes = [ctypes.c_void_p,
                                           ctypes.c_float, ctypes.c_int]
        self.lib = lib
        self.devices = devices
        lx, ly, lz = (np.asarray(a, np.float64) for a in (lx, ly, lz))
        self.lines = [lx, ly, lz]

        # full-grid helper: shared setup pathway, its engine ctx unused
        self.helper = FfdtdBoardSolver(geometry, lx, ly, lz, ports,
                                       fmax_hz=fmax_hz)
        mat, eps, kap, port_cells = self.helper._prepare()
        kranges = [(min(pc[4], pc[13]), max(pc[5], pc[14]))
                   for pc in port_cells]
        d = (cpml_depth if cpml_depth is not None
             else self.helper.cpml_depth)   # match single-path profiles
        self.z_pad_planes = 0
        try:
            split, owner = choose_split(len(lz), kranges, zpml=(d, d))
        except ValueError:
            # stackup fills the z column (flat-board reality): pad
            # uniform air above until a rank0 seam fits - pure air +
            # CPML above the board leaves board physics unchanged
            hi = max(k[1] for k in kranges)
            pad = hi + d + 5 - len(lz)
            assert pad > 0
            dz = lz[-1] - lz[-2]
            lz = np.concatenate([lz, lz[-1] + dz * np.arange(1, pad + 1)])
            self.z_pad_planes = pad
            self.helper = FfdtdBoardSolver(geometry, lx, ly, list(lz),
                                           ports, fmax_hz=fmax_hz)
            mat, eps, kap, port_cells = self.helper._prepare()
            kranges = [(min(pc[4], pc[13]), max(pc[5], pc[14]))
                       for pc in port_cells]
            split, owner = choose_split(len(lz), kranges, zpml=(d, d))
        self.lines = [lx, ly, lz]           # possibly z-padded
        self.split, self.owner = split, owner
        if owner == 1:
            # ports live on rank1: global k -> rank1-local (ghost at 0)
            sh = split - 1
            port_cells = [pc[:4] + (pc[4] - sh, pc[5] - sh) + pc[6:13]
                          + (pc[13] - sh, pc[14] - sh, pc[15])
                          for pc in port_cells]
        self.port_cells = port_cells

        self.dual = DualSimCpml(len(lx), len(ly), len(lz),
                                devices=devices, split=split)
        self.dual.set_graded_global(self.lines)
        m3 = np.asarray(mat, np.uint8)          # [i, j, k]
        self.dual.set_materials_global(m3, np.asarray(eps, np.float32),
                                       np.asarray(kap, np.float32))
        self.dual.apply_cpml_global(self.lines, (d, d, d, d, d, d))
        self.ports = ports

    def solve(self, excite, nsteps=40000):
        lib, dual = self.lib, self.dual
        d0, d1 = self.devices
        d_own = self.devices[self.owner]
        ctx_own = (dual.s0 if self.owner == 0 else dual.s1).ctx
        _dev(d_own)
        keep = []
        pctx, freq = self.helper._attach_ports(
            lib, ctx_own, self.port_cells, excite, keep)
        src = self.helper.make_excitation(nsteps)
        none = ctypes.c_float(0.0)
        for t in range(nsteps):
            _dev(d0)
            assert lib.ff_yee3d_step_h(dual.s0.ctx) == 0
            _dev(d1)
            assert lib.ff_yee3d_step_h(dual.s1.ctx) == 0
            _dev(d0)
            assert lib.ff_yee3d_step_e(dual.s0.ctx, -1, -1, -1, -1,
                                       none) == 0
            _dev(d1)
            assert lib.ff_yee3d_step_e(dual.s1.ctx, -1, -1, -1, -1,
                                       none) == 0
            _dev(d0)
            assert lib.ff_yee3d_sync(dual.s0.ctx) == 0
            _dev(d1)
            assert lib.ff_yee3d_sync(dual.s1.ctx) == 0
            dual._exchange_e()
            _dev(d_own)
            assert lib.ff_ports_step_hook(pctx, float(src[t]), 1) == 0
        _dev(d0)
        assert lib.ff_yee3d_sync(dual.s0.ctx) == 0
        _dev(d1)
        assert lib.ff_yee3d_sync(dual.s1.ctx) == 0
        _dev(d_own)
        out = self.helper._extract(lib, pctx, freq, excite)
        lib.ff_ports_destroy(pctx)
        del keep
        return out

    def close(self):
        self.dual.close()
