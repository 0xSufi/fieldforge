# SPDX-License-Identifier: Apache-2.0
"""Dual-GPU board solves (P1.3 item 2; P2: axis-agnostic split).

Composes the ports lane's FfdtdBoardSolver setup pathway (_prepare /
_attach_ports / _extract, shared since the lane adoption) with
DualSimCpml:
  - _prepare() runs ONCE on the full grid: materials volume WITH the
    port resistor columns painted in, plus ctx-independent port cell
    descriptors,
  - choose_axis_split picks the SPLIT AXIS and seam: most-balanced
    legal seam over x/y/z given every port's footprint on that axis
    (flat boards land on x or y - nx 568 vs nz 55 on the Jetson grids;
    the forced 47/13 z-split capped dual at 1.277x),
  - ports attach whole to the owning rank's engine context, indices
    shifted rank-local on the split axis,
  - per step: H phase both ranks -> E phase both -> sync -> E-halo
    exchange -> ff_ports_step_hook(pctx, src[t], 1) on the owner,
    exactly the ff_ports_run body with the engine step swapped for the
    dual loop.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .multi_gpu import DualSimCpml, _dev

# port_cells tuple layout (see FfdtdBoardSolver._prepare):
# (mi, mj, i, j, k_lo, k_hi, r_norm, dz_cells, flux_w, paxis, a_loop,
#  p0, p1, k0, k1, sign)


def _footprint(pc, axis):
    """(lo, hi) index interval this port occupies on `axis`."""
    (mi, mj, i, j, k_lo, k_hi, _r, _dz, _fw, paxis, a_loop,
     p0, p1, k0, k1, _s) = pc
    if axis == 2:
        return min(k_lo, k0), max(k_hi, k1)
    if axis == 0:
        xs = [i, mi] + ([p0, p1] if paxis == 1 else [])
        return min(xs), max(xs)
    ys = [j, mj] + ([p0, p1] if paxis == 0 else [])
    return min(ys), max(ys)


def _shift_cell(pc, axis, sh):
    """Shift a port-cell tuple's `axis` indices by -sh (rank1-local)."""
    (mi, mj, i, j, k_lo, k_hi, r, dz, fw, paxis, a_loop,
     p0, p1, k0, k1, s) = pc
    if axis == 2:
        return (mi, mj, i, j, k_lo - sh, k_hi - sh, r, dz, fw, paxis,
                a_loop, p0, p1, k0 - sh, k1 - sh, s)
    if axis == 0:
        al = a_loop - sh if paxis == 0 else a_loop
        pp = (p0 - sh, p1 - sh) if paxis == 1 else (p0, p1)
        return (mi - sh, mj, i - sh, j, k_lo, k_hi, r, dz, fw, paxis,
                al, pp[0], pp[1], k0, k1, s)
    al = a_loop - sh if paxis == 1 else a_loop
    pp = (p0 - sh, p1 - sh) if paxis == 0 else (p0, p1)
    return (mi, mj - sh, i, j - sh, k_lo, k_hi, r, dz, fw, paxis,
            al, pp[0], pp[1], k0, k1, s)


def _axis_options(n_ax, lo, hi, d):
    """Legal (split, owner, balance) candidates on one axis. Seam needs
    2 planes clear of every port cell and the CPML clearances of
    apply_cpml_global (d < S-1, d < n-S-1)."""
    out = []
    mid = n_ax // 2
    lo_b0, hi_b0 = max(hi + 3, d + 2), n_ax - d - 2
    if lo_b0 <= hi_b0:
        s = min(max(mid, lo_b0), hi_b0)
        out.append((s, 0, min(s, n_ax - s) / n_ax))
    lo_b1, hi_b1 = d + 2, min(lo - 2, n_ax - d - 2)
    if lo_b1 <= hi_b1:
        s = min(max(mid, lo_b1), hi_b1)
        out.append((s, 1, min(s, n_ax - s) / n_ax))
    return out


def choose_axis_split(dims, port_cells, pml_depth):
    """Best (axis, split, owner) over x/y/z: the most balanced legal
    seam, all ports whole on one rank. Raises with per-axis reasons
    when no axis works."""
    best = None
    reasons = []
    for ax in (0, 1, 2):
        fps = [_footprint(pc, ax) for pc in port_cells]
        lo = min(f[0] for f in fps)
        hi = max(f[1] for f in fps)
        opts = _axis_options(dims[ax], lo, hi, pml_depth)
        if not opts:
            reasons.append(f"axis {ax}: ports span {lo}..{hi} of "
                           f"{dims[ax]}, no legal seam")
            continue
        for s, owner, bal in opts:
            if best is None or bal > best[3]:
                best = (ax, s, owner, bal)
    if best is None:
        raise ValueError("no legal split on any axis: "
                         + "; ".join(reasons))
    return best[0], best[1], best[2]


def choose_split(nz, port_k_ranges, prefer=None, zpml=(12, 12)):
    """Back-compat z-only helper (tests, external callers)."""
    lo = min(k[0] for k in port_k_ranges)
    hi = max(k[1] for k in port_k_ranges)
    opts = _axis_options(nz, lo, hi, max(zpml))
    if not opts:
        raise ValueError(
            f"no legal z-split: ports span k={lo}..{hi}, z-CPML {zpml}, "
            f"nz={nz} - no seam room above OR below the ports (extend "
            f"the air column)")
    best = max(opts, key=lambda o: o[2])
    return best[0], best[1]


class DualBoardSolver:
    """FfdtdBoardSolver.solve() semantics on two GPUs over NVLink."""

    def __init__(self, geometry, lx, ly, lz, ports, fmax_hz,
                 devices=(0, 1), cpml_depth=None, axis=None):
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

        # full-grid helper: shared setup pathway, its engine ctx unused
        self.helper = FfdtdBoardSolver(geometry, lx, ly, lz, ports,
                                       fmax_hz=fmax_hz)
        mat, eps, kap, port_cells = self.helper._prepare()
        d = (cpml_depth if cpml_depth is not None
             else self.helper.cpml_depth)   # match single-path profiles
        dims = (len(lx), len(ly), len(lz))
        self.z_pad_planes = 0
        try:
            if axis is not None:
                fps = [_footprint(pc, axis) for pc in port_cells]
                lo = min(f[0] for f in fps)
                hi = max(f[1] for f in fps)
                opts = _axis_options(dims[axis], lo, hi, d)
                if not opts:
                    raise ValueError(f"forced axis {axis}: no legal seam")
                split, owner, _ = max(opts, key=lambda o: o[2])
                ax = axis
            else:
                ax, split, owner = choose_axis_split(dims, port_cells, d)
        except ValueError:
            # every axis blocked (tiny grids): pad uniform air above in
            # z - pure air + CPML above the board leaves board physics
            # unchanged - and retry (z seam above the ports always fits)
            hi = max(_footprint(pc, 2)[1] for pc in port_cells)
            pad = hi + d + 5 - len(lz)
            assert pad > 0
            dz = lz[-1] - lz[-2]
            lz = np.concatenate([lz, lz[-1] + dz * np.arange(1, pad + 1)])
            self.z_pad_planes = pad
            self.helper = FfdtdBoardSolver(geometry, lx, ly, list(lz),
                                           ports, fmax_hz=fmax_hz)
            mat, eps, kap, port_cells = self.helper._prepare()
            dims = (len(lx), len(ly), len(lz))
            ax, split, owner = choose_axis_split(dims, port_cells, d)
        self.lines = [lx, ly, lz]           # possibly z-padded
        self.axis, self.split, self.owner = ax, split, owner
        if owner == 1:
            sh = split - 1                  # global -> rank1-local
            port_cells = [_shift_cell(pc, ax, sh) for pc in port_cells]
        self.port_cells = port_cells

        self.dual = DualSimCpml(*dims, devices=devices, split=split,
                                axis=ax)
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
