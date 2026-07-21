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
from .ffdtd_solver import FfdtdBoardSolver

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


def _partition(port_cells, axis, split):
    """(rank0_idx, rank1_idx) or None if any port straddles the seam
    margin (each port needs 2 clear planes on its own side)."""
    r0, r1 = [], []
    for q, pc in enumerate(port_cells):
        lo, hi = _footprint(pc, axis)
        if hi <= split - 2:
            r0.append(q)
        elif lo >= split + 1:
            r1.append(q)
        else:
            return None
    return r0, r1


def choose_axis_split(dims, port_cells, pml_depth):
    """Best (axis, split) over x/y/z: the most balanced seam such that
    every port lands WHOLE on one rank - ports may live on BOTH ranks.
    Through-lines put ports at both ends, which forbids any balanced
    single-owner seam (the Jetson bench measured 495/73 planes, 1.21x
    under the old all-on-one-rank rule). Raises with per-axis reasons
    when no axis works."""
    d = pml_depth
    best = None
    reasons = []
    for ax in (0, 1, 2):
        n_ax = dims[ax]
        cand = None
        for s in range(d + 2, n_ax - d - 1):
            if _partition(port_cells, ax, s) is None:
                continue
            bal = min(s, n_ax - s) / n_ax
            if cand is None or bal > cand[1]:
                cand = (s, bal)
        if cand is None:
            reasons.append(f"axis {ax}: no seam clears every port "
                           f"(n={n_ax})")
            continue
        if best is None or cand[1] > best[2]:
            best = (ax, cand[0], cand[1])
    if best is None:
        raise ValueError("no legal split on any axis: "
                         + "; ".join(reasons))
    return best[0], best[1]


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
                n_ax = dims[axis]
                cand = None
                for sp in range(d + 2, n_ax - d - 1):
                    if _partition(port_cells, axis, sp) is None:
                        continue
                    bal = min(sp, n_ax - sp) / n_ax
                    if cand is None or bal > cand[1]:
                        cand = (sp, bal)
                if cand is None:
                    raise ValueError(f"forced axis {axis}: no legal seam")
                ax, split = axis, cand[0]
            else:
                ax, split = choose_axis_split(dims, port_cells, d)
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
            ax, split = choose_axis_split(dims, port_cells, d)
        self.lines = [lx, ly, lz]           # possibly z-padded
        self.axis, self.split = ax, split
        r0, r1 = _partition(port_cells, ax, split)
        sh = split - 1                      # global -> rank1-local
        # per-rank (port_cells, GpuPorts) - through-lines put one port
        # per rank; single-sided layouts leave one side empty
        self.rank_ports = []
        for rank, idxs in ((0, r0), (1, r1)):
            if not idxs:
                continue
            cells = [port_cells[q] if rank == 0
                     else _shift_cell(port_cells[q], ax, sh)
                     for q in idxs]
            gps = [ports[q] for q in idxs]
            self.rank_ports.append((rank, cells, gps))

        self.dual = DualSimCpml(*dims, devices=devices, split=split,
                                axis=ax)
        self.dual.set_graded_global(self.lines)
        m3 = np.asarray(mat, np.uint8)          # [i, j, k]
        self.dual.set_materials_global(m3, np.asarray(eps, np.float32),
                                       np.asarray(kap, np.float32))
        self.dual.apply_cpml_global(self.lines, (d, d, d, d, d, d))
        self.ports = ports

    def solve(self, excite, nsteps=40000, conductor_sigma=None,
              edge_gamma=3.35, dispersion=False):
        """conductor_sigma/dispersion compose the SIBC and Debye hooks
        PER RANK (masks sliced to each rank's slab; sheet cells within
        2 planes of the seam are EXCLUDED from SIBC - edge columns must
        not straddle it - a documented v0 approximation)."""
        lib, dual = self.lib, self.dual
        d0, d1 = self.devices
        subs = (dual.s0, dual.s1)
        keep = []
        rank_hooks = [None, None]
        rank_debyes = [[], []]
        if conductor_sigma is not None or dispersion:
            from types import SimpleNamespace
            mat, eps, kap, _pc = self.helper._prepare()
            plan = (self.helper._plan_debye(list(eps), list(kap))
                    if dispersion else [])
            m3 = np.asarray(mat, np.uint8)
            S, ax = self.split, self.axis
            from .multi_gpu import _axslice
            sl0 = _axslice(ax, slice(None, S + 1))
            sl1 = _axslice(ax, slice(S - 1, None))
            for rank, (sub, sl, cut) in enumerate((
                    (dual.s0, sl0, (S - 2, S + 1)),
                    (dual.s1, sl1, (0, 3)))):
                _dev(self.devices[rank])
                mloc = np.ascontiguousarray(m3[sl])
                # seam margin applies ONLY to the v3 edge context (its
                # columns must not straddle the seam); pin/damp are
                # cell-local and cover the full slab - a blanket
                # exclusion measured 0.0615 dB dual-vs-single
                emask = np.ones(mloc.shape, bool)
                exc = [slice(None)] * 3
                exc[ax] = slice(cut[0], cut[1])
                emask[tuple(exc)] = False
                if conductor_sigma is not None:
                    shim_h = SimpleNamespace(
                        geometry=self.helper.geometry,
                        lz=self.helper.lz, t=self.helper.t,
                        lib=lib)
                    try:
                        rank_hooks[rank] = FfdtdBoardSolver._make_sibc(
                            self.helper, sub.ctx, mloc, eps,
                            conductor_sigma, edge_gamma,
                            edge_mask=emask)
                    except AssertionError:
                        rank_hooks[rank] = None   # no sheets on rank
                if dispersion and ax != 2:
                    from .ffdtd_debye import DebyeGPU
                    shim = SimpleNamespace(lib=lib, ctx=sub.ctx)
                    rank_debyes[rank] = [
                        DebyeGPU(shim, self.helper.t, fit, z0, z1, mi)
                        for fit, z0, z1, mi in plan]
            for fn in ("ff_sibc_apply", "ff_sibc2_apply",
                       "ff_sibc3_apply"):
                getattr(lib, fn).restype = ctypes.c_int
        attached = []                   # (dev, pctx, gps)
        freq = None
        for rank, cells, gps in self.rank_ports:
            _dev(self.devices[rank])
            pctx, freq = self.helper._attach_ports(
                lib, subs[rank].ctx, cells, excite, keep, ports=gps)
            attached.append((self.devices[rank], pctx, gps))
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
            for rank in (0, 1):
                if rank_hooks[rank] or rank_debyes[rank]:
                    _dev(self.devices[rank])
                for d_ in rank_debyes[rank]:
                    d_.post()
                h = rank_hooks[rank]
                if h is not None:
                    assert lib.ff_sibc2_apply(h["damp"].ctx) == 0
                    assert lib.ff_sibc3_apply(h["edge"].ctx) == 0
                    assert lib.ff_sibc_apply(h["pin"].ctx) == 0
            sv = float(src[t])
            for dev, pctx, _g in attached:
                _dev(dev)
                assert lib.ff_ports_step_hook(pctx, sv, 1) == 0
        _dev(d0)
        assert lib.ff_yee3d_sync(dual.s0.ctx) == 0
        _dev(d1)
        assert lib.ff_yee3d_sync(dual.s1.ctx) == 0
        for rank in (0, 1):
            h = rank_hooks[rank]
            if h is not None:
                _dev(self.devices[rank])
                for v in h.values():
                    v.close()
        out = {"freq_hz": freq, "ports": {}, "excited": excite}
        for dev, pctx, gps in attached:
            _dev(dev)
            part = self.helper._extract(lib, pctx, freq, excite,
                                        ports=gps)
            out["ports"].update(part["ports"])
            lib.ff_ports_destroy(pctx)
        del keep
        return out

    def close(self):
        self.dual.close()
