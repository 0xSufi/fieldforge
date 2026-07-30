# SPDX-License-Identifier: Apache-2.0
"""Uniform-grid rooftop Galerkin fill for the shielded box (M3.2b).

Grid: Nx x Ny cells over the a x b box floor plan, dx = a/Nx. Metal
is a boolean cell mask at the stack interface. DOFs sit on interior
cell edges (staggered):
  x-rooftop: center (i dx, (j+1/2) dy), i in 0..Nx (i=0 and i=Nx are
    HALF rooftops attached to the side wall - current flows into the
    wall; by image theory their transform is half a full rooftop's);
  y-rooftop: center ((i+1/2) dx, j dy), j in 0..Ny likewise.
Basis transforms are separable and analytic:
  x-rooftop ~ cos(kx x_c) Fx(m) sin(ky y_c) Fy(n),
    Fx = dx sinc^2(kx dx/2)  (x1/2 for wall halves),
    Fy = dy sinc(ky dy/2);
  y-rooftop swaps roles (Gx = dx sinc(kx dx/2), Gy = dy sinc^2).
Galerkin matrix via modal sum: products of cos/sin at integer or
half-integer grid multiples collapse onto difference/sum lattices, so
each block needs one 2D cosine (or sine) kernel evaluated by GEMMs,
then gathered - O(modes * lattice) instead of O(modes * dofs^2).
Sign: Z I = V with Z_ba = -<B_b, E(B_a)>, V_b = <B_b, E_inc>.
Modes m,n up to km * max(Nx, Ny) (km ~ 8); the sinc^2 tails make the
sums absolutely convergent.
"""
from __future__ import annotations

import numpy as np

from .shielded import xp_of, z_pars


def _sinc(u):
    return np.sinc(u / np.pi)


def _to_dev(xp, a):
    return a if (xp is np or a is None) else xp.asarray(a)


_TILE = 4096          # gather rows per pass: bounds temp memory to
                      # O(_TILE x n) so the 24 GB GPU fits real
                      # boards (per-element ops - tiling is exact)


def _gather_xx(kc, ixa, jxa, wha, ixb, jxb, whb, out):
    """x-test/x-source block from the cosine table into `out`:
    difference/sum lattices computed on the fly (M3.5 - the cached
    n^2 index tables cost more memory than Z at real-board sizes)."""
    for r0 in range(0, int(ixa.shape[0]), _TILE):
        s = slice(r0, r0 + _TILE)
        di = abs(ixa[s, None] - ixb[None, :])
        si = ixa[s, None] + ixb[None, :]
        dj = abs(jxa[s, None] - jxb[None, :])
        sj = jxa[s, None] + jxb[None, :] + 1
        v = 0.25 * (kc[di, dj] - kc[di, sj]
                    + kc[si, dj] - kc[si, sj])
        out[s] = v * (wha[s, None] * whb[None, :])


def _gather_yy(kc, iya, jya, wha, iyb, jyb, whb, out):
    for r0 in range(0, int(iya.shape[0]), _TILE):
        s = slice(r0, r0 + _TILE)
        di = abs(iya[s, None] - iyb[None, :])
        si = iya[s, None] + iyb[None, :] + 1
        dj = abs(jya[s, None] - jyb[None, :])
        sj = jya[s, None] + jyb[None, :]
        v = 0.25 * (kc[di, dj] + kc[di, sj]
                    - kc[si, dj] - kc[si, sj])
        out[s] = v * (wha[s, None] * whb[None, :])


def _gather_xy(ks, ixa, jxa, wha, iyb, jyb, whb, xp, out):
    """x-test on A vs y-source on B from the sine table into `out`;
    uh[t] = t - 1/2 covers t >= 0, u < 0 maps to index 1 - u with a
    sign flip."""

    def shx(u):
        neg = u < 0
        sgn = xp.where(neg, -1.0, 1.0)
        return sgn, xp.where(neg, 1 - u, u)

    ia = iyb[None, :]
    ja = jyb[None, :]
    for r0 in range(0, int(ixa.shape[0]), _TILE):
        s = slice(r0, r0 + _TILE)
        ib = ixa[s, None]
        jb = jxa[s, None]
        s1, u1 = shx(ia + ib + 1)
        s2, u2 = shx(ia - ib + 1)
        t1, v1 = shx(ja + jb + 1)
        t2, v2 = shx(jb - ja + 1)
        v = 0.25 * (s1 * t1 * ks[u1, v1] + s1 * t2 * ks[u1, v2]
                    + s2 * t1 * ks[u2, v1] + s2 * t2 * ks[u2, v2])
        out[s] = v * (wha[s, None] * whb[None, :])


def dofs_from_mask(mask):
    """mask: (Nx, Ny) bool metal cells. Returns integer index arrays
    (ix, jx) for x-rooftops and (iy, jy) for y-rooftops. Interior
    edges need both flanking cells metal; wall edges (i=0 / i=Nx)
    need the single flanking cell metal (wall-attached half rooftop).
    """
    nx, ny = mask.shape
    ix, jx = [], []
    for i in range(nx + 1):
        left = mask[i - 1] if i > 0 else None
        right = mask[i] if i < nx else None
        for j in range(ny):
            ok = ((left is None or left[j]) and
                  (right is None or right[j]) and
                  not (left is None and right is None))
            if ok and (i == 0 or i == nx):
                ok = (left[j] if right is None else right[j])
            if ok:
                ix.append(i)
                jx.append(j)
    iy, jy = [], []
    for j in range(ny + 1):
        lo = mask[:, j - 1] if j > 0 else None
        hi = mask[:, j] if j < ny else None
        for i in range(nx):
            ok = ((lo is None or lo[i]) and (hi is None or hi[i]))
            if ok:
                iy.append(i)
                jy.append(j)
    return (np.array(ix, np.int32), np.array(jx, np.int32),
            np.array(iy, np.int32), np.array(jy, np.int32))


class RooftopZ:
    """Dense Galerkin Z over the DOFs of a metal mask.

    sigma (S/m) turns on conductor loss: the strip sheet gets the
    impedance-boundary Gram term (Zs/2) <B_m, B_n> - the /2 is the
    EQUAL TWO-FACE current split of a thin strip (total-current sheet
    sees the two face impedances in parallel; the FDTD v1 lesson:
    Zs(Jb+Jt)^2 overcounts, Zs(Jb^2+Jt^2) with Jb=Jt=J/2 is Zs/2 J^2)
    - and the floor/cover planes terminate their TL cascades with the
    full Leontovich Zs = Rs(1+j) instead of a PEC short. sigma=None
    leaves every code path bit-identical to the PEC solver."""

    def __init__(self, a, b, nx, ny, mask, stack, km=8, sigma=None):
        self.a, self.b, self.nx, self.ny = a, b, nx, ny
        self.stack = stack
        self.mask = mask
        self.km = km
        self.sigma = sigma
        (self.ix, self.jx, self.iy, self.jy) = dofs_from_mask(mask)
        self.nux = len(self.ix)
        self.nuy = len(self.iy)
        self.n = self.nux + self.nuy
        # half-weight for wall-attached x rooftops
        self.wx_half = np.where((self.ix == 0) | (self.ix == nx),
                                0.5, 1.0)
        self.wy_half = np.where((self.jy == 0) | (self.jy == ny),
                                0.5, 1.0)

    def _gram(self):
        """<B_m, B_n>: block-diagonal per polarization (x.y = 0),
        banded: self (2/3)dxdy (x wall halves), adjacent-in-line
        neighbor (1/6)dxdy (same value for half rooftops - the
        overlap integral is unchanged)."""
        dx, dy = self.a / self.nx, self.b / self.ny
        g = np.zeros((self.n, self.n))
        d = np.r_[(2.0 / 3.0) * self.wx_half,
                  (2.0 / 3.0) * self.wy_half] * dx * dy
        np.fill_diagonal(g, d)
        by_x = {(i, j): q for q, (i, j) in
                enumerate(zip(self.ix, self.jx))}
        for q, (i, j) in enumerate(zip(self.ix, self.jx)):
            r = by_x.get((i + 1, j))
            if r is not None:
                g[q, r] = g[r, q] = dx * dy / 6.0
        by_y = {(i, j): q for q, (i, j) in
                enumerate(zip(self.iy, self.jy))}
        for q, (i, j) in enumerate(zip(self.iy, self.jy)):
            r = by_y.get((i, j + 1))
            if r is not None:
                a, bq = self.nux + q, self.nux + r
                g[a, bq] = g[bq, a] = dx * dy / 6.0
        return g

    def _tables(self):
        """Frequency-INDEPENDENT tables, built once (item 3 sweeps):
        mode grids, sinc spectral prefactors, cos/sin GEMM tables.
        Level-independent (geometry only), so MultiRooftopZ shares
        one dict across levels. Gather index lattices are computed
        on the fly in the gathers (M3.5: cached n^2 index tables
        cost more memory than Z itself at real-board sizes)."""
        if getattr(self, "_tb", None) is not None:
            return self._tb
        a, b, nx, ny = self.a, self.b, self.nx, self.ny
        dx, dy = a / nx, b / ny
        mm = np.arange(0, self.km * nx + 1)
        nn = np.arange(0, self.km * ny + 1)
        kx = mm * np.pi / a
        ky = nn * np.pi / b
        em = np.where(mm == 0, 1.0, 2.0)
        en = np.where(nn == 0, 1.0, 2.0)
        kx2 = (kx * kx)[:, None]
        ky2 = (ky * ky)[None, :]
        krho2 = kx2 + ky2
        krho2[0, 0] = 1.0     # (0,0) never used: weights vanish
        fx = dx * _sinc(kx * dx / 2) ** 2
        fy = dy * _sinc(ky * dy / 2)
        gx = dx * _sinc(kx * dx / 2)
        gy = dy * _sinc(ky * dy / 2) ** 2
        # spectral prefactors (minus sign: Z = -<B, E(B)>)
        pre_xx = -(em[:, None] / a) * (2.0 / b) \
            * (fx ** 2)[:, None] * (fy ** 2)[None, :]
        pre_yy = -(2.0 / a) * (en[None, :] / b) \
            * (gx ** 2)[:, None] * (gy ** 2)[None, :]
        pre_xy = -(2.0 / a) * (en[None, :] / b) \
            * (fx * gx)[:, None] * (fy * gy)[None, :]
        # cosine kernel tables: Kc[r, s] = sum W cos(pi m r / nx)
        #   cos(pi n s / ny), r on 0..2nx, s on 0..2ny; sine tables
        #   on the half-integer lattice uh[t] = t - 1/2.
        r = np.arange(0, 2 * nx + 1)
        s = np.arange(0, 2 * ny + 1)
        cmr = np.cos(np.pi * np.outer(mm, r) / nx)
        cns = np.cos(np.pi * np.outer(nn, s) / ny)
        uh = (np.arange(0, 2 * nx + 2) - 0.5)
        vh = (np.arange(0, 2 * ny + 2) - 0.5)
        smu = np.sin(np.pi * np.outer(mm, uh) / nx)
        snv = np.sin(np.pi * np.outer(nn, vh) / ny)
        self._tb = dict(kx=kx, ky=ky, kx2=kx2, ky2=ky2, krho2=krho2,
                        pre_xx=pre_xx, pre_yy=pre_yy, pre_xy=pre_xy,
                        cmr=cmr, cns=cns, smu=smu, snv=snv)
        return self._tb

    def _tables_dev(self, xp):
        """_tables on the xp device (one transfer, cached)."""
        t = self._tables()
        if xp is np:
            return t
        if getattr(self, "_tbd", None) is None:
            self._tbd = {k: _to_dev(xp, v) for k, v in t.items()}
        return self._tbd

    def _dofs_dev(self, xp):
        """(ix, jx, iy, jy, wx_half, wy_half) on the xp device."""
        if xp is np:
            return (self.ix, self.jx, self.iy, self.jy,
                    self.wx_half, self.wy_half)
        if getattr(self, "_dofd", None) is None:
            self._dofd = tuple(
                _to_dev(xp, v) for v in
                (self.ix, self.jx, self.iy, self.jy,
                 self.wx_half, self.wy_half))
        return self._dofd

    def _gram_dev(self, xp):
        if getattr(self, "_gc", None) is None:
            self._gc = self._gram()
        if xp is np:
            return self._gc
        if getattr(self, "_gcd", None) is None:
            self._gcd = _to_dev(xp, self._gc)
        return self._gcd

    def assemble(self, freq, xp=np, t=None, out=None):
        if t is None:
            t = self._tables_dev(xp)
        krho2 = t["krho2"]
        if self.sigma is None:
            zs = None
            z_tm, z_te = z_pars(freq, krho2, self.stack)
        else:
            rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / self.sigma)
            zs = rs * (1 + 1j)
            z_tm, z_te = z_pars(freq, krho2, self.stack,
                                wall_zs=zs)
        kx2, ky2 = t["kx2"], t["ky2"]
        gxx = -(kx2 * z_tm + ky2 * z_te) / krho2
        gyy = -(ky2 * z_tm + kx2 * z_te) / krho2
        gxy = -(t["kx"][:, None] * t["ky"][None, :]) \
            * (z_tm - z_te) / krho2
        gxx[:, 0] = 0.0       # Jx has no n=0 modes
        gyy[0, :] = 0.0       # Jy has no m=0 modes
        gxy[0, :] = 0.0
        gxy[:, 0] = 0.0
        # pre_* carry the Z = -<B, E(B)> minus sign
        wxx = t["pre_xx"] * gxx
        wyy = t["pre_yy"] * gyy
        wxy = t["pre_xy"] * gxy
        kc_xx = t["cmr"].T @ wxx @ t["cns"]
        kc_yy = t["cmr"].T @ wyy @ t["cns"]
        ks_xy = t["smu"].T @ wxy @ t["snv"]
        ix, jx, iy, jy, wxh, wyh = self._dofs_dev(xp)
        z = out if out is not None \
            else xp.empty((self.n, self.n), complex)
        _gather_xx(kc_xx, ix, jx, wxh, ix, jx, wxh,
                   z[:self.nux, :self.nux])
        _gather_yy(kc_yy, iy, jy, wyh, iy, jy, wyh,
                   z[self.nux:, self.nux:])
        _gather_xy(ks_xy, ix, jx, wxh, iy, jy, wyh, xp,
                   z[:self.nux, self.nux:])
        z[self.nux:, :self.nux] = z[:self.nux, self.nux:].T
        if zs is not None:
            z += (zs / 2.0) * self._gram_dev(xp)
        return z

    def wall_port_rhs(self, side='x0'):
        """Delta-gap voltage V0=1 across a gap at a side wall. V_b =
        <B_b, E_gap> = V0 * B(wall) * dy = dy for each wall-attached
        half rooftop (peak 1 at the wall) - the M3.1 lesson: the
        basis-width factor lives in the RHS, and Zin = V0 / I_gap
        with I_gap = sum(I_b) * dy. Returns (V, port DOF indices)."""
        v = np.zeros(self.n)
        if side == 'x0':
            sel = np.where(self.ix == 0)[0]
        elif side == 'xa':
            sel = np.where(self.ix == self.nx)[0]
        else:
            raise ValueError(side)
        v[sel] = self.b / self.ny
        return v, sel

    def port_current(self, i_sol, sel):
        """Gap current: half-rooftop peaks (surface density, A/m)
        times the cell width dy."""
        return np.sum(i_sol[sel]) * (self.b / self.ny)


class MultiRooftopZ:
    """Block-structured Z over several metal levels sharing one grid
    (M3.3b). levels = ordered [(iface, mask), ...]; each level's
    diagonal block IS the single-level RooftopZ assemble (bit
    identical - delegated), cross blocks use the transfer
    immittances z_transfer(iface_i, iface_j) with the same spectral
    prefactors and GEMM tables (shared grid => shared transforms).
    DOF layout: [level0 x, level0 y, level1 x, level1 y, ...]."""

    def __init__(self, a, b, nx, ny, levels, stack, km=8,
                 sigma=None):
        from .shielded import Stack
        self.a, self.b, self.nx, self.ny = a, b, nx, ny
        self.stack = stack
        self.km = km
        self.sigma = sigma
        self.ifaces = [l[0] for l in levels]
        self.rz = [RooftopZ(a, b, nx, ny, mask,
                            Stack(stack.layers, iface), km=km,
                            sigma=sigma)
                   for iface, mask in levels]
        self.off = np.cumsum([0] + [r.n for r in self.rz])
        self.n = int(self.off[-1])

    def _cross(self, freq, ra, rb, ifa, ifb, t, xp=np):
        """Cross block (rows = level A DOFs, cols = level B DOFs)."""
        from .shielded import z_pars, z_transfer  # noqa: F401
        if self.sigma is None:
            wall_zs = 0.0
        else:
            rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / self.sigma)
            wall_zs = rs * (1 + 1j)
        krho2 = t["krho2"]
        z_tm, z_te = z_transfer(freq, krho2, self.stack, ifa, ifb,
                                wall_zs=wall_zs)
        kx2, ky2 = t["kx2"], t["ky2"]
        gxx = -(kx2 * z_tm + ky2 * z_te) / krho2
        gyy = -(ky2 * z_tm + kx2 * z_te) / krho2
        gxy = -(t["kx"][:, None] * t["ky"][None, :]) \
            * (z_tm - z_te) / krho2
        gxx[:, 0] = 0.0
        gyy[0, :] = 0.0
        gxy[0, :] = 0.0
        gxy[:, 0] = 0.0
        kc_xx = t["cmr"].T @ (t["pre_xx"] * gxx) @ t["cns"]
        kc_yy = t["cmr"].T @ (t["pre_yy"] * gyy) @ t["cns"]
        ks_xy = t["smu"].T @ (t["pre_xy"] * gxy) @ t["snv"]
        da = ra._dofs_dev(xp)
        db = rb._dofs_dev(xp)
        z = xp.empty((ra.n, rb.n), complex)
        _gather_xx(kc_xx, da[0], da[1], da[4], db[0], db[1], db[4],
                   z[:ra.nux, :rb.nux])
        _gather_yy(kc_yy, da[2], da[3], da[5], db[2], db[3], db[5],
                   z[ra.nux:, rb.nux:])
        _gather_xy(ks_xy, da[0], da[1], da[4], db[2], db[3], db[5],
                   xp, z[:ra.nux, rb.nux:])
        # y-test on A vs x-source on B: reciprocity = transpose of
        # the x-test-on-B vs y-source-on-A block (same kernel: the
        # transfer immittance is symmetric in the levels)
        yx = xp.empty((rb.nux, ra.n - ra.nux), complex)
        _gather_xy(ks_xy, db[0], db[1], db[4], da[2], da[3], da[5],
                   xp, yx)
        z[ra.nux:, :rb.nux] = yx.T
        return z

    def assemble(self, freq, xp=np, out=None):
        z = out if out is not None \
            else xp.zeros((self.n, self.n), complex)
        t = self.rz[0]._tables_dev(xp)
        for q, r in enumerate(self.rz):
            o = self.off[q]
            r.assemble(freq, xp=xp, t=t, out=z[o:o + r.n, o:o + r.n])
        for qa in range(len(self.rz)):
            for qb in range(qa + 1, len(self.rz)):
                blk = self._cross(freq, self.rz[qa], self.rz[qb],
                                  self.ifaces[qa], self.ifaces[qb],
                                  t, xp=xp)
                oa, ob = self.off[qa], self.off[qb]
                z[oa:oa + self.rz[qa].n, ob:ob + self.rz[qb].n] = blk
                z[ob:ob + self.rz[qb].n, oa:oa + self.rz[qa].n] = \
                    blk.T
        return z

    def wall_port_rhs(self, side='x0', level=0):
        v = np.zeros(self.n)
        vl, sel = self.rz[level].wall_port_rhs(side)
        o = self.off[level]
        v[o:o + self.rz[level].n] = vl
        return v, sel + o

    def port_current(self, i_sol, sel):
        return np.sum(i_sol[sel]) * (self.b / self.ny)
