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


def _free_pool(xp):
    """Return the cupy pool's free blocks to CUDA. Multi-level
    big-grid assembly cycles through 300 MB fold arrays, 60 MB
    sub-chunks and 400 MB gather tiles - without defragmentation
    the retained free lists exhaust 24 GB while holding plenty of
    'free' bytes (convicted on jetson_can, 4 levels)."""
    if xp is not np:
        xp.get_default_memory_pool().free_all_blocks()


_TILE = 4096          # gather rows per pass: bounds temp memory to
                      # O(_TILE x n) so the 24 GB GPU fits real
                      # boards (per-element ops - tiling is exact)

_CHUNK_MODES = 16 << 20   # m-chunk the spectral stage above this
                          # mode count, GPU only (M3.6: jetson_can
                          # carries a 307M-mode grid ~ 49 GB of
                          # full-grid arrays; the CPU/small path
                          # stays single-pass and bit-identical)


def _kc_tables(t, xp, gfun):
    """kc_xx, kc_yy, ks_xy from per-mode immittances. gfun(krho2
    rows, row-slice) -> (z_tm, z_te). One pass on numpy or small
    grids (bit-identical to M3.5); on the GPU above _CHUNK_MODES
    the m-axis is chunked with partial GEMM accumulation
    (P += cmr[sl].T @ w[sl]; the trailing @ cns after the sum) so
    live memory is O(chunk x N + lattice x N), not O(M x N)."""
    m_n = t["kx"].shape[0]
    n_n = t["ky"].shape[0]
    if xp is np or m_n * n_n <= _CHUNK_MODES:
        krho2 = t["krho2"]
        z_tm, z_te = gfun(krho2, slice(None))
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
        kc_xx = t["cmr"].T @ (t["pre_xx"] * gxx) @ t["cns"]
        kc_yy = t["cmr"].T @ (t["pre_yy"] * gyy) @ t["cns"]
        ks_xy = t["smu"].T @ (t["pre_xy"] * gxy) @ t["snv"]
        return kc_xx, kc_yy, ks_xy
    # Fold path: the transform tables are periodic in the MODE
    # index - cmr/cns repeat every 2nx/2ny rows exactly, smu/snv
    # repeat with alternating sign (sin picks up (-1)^k across a
    # 2nx block: sin(x + 2pi k(u-1/2)) = (-1)^k sin(x)). So the
    # m- and n-sums FOLD onto one period in complex128 (pure adds,
    # exact reassociation - a c64 GEMM here loses 1e-3-class
    # accuracy to modal cancellation, convicted on cp_main_cv_a),
    # and the remaining GEMMs are lattice-sized. Chunks align to
    # the 2nx fold period.
    two_nx = t["cmr2"].shape[0]
    two_ny = t["cns2"].shape[0]
    wxx_f = xp.zeros((two_nx, two_ny), complex)
    wyy_f = xp.zeros((two_nx, two_ny), complex)
    wxy_f = xp.zeros((two_nx, two_ny), complex)
    ky2 = t["ky2"]

    def nfold(w, alt):
        out = xp.zeros((w.shape[0], two_ny), complex)
        for k0 in range(0, w.shape[1], two_ny):
            blk = w[:, k0:k0 + two_ny]
            if alt and (k0 // two_ny) % 2:
                out[:, :blk.shape[1]] -= blk
            else:
                out[:, :blk.shape[1]] += blk
        return out

    # sub-chunk within each fold block: the m-fold sign depends
    # only on the block index kb, so sub-rows land at their block
    # offset with the same sign - keeps ~10 live arrays at
    # O(sub x N), not O(2nx x N). krho2 and the pre_* tables are
    # rebuilt per sub-chunk from their separable factors (the
    # full-grid arrays never exist on the device).
    sub = max(1, (64 << 20) // (16 * n_n))
    for kb, b0 in enumerate(range(0, m_n, two_nx)):
        bend = min(b0 + two_nx, m_n)
        for m0 in range(b0, bend, sub):
            sl = slice(m0, min(m0 + sub, bend))
            rem = m0 - b0
            kx2 = t["kx2"][sl]
            kr = kx2 + ky2
            if m0 == 0:
                kr[0, 0] = 1.0    # (0,0) never used: weights vanish
            z_tm, z_te = gfun(kr, sl)
            gxx = -(kx2 * z_tm + ky2 * z_te) / kr
            gyy = -(ky2 * z_tm + kx2 * z_te) / kr
            gxy = -(t["kx"][sl, None] * t["ky"][None, :]) \
                * (z_tm - z_te) / kr
            del z_tm, z_te, kr
            gxx[:, 0] = 0.0
            if m0 == 0:
                gyy[0, :] = 0.0
                gxy[0, :] = 0.0
            gxy[:, 0] = 0.0
            nr = gxx.shape[0]
            wxx_f[rem:rem + nr] += nfold(
                t["pxx_m"][sl, None] * t["pxx_n"][None, :] * gxx,
                False)
            del gxx
            wyy_f[rem:rem + nr] += nfold(
                t["pyy_m"][sl, None] * t["pyy_n"][None, :] * gyy,
                False)
            del gyy
            wxy = t["pxy_m"][sl, None] * t["pxy_n"][None, :] * gxy
            del gxy
            if kb % 2:
                wxy_f[rem:rem + nr] -= nfold(wxy, True)
            else:
                wxy_f[rem:rem + nr] += nfold(wxy, True)
            del wxy
    kc_xx = t["cmr2"].T @ wxx_f @ t["cns2"]
    kc_yy = t["cmr2"].T @ wyy_f @ t["cns2"]
    ks_xy = t["smu2"].T @ wxy_f @ t["snv2"]
    return kc_xx, kc_yy, ks_xy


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
        self.rough = None       # K(f) multiplier on Zs (p40 K1)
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

    def _gram_coo(self):
        """(rows, cols, vals) of the SPARSE Gram - same entries as
        _gram (diag 2/3 dxdy x half-weight, in-line neighbor
        dxdy/6), but buildable at spectral scale where the dense
        n x n Gram is impossible (p40 K3 strip loss)."""
        dx, dy = self.a / self.nx, self.b / self.ny
        rows = list(range(self.n))
        cols = list(range(self.n))
        vals = list(np.r_[(2.0 / 3.0) * self.wx_half,
                          (2.0 / 3.0) * self.wy_half] * dx * dy)
        by_x = {(i, j): q for q, (i, j) in
                enumerate(zip(self.ix, self.jx))}
        for q, (i, j) in enumerate(zip(self.ix, self.jx)):
            r = by_x.get((i + 1, j))
            if r is not None:
                rows += [q, r]
                cols += [r, q]
                vals += [dx * dy / 6.0] * 2
        by_y = {(i, j): q for q, (i, j) in
                enumerate(zip(self.iy, self.jy))}
        for q, (i, j) in enumerate(zip(self.iy, self.jy)):
            r = by_y.get((i, j + 1))
            if r is not None:
                a, bq = self.nux + q, self.nux + r
                rows += [a, bq]
                cols += [bq, a]
                vals += [dx * dy / 6.0] * 2
        return (np.array(rows, np.int64), np.array(cols, np.int64),
                np.array(vals, float))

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
                        cmr=cmr, cns=cns, smu=smu, snv=snv,
                        # separable factors of the pre_* tables and
                        # krho2 (M3.6): the chunked fold path builds
                        # slices from these on the fly instead of
                        # holding 4 full-grid arrays on the GPU
                        pxx_m=-(em / a) * fx ** 2,
                        pxx_n=(2.0 / b) * fy ** 2,
                        pyy_m=(2.0 / a) * gx ** 2,
                        pyy_n=-(en / b) * gy ** 2,
                        pxy_m=(2.0 / a) * fx * gx,
                        pxy_n=-(en / b) * fy * gy)
        return self._tb

    def _tables_dev(self, xp, full=False):
        """_tables on the xp device (one transfer, cached). Above
        _CHUNK_MODES only the separable factors and one fold
        period of the transform tables go to the device - the
        full-grid krho2/pre_* alone are ~10 GB on a
        board-spanning net (convicted on jetson_can).
        full=True forces the complete tables regardless (p40 K5:
        the SPECTRAL operator needs the full cos/sin transforms;
        its per-array cost is O(modes) not O(modes x lattice), so
        ~30M-mode grids fit in ~2 GB where the dense fill's fold
        path was built for the 300M+ regime). Cached separately."""
        t = self._tables()
        if xp is np:
            return t
        if full and t["krho2"].size > _CHUNK_MODES:
            if getattr(self, "_tbd_full", None) is None:
                self._tbd_full = {k: _to_dev(xp, v)
                                  for k, v in t.items()}
            return self._tbd_full
        if getattr(self, "_tbd", None) is None:
            if t["krho2"].size <= _CHUNK_MODES:
                self._tbd = {k: _to_dev(xp, v)
                             for k, v in t.items()}
            else:
                two_nx = t["cmr"].shape[1] - 1
                two_ny = t["cns"].shape[1] - 1
                keep = ("kx", "ky", "kx2", "ky2", "pxx_m",
                        "pxx_n", "pyy_m", "pyy_n", "pxy_m",
                        "pxy_n")
                d = {k: _to_dev(xp, t[k]) for k in keep}
                d["cmr2"] = _to_dev(xp, t["cmr"][:two_nx])
                d["cns2"] = _to_dev(xp, t["cns"][:two_ny])
                d["smu2"] = _to_dev(xp, t["smu"][:two_nx])
                d["snv2"] = _to_dev(xp, t["snv"][:two_ny])
                d["big"] = True
                self._tbd = d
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

    def set_stack(self, stack):
        """Swap the dielectric stack (per-frequency dispersive eps,
        p40 K1). The cached tables are geometry-only, so nothing
        else invalidates; the layer thicknesses must not change."""
        from .shielded import Stack
        self.stack = Stack(stack.layers, self.stack.iface)

    def assemble(self, freq, xp=np, t=None, out=None):
        if t is None:
            t = self._tables_dev(xp)
        if self.sigma is None:
            zs = None
        else:
            rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / self.sigma)
            zs = rs * (1 + 1j)
            rough = getattr(self, "rough", None)
            if rough is not None:      # roughness K(f) on full Zs
                zs = zs * float(rough(freq))

        def gfun(kr, sl):
            return z_pars(freq, kr, self.stack,
                          wall_zs=0.0 if zs is None else zs)

        kc_xx, kc_yy, ks_xy = _kc_tables(t, xp, gfun)
        ix, jx, iy, jy, wxh, wyh = self._dofs_dev(xp)
        z = out if out is not None \
            else xp.empty((self.n, self.n), complex)
        _gather_xx(kc_xx, ix, jx, wxh, ix, jx, wxh,
                   z[:self.nux, :self.nux])
        _gather_yy(kc_yy, iy, jy, wyh, iy, jy, wyh,
                   z[self.nux:, self.nux:])
        _gather_xy(ks_xy, ix, jx, wxh, iy, jy, wyh, xp,
                   z[:self.nux, self.nux:])
        # strip-wise transpose copy: the one-shot .T assignment
        # materializes an nux x nuy temp (8.5 GB at 32.6k DOFs -
        # OOM'd the 24 GB hostlu fill, p40 K5); strips bound it
        for c0 in range(0, self.nux, 2048):
            c1 = min(c0 + 2048, self.nux)
            z[self.nux:, c0:c1] = z[c0:c1, self.nux:].T
        if zs is not None:
            # sparse scatter-add of the (Zs/2) strip Gram: the
            # dense n^2 Gram upload was 8.5 GB at 32.6k DOFs
            # (convicted OOM, p40 K5); (rows, cols) pairs are
            # unique so fancy += is exact, and the skipped
            # entries only ever added 0.0 - bit-identical
            if getattr(self, "_gco", None) is None:
                self._gco = self._gram_coo()
            rr, cc, vv = self._gco
            z[_to_dev(xp, rr), _to_dev(xp, cc)] += \
                (zs / 2.0) * _to_dev(xp, vv)
        return z

    def wall_port_rhs(self, side='x0', ysel=None):
        """Delta-gap voltage V0=1 across a gap at a side wall. V_b =
        <B_b, E_gap> = V0 * B(wall) * dy = dy for each wall-attached
        half rooftop (peak 1 at the wall) - the M3.1 lesson: the
        basis-width factor lives in the RHS, and Zin = V0 / I_gap
        with I_gap = sum(I_b) * dy. ysel = (j0, j1) restricts the
        gap to cell rows j0 <= jx < j1 (M3.7: several independent
        ports on one wall, e.g. a branch-line coupler). Returns
        (V, port DOF indices)."""
        v = np.zeros(self.n)
        if side == 'x0':
            m = self.ix == 0
        elif side == 'xa':
            m = self.ix == self.nx
        else:
            raise ValueError(side)
        if ysel is not None:
            m = m & (self.jx >= ysel[0]) & (self.jx < ysel[1])
        sel = np.where(m)[0]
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
        self.rough = None       # K(f) multiplier on Zs (p40 K1)

    def set_stack(self, stack):
        """Swap the dielectric stack on every level (per-frequency
        dispersive eps, p40 K1). Thicknesses must not change."""
        from .shielded import Stack
        self.stack = Stack(stack.layers, self.stack.iface)
        for iface, r in zip(self.ifaces, self.rz):
            r.stack = Stack(stack.layers, iface)

    def set_rough(self, k_fn):
        """Roughness K(f) on this model and every level."""
        self.rough = k_fn
        for r in self.rz:
            r.rough = k_fn

    def _cross(self, freq, ra, rb, ifa, ifb, t, xp=np):
        """Cross block (rows = level A DOFs, cols = level B DOFs)."""
        from .shielded import z_transfer
        if self.sigma is None:
            wall_zs = 0.0
        else:
            rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / self.sigma)
            wall_zs = rs * (1 + 1j)
            rough = getattr(self, "rough", None)
            if rough is not None:
                wall_zs = wall_zs * float(rough(freq))

        def gfun(kr, sl):
            return z_transfer(freq, kr, self.stack, ifa, ifb,
                              wall_zs=wall_zs)

        kc_xx, kc_yy, ks_xy = _kc_tables(t, xp, gfun)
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
            _free_pool(xp)
        for qa in range(len(self.rz)):
            for qb in range(qa + 1, len(self.rz)):
                blk = self._cross(freq, self.rz[qa], self.rz[qb],
                                  self.ifaces[qa], self.ifaces[qb],
                                  t, xp=xp)
                oa, ob = self.off[qa], self.off[qb]
                z[oa:oa + self.rz[qa].n, ob:ob + self.rz[qb].n] = blk
                z[ob:ob + self.rz[qb].n, oa:oa + self.rz[qa].n] = \
                    blk.T
                del blk
                _free_pool(xp)
        return z

    def wall_port_rhs(self, side='x0', level=0, ysel=None):
        v = np.zeros(self.n)
        vl, sel = self.rz[level].wall_port_rhs(side, ysel=ysel)
        o = self.off[level]
        v[o:o + self.rz[level].n] = vl
        return v, sel + o

    def port_current(self, i_sol, sel):
        return np.sum(i_sol[sel]) * (self.b / self.ny)
