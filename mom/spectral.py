# SPDX-License-Identifier: Apache-2.0
"""Matrix-free spectral solver for over-dense-cap nets (M3.5c).

On the uniform grid every horizontal block is a modal quadratic
form: Z_pq = sum_mn W[m,n] B_p(m,n) B_q(m,n) with separable cos/sin
basis transforms that sit ON the grid lattice. The matvec therefore
never forms Z: scatter DOF amplitudes onto (nx+1) x ny / nx x (ny+1)
grid images, GEMM-transform to mode space (the same cmr/snv/smu/cns
tables the dense fill uses), multiply by per-level-pair spectral
weights, transform back, gather at the DOF sites. Exact - the same
sums as the dense fill, reordered; O(modes x lattice) work and O(n)
memory per apply instead of the O(n^2) dense matrix.

Via/port DOFs (a handful) are bordered densely: GMRES solves the
horizontal operator against each via column, then the small Schur
complement finishes the port Y/S.

Conductor loss (p40 K3): sigma on the model composes exactly as in
the dense fill - Leontovich wall_zs inside the per-pair z_transfer
weights, plus the (Zs/2) strip Gram applied as a sparse
3-nnz-per-row spmv in the matvec (and its diagonal in the Jacobi
preconditioner). _TilePrec's exact tiles carry the lossy walls but
NOT the Gram term (preconditioner-quality only, off by default)."""
from __future__ import annotations

import numpy as np

from .shielded import z_transfer
from .via import via_blocks


class SpectralZ:
    """Matrix-free apply of the horizontal multi-level Z.

    dtype=complex64 casts the mode-space weights and transform
    tables once: the matvec is FP64-GEMM-bound on GeForce (1/64
    rate), and the c64 operator is ~13x faster per apply - used as
    the inner Krylov engine under a complex128 outer refinement
    (same Carson-Higham shape as the dense mixed LU)."""

    def __init__(self, ml, freq, xp=np, dtype=np.complex128):
        self.ml = ml
        self.xp = xp
        self.n = ml.n
        self.shape = (ml.n, ml.n)
        self.dtype = dtype
        rdtype = np.float32 if dtype == np.complex64 else np.float64
        # p40 K3 conductor loss: the SAME Zs the dense fill uses -
        # Leontovich wall termination inside z_transfer + the
        # (Zs/2) sparse strip Gram applied in the matvec (dense
        # builds it into Z; here it stays a 3-nnz/row spmv)
        self.zs = None
        self._gram = None
        if ml.sigma is not None:
            rs = np.sqrt(np.pi * freq * 4e-7 * np.pi / ml.sigma)
            zs = rs * (1 + 1j)
            rough = getattr(ml, "rough", None)
            if rough is not None:
                zs = zs * float(rough(freq))
            self.zs = complex(zs)
            from scipy.sparse import coo_matrix
            rows, cols, vals = [], [], []
            for q, r in enumerate(ml.rz):
                rr, cc, vv = r._gram_coo()
                rows.append(rr + ml.off[q])
                cols.append(cc + ml.off[q])
                vals.append(vv)
            g = coo_matrix(
                (np.concatenate(vals),
                 (np.concatenate(rows), np.concatenate(cols))),
                shape=(ml.n, ml.n)).tocsr().astype(dtype)
            if xp is not np:
                from cupyx.scipy.sparse import csr_matrix
                g = csr_matrix(g)
            self._gram = g
        t = ml.rz[0]._tables_dev(xp, full=True)
        nx, ny = ml.nx, ml.ny
        # basis-transform slices: x-dofs live at integer (i, j+1/2),
        # y-dofs at (i+1/2, j) - all inside the tables' lattices
        self.cmr_c = t["cmr"][:, :nx + 1].astype(rdtype)
        self.snv_r = t["snv"][:, 1:ny + 1].astype(rdtype)
        self.smu_c = t["smu"][:, 1:nx + 1].astype(rdtype)
        self.cns_r = t["cns"][:, :ny + 1].astype(rdtype)
        krho2 = t["krho2"]
        kx2, ky2 = t["kx2"], t["ky2"]
        kxky = t["kx"][:, None] * t["ky"][None, :]
        self.w = {}
        rz = ml.rz
        for qa in range(len(rz)):
            for qb in range(qa, len(rz)):
                z_tm, z_te = z_transfer(freq, krho2, ml.stack,
                                        ml.ifaces[qa],
                                        ml.ifaces[qb],
                                        wall_zs=self.zs or 0.0)
                gxx = -(kx2 * z_tm + ky2 * z_te) / krho2
                gyy = -(ky2 * z_tm + kx2 * z_te) / krho2
                gxy = -kxky * (z_tm - z_te) / krho2
                gxx[:, 0] = 0.0
                gyy[0, :] = 0.0
                gxy[0, :] = 0.0
                gxy[:, 0] = 0.0
                self.w[(qa, qb)] = (
                    (t["pre_xx"] * gxx).astype(dtype),
                    (t["pre_yy"] * gyy).astype(dtype),
                    (t["pre_xy"] * gxy).astype(dtype))

    def diag(self):
        """Exact operator diagonal (Jacobi preconditioner): the
        p == q case of the fill gathers, one small GEMM per level."""
        xp, ml = self.xp, self.ml
        t = ml.rz[0]._tables_dev(xp, full=True)
        d = xp.empty(self.n, complex)
        for q, r in enumerate(ml.rz):
            wxx, wyy, _ = self.w[(q, q)]
            kc_xx = t["cmr"].T @ wxx @ t["cns"]
            kc_yy = t["cmr"].T @ wyy @ t["cns"]
            ix, jx, iy, jy, wxh, wyh = r._dofs_dev(xp)
            o = ml.off[q]
            d[o:o + r.nux] = 0.25 * (
                kc_xx[0, 0] - kc_xx[0, 2 * jx + 1]
                + kc_xx[2 * ix, 0] - kc_xx[2 * ix, 2 * jx + 1]) \
                * wxh * wxh
            d[o + r.nux:o + r.n] = 0.25 * (
                kc_yy[0, 0] + kc_yy[0, 2 * jy]
                - kc_yy[2 * iy + 1, 0] - kc_yy[2 * iy + 1, 2 * jy]) \
                * wyh * wyh
        if self.zs is not None:
            dx = ml.a / ml.nx
            dy = ml.b / ml.ny
            for q, r in enumerate(ml.rz):
                _, _, _, _, wxh, wyh = r._dofs_dev(xp)
                o = ml.off[q]
                gd = (2.0 / 3.0) * dx * dy
                d[o:o + r.nux] += (self.zs / 2.0) * gd * wxh
                d[o + r.nux:o + r.n] += (self.zs / 2.0) * gd * wyh
        return d

    def matvec(self, v):
        xp, ml = self.xp, self.ml
        nx, ny = ml.nx, ml.ny
        dt = self.dtype
        if v.dtype != dt:
            v = v.astype(dt)
        u = []
        for q, r in enumerate(ml.rz):
            o = ml.off[q]
            ix, jx, iy, jy, wxh, wyh = r._dofs_dev(xp)
            imgx = xp.zeros((nx + 1, ny), dt)
            imgx[ix, jx] = v[o:o + r.nux] * wxh
            imgy = xp.zeros((nx, ny + 1), dt)
            imgy[iy, jy] = v[o + r.nux:o + r.n] * wyh
            u.append((self.cmr_c @ imgx @ self.snv_r.T,
                      self.smu_c @ imgy @ self.cns_r.T))
        out = xp.empty(self.n, dt)
        for qa, ra in enumerate(ml.rz):
            wx = wy = 0.0
            for qb in range(len(ml.rz)):
                wxx, wyy, wxy = self.w[(min(qa, qb), max(qa, qb))]
                ux, uy = u[qb]
                wx = wx + wxx * ux + wxy * uy
                wy = wy + wxy * ux + wyy * uy
            ix, jx, iy, jy, wxh, wyh = ra._dofs_dev(xp)
            gx = self.cmr_c.T @ wx @ self.snv_r
            gy = self.smu_c.T @ wy @ self.cns_r
            o = ml.off[qa]
            out[o:o + ra.nux] = gx[ix, jx] * wxh
            out[o + ra.nux:o + ra.n] = gy[iy, jy] * wyh
        if self._gram is not None:
            out = out + np.asarray(self.zs, self.dtype) / 2 \
                * (self._gram @ v)
        return out

    __call__ = matvec


def _gmres(op, b, xp, tol, restart, maxiter, m_inv=None):
    """(x, matvecs, relres) - cupy or scipy GMRES on the operator,
    in the operator's dtype. maxiter counts TOTAL inner iterations
    everywhere: scipy's own maxiter counts restart cycles
    (converted); cupyx's counts inner iterations (convicted
    empirically - a cycles value silently caps at ~one cycle).
    Matvecs are counted directly (callback cadence differs between
    the two libraries)."""
    cycles = max(1, -(-maxiter // restart))
    dt = getattr(op, "dtype", np.complex128)
    cnt = {"n": 0}

    def mv(v):
        cnt["n"] += 1
        return op.matvec(v)

    if xp is np:
        from scipy.sparse.linalg import LinearOperator, gmres
        lo = LinearOperator(op.shape, matvec=mv, dtype=dt)
        mo = None if m_inv is None else LinearOperator(
            op.shape, matvec=m_inv, dtype=dt)
        try:
            x, code = gmres(lo, b, rtol=tol, restart=restart,
                            maxiter=cycles, M=mo)
        except TypeError:       # scipy < 1.12 spells it tol
            x, code = gmres(lo, b, tol=tol, restart=restart,
                            maxiter=cycles, M=mo)
    else:
        from cupyx.scipy.sparse.linalg import LinearOperator, gmres
        lo = LinearOperator(op.shape, matvec=mv, dtype=dt)
        mo = None if m_inv is None else LinearOperator(
            op.shape, matvec=m_inv, dtype=dt)
        try:
            x, code = gmres(lo, b, rtol=tol, restart=restart,
                            maxiter=maxiter, M=mo)
        except TypeError:           # older cupy spells it tol
            x, code = gmres(lo, b, tol=tol, restart=restart,
                            maxiter=maxiter, M=mo)
    r = b - op.matvec(x)
    rel = float(xp.linalg.norm(r) / xp.linalg.norm(b))
    return x, cnt["n"], rel


class _TilePrec:
    """Near-field block preconditioner: DOFs partitioned by grid
    tiles (all levels of a tile together - broadside coupling
    stays inside the block); each tile's dense block is EXACT -
    gathered from the per-pair kc lattice tables with the same
    gather helpers the dense fill uses - and c64 LU-factored. The
    via/port DOFs form one extra exact tile (dvv).

    M3.6 scale verdict (cp_exp_ramp 233k, 2 GHz): WORSE than
    point-Jacobi - 9.6e-3/1.7e-4 after 2.8k/3.8k iters (1059 s)
    vs Jacobi's 3.2e-5, at ~9x the per-iteration cost; a
    geometric two-level coarse-grid (4x dx, exact c64 coarse LU,
    91% dofs mapped) also plateaus at 6.7e-5/4.4e-5 (315 s). The
    stagnation is a cluster of near-resonant pour/box modes whose
    fine structure neither local blocks nor a coarser operator
    represents - deflation/shifted-operator preconditioning is
    the open M3.7+ item. Kept (correct, tested) but OFF by
    default."""

    def __init__(self, ml, op, cols, dvv, xp, tile=16):
        if xp is np:
            from scipy.linalg import lu_factor, lu_solve
        else:
            from cupyx.scipy.linalg import lu_factor, lu_solve
        self._lu_solve = lu_solve
        self.xp = xp
        n = ml.n
        self.n_all = n + dvv.shape[0]
        # kc lattice tables per level pair from the operator's
        # mode-space weights (small grids on the spectral path)
        t = ml.rz[0]._tables_dev(xp)
        kcs = {}
        for (qa, qb), (wxx, wyy, wxy) in op.w.items():
            kcs[(qa, qb)] = (t["cmr"].T @ wxx @ t["cns"],
                            t["cmr"].T @ wyy @ t["cns"],
                            t["smu"].T @ wxy @ t["snv"])
        # tile membership: global dof index lists per (ti, tj)
        from .rooftop import _gather_xx, _gather_xy, _gather_yy
        tiles = {}
        for q, r in enumerate(ml.rz):
            o = ml.off[q]
            for kind, ii, jj, off in (
                    ("x", r.ix, r.jx, 0), ("y", r.iy, r.jy, r.nux)):
                ti = ii // tile
                tj = jj // tile
                for d in range(len(ii)):
                    tiles.setdefault(
                        (int(ti[d]), int(tj[d])), []).append(
                            (q, kind, d, o + off + d))
        self.blocks = []
        for key in sorted(tiles):
            mem = tiles[key]
            gidx = np.array([m[3] for m in mem], np.int64)
            nb = len(mem)
            blk = xp.empty((nb, nb), complex)
            # per level-pair sub-blocks via the exact gathers
            for qa in range(len(ml.rz)):
                for qb in range(len(ml.rz)):
                    kc_xx, kc_yy, ks_xy = \
                        kcs[(min(qa, qb), max(qa, qb))]
                    ra, rb = ml.rz[qa], ml.rz[qb]
                    da = ra._dofs_dev(xp)
                    db = rb._dofs_dev(xp)
                    ax = [i for i, m in enumerate(mem)
                          if m[0] == qa and m[1] == "x"]
                    ay = [i for i, m in enumerate(mem)
                          if m[0] == qa and m[1] == "y"]
                    bx = [i for i, m in enumerate(mem)
                          if m[0] == qb and m[1] == "x"]
                    by = [i for i, m in enumerate(mem)
                          if m[0] == qb and m[1] == "y"]
                    lax = np.array([mem[i][2] for i in ax], int)
                    lay = np.array([mem[i][2] for i in ay], int)
                    lbx = np.array([mem[i][2] for i in bx], int)
                    lby = np.array([mem[i][2] for i in by], int)
                    if len(ax) and len(bx):
                        sub = xp.empty((len(ax), len(bx)), complex)
                        _gather_xx(kc_xx, da[0][lax], da[1][lax],
                                   da[4][lax], db[0][lbx],
                                   db[1][lbx], db[4][lbx], sub)
                        blk[np.ix_(ax, bx)] = sub
                    if len(ay) and len(by):
                        sub = xp.empty((len(ay), len(by)), complex)
                        _gather_yy(kc_yy, da[2][lay], da[3][lay],
                                   da[5][lay], db[2][lby],
                                   db[3][lby], db[5][lby], sub)
                        blk[np.ix_(ay, by)] = sub
                    if len(ax) and len(by):
                        sub = xp.empty((len(ax), len(by)), complex)
                        _gather_xy(ks_xy, da[0][lax], da[1][lax],
                                   da[4][lax], db[2][lby],
                                   db[3][lby], db[5][lby], xp, sub)
                        blk[np.ix_(ax, by)] = sub
                    if len(ay) and len(bx):
                        sub = xp.empty((len(bx), len(ay)), complex)
                        _gather_xy(ks_xy, db[0][lbx], db[1][lbx],
                                   db[4][lbx], da[2][lay],
                                   da[3][lay], da[5][lay], xp, sub)
                        blk[np.ix_(ay, bx)] = sub.T
            lu, piv = lu_factor(blk.astype(xp.complex64),
                                overwrite_a=True,
                                check_finite=False)
            self.blocks.append((xp.asarray(gidx), lu, piv))
        if dvv.shape[0]:
            lu, piv = lu_factor(dvv.astype(xp.complex64),
                                overwrite_a=True,
                                check_finite=False)
            gidx = xp.asarray(np.arange(n, self.n_all))
            self.blocks.append((gidx, lu, piv))

    def __call__(self, v):
        xp = self.xp
        out = xp.empty(self.n_all, v.dtype)
        for gidx, lu, piv in self.blocks:
            out[gidx] = self._lu_solve(
                (lu, piv), v[gidx].astype(xp.complex64),
                check_finite=False).astype(v.dtype)
        return out


class _Bordered:
    """[[A, B], [B^T, D]] apply: spectral horizontal A + dense via
    border. Solving the bordered system directly needs only ONE
    Krylov solve per PORT (2-6) instead of one per via column
    (10-20+) - the Schur route pays a full solve for every
    stitching via."""

    def __init__(self, h, cols, dvv):
        self.h = h
        self.xp = h.xp
        dt = h.dtype
        self.cols = cols.astype(dt)
        self.dvv = dvv.astype(dt)
        n = h.n + dvv.shape[0]
        self.shape = (n, n)
        self.dtype = dt

    def matvec(self, v):
        xp = self.xp
        if v.dtype != self.dtype:
            v = v.astype(self.dtype)
        n = self.h.n
        out = xp.empty(self.shape[0], self.dtype)
        out[:n] = self.h.matvec(v[:n]) + self.cols @ v[n:]
        out[n:] = self.cols.T @ v[:n] + self.dvv @ v[n:]
        return out

    def diag(self):
        xp = self.xp
        return xp.concatenate(
            [self.h.diag(), xp.diagonal(self.dvv)])


def _refined_solve(op128, op32, b, xp, tol, restart, maxiter,
                   inner_tol=1e-3, outers=10, prec=None):
    """Two-precision Krylov: c64 FGMRES inner solves (~20x cheaper
    matvec on GeForce), c128 residual outer (one full-precision
    matvec per outer). The inner engine is mom.gpu._fgmres - the
    cupyx restarted GMRES DIVERGES outright in complex64 with a
    Jacobi preconditioner (convicted on cp_exp_ramp: rel 1e+01
    after 5.8k iterations), while flexible GMRES is monotone by
    construction and its c64 orthogonalization floor (~1e-5) sits
    far below the 1e-3 inner target. Each outer contracts by
    ~inner_tol, so a handful of outers reach 1e-7-class residuals.
    Returns (x, rel, total_iters)."""
    from .gpu import _fgmres
    if prec is None:
        d32 = op32.diag()
        prec = lambda v: v / d32             # noqa: E731
    bnorm = float(xp.linalg.norm(b))
    x = xp.zeros(op128.shape[0], complex)
    total = 0
    rel = 1.0
    for _ in range(outers):
        r = b - op128.matvec(x).astype(complex)
        rel = float(xp.linalg.norm(r)) / bnorm
        if rel < tol or total >= maxiter:
            break
        d, _, it = _fgmres(op32.matvec, prec,
                           r.astype(np.complex64), xp, inner_tol,
                           m=restart, restarts=1)
        x = x + d.astype(complex)
        total += max(it, 1)
    return x, rel, total


def solve_iports_spectral(model, freq, xp=np, tol=1e-7,
                          restart=600, maxiter=8000, jacobi=True,
                          tile_prec=False):
    """S at the interior ports through the matrix-free bordered
    solve. Returns (s, y, info); info carries per-port iteration
    and residual numbers - the honest scale record for the p34
    report. jacobi is kept for API compatibility (the inner solves
    are always Jacobi-preconditioned)."""
    from .ports import s_from_y
    ml = model.rz
    vias = model.meta["vias"] + model.meta["iports"]
    np_ = len(model.meta["iports"])
    nv = len(vias)
    n0 = len(model.meta["vias"])
    cols, dvv = via_blocks(ml, freq, vias, xp=xp)
    op128 = _Bordered(SpectralZ(ml, freq, xp=xp), cols, dvv)
    op32 = _Bordered(
        SpectralZ(ml, freq, xp=xp, dtype=np.complex64), cols, dvv)
    # default = point-Jacobi inside _refined_solve; tile_prec=True
    # swaps in the exact near-field blocks (slower and no better
    # at scale - see _TilePrec docstring - but useful on small
    # fixtures and kept under test)
    prec = _TilePrec(ml, op128.h, cols, dvv, xp) if tile_prec \
        else None
    nt = ml.n + nv
    y = np.empty((np_, np_), complex)
    info = {"iters": [], "relres": []}
    for q in range(np_):
        b = xp.zeros(nt, complex)
        b[ml.n + n0 + q] = 1.0
        x, rel, iters = _refined_solve(op128, op32, b, xp, tol,
                                       restart, maxiter,
                                       prec=prec)
        xi = x[ml.n + n0:ml.n + n0 + np_]
        y[:, q] = xi if xp is np else xp.asnumpy(xi)
        info["iters"].append(iters)
        info["relres"].append(rel)
    return s_from_y(np.asarray(y)), y, info
