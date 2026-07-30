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
complement finishes the port Y/S. PEC only (sigma unsupported)."""
from __future__ import annotations

import numpy as np

from .shielded import z_transfer
from .via import via_blocks


class SpectralZ:
    """Matrix-free apply of the horizontal multi-level Z."""

    def __init__(self, ml, freq, xp=np):
        assert ml.sigma is None, "spectral path is PEC-only"
        self.ml = ml
        self.xp = xp
        self.n = ml.n
        self.shape = (ml.n, ml.n)
        self.dtype = np.complex128
        t = ml.rz[0]._tables_dev(xp)
        nx, ny = ml.nx, ml.ny
        # basis-transform slices: x-dofs live at integer (i, j+1/2),
        # y-dofs at (i+1/2, j) - all inside the tables' lattices
        self.cmr_c = t["cmr"][:, :nx + 1]
        self.snv_r = t["snv"][:, 1:ny + 1]
        self.smu_c = t["smu"][:, 1:nx + 1]
        self.cns_r = t["cns"][:, :ny + 1]
        krho2 = t["krho2"]
        kx2, ky2 = t["kx2"], t["ky2"]
        kxky = t["kx"][:, None] * t["ky"][None, :]
        self.w = {}
        rz = ml.rz
        for qa in range(len(rz)):
            for qb in range(qa, len(rz)):
                z_tm, z_te = z_transfer(freq, krho2, ml.stack,
                                        ml.ifaces[qa],
                                        ml.ifaces[qb])
                gxx = -(kx2 * z_tm + ky2 * z_te) / krho2
                gyy = -(ky2 * z_tm + kx2 * z_te) / krho2
                gxy = -kxky * (z_tm - z_te) / krho2
                gxx[:, 0] = 0.0
                gyy[0, :] = 0.0
                gxy[0, :] = 0.0
                gxy[:, 0] = 0.0
                self.w[(qa, qb)] = (t["pre_xx"] * gxx,
                                    t["pre_yy"] * gyy,
                                    t["pre_xy"] * gxy)

    def diag(self):
        """Exact operator diagonal (Jacobi preconditioner): the
        p == q case of the fill gathers, one small GEMM per level."""
        xp, ml = self.xp, self.ml
        t = ml.rz[0]._tables_dev(xp)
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
        return d

    def matvec(self, v):
        xp, ml = self.xp, self.ml
        nx, ny = ml.nx, ml.ny
        u = []
        for q, r in enumerate(ml.rz):
            o = ml.off[q]
            ix, jx, iy, jy, wxh, wyh = r._dofs_dev(xp)
            imgx = xp.zeros((nx + 1, ny), complex)
            imgx[ix, jx] = v[o:o + r.nux] * wxh
            imgy = xp.zeros((nx, ny + 1), complex)
            imgy[iy, jy] = v[o + r.nux:o + r.n] * wyh
            u.append((self.cmr_c @ imgx @ self.snv_r.T,
                      self.smu_c @ imgy @ self.cns_r.T))
        out = xp.empty(self.n, complex)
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
        return out

    __call__ = matvec


def _gmres(op, b, xp, tol, restart, maxiter, m_inv=None):
    """(x, iters, relres) - cupy or scipy GMRES on the operator."""
    it = {"n": 0}

    def cb(_):
        it["n"] += 1

    if xp is np:
        from scipy.sparse.linalg import LinearOperator, gmres
        lo = LinearOperator(op.shape, matvec=op.matvec,
                            dtype=complex)
        mo = None if m_inv is None else LinearOperator(
            op.shape, matvec=m_inv, dtype=complex)
        try:
            x, code = gmres(lo, b, rtol=tol, restart=restart,
                            maxiter=maxiter, M=mo, callback=cb,
                            callback_type='pr_norm')
        except TypeError:       # scipy < 1.12 spells it tol
            x, code = gmres(lo, b, tol=tol, restart=restart,
                            maxiter=maxiter, M=mo, callback=cb,
                            callback_type='pr_norm')
    else:
        from cupyx.scipy.sparse.linalg import LinearOperator, gmres
        lo = LinearOperator(op.shape, matvec=op.matvec,
                            dtype=complex)
        mo = None if m_inv is None else LinearOperator(
            op.shape, matvec=m_inv, dtype=complex)
        try:
            x, code = gmres(lo, b, rtol=tol, restart=restart,
                            maxiter=maxiter, M=mo, callback=cb)
        except TypeError:           # older cupy spells it tol
            x, code = gmres(lo, b, tol=tol, restart=restart,
                            maxiter=maxiter, M=mo, callback=cb)
    r = b - op.matvec(x)
    rel = float(xp.linalg.norm(r) / xp.linalg.norm(b))
    return x, it["n"], rel


def solve_iports_spectral(model, freq, xp=np, tol=1e-8,
                          restart=64, maxiter=3000, jacobi=True):
    """S at the interior ports through the matrix-free bordered
    solve. Returns (s, y, info); info carries per-column GMRES
    iterations and residuals - the honest scale numbers for the
    p34 report."""
    from .ports import s_from_y
    ml = model.rz
    vias = model.meta["vias"] + model.meta["iports"]
    np_ = len(model.meta["iports"])
    nv = len(vias)
    n0 = len(model.meta["vias"])
    op = SpectralZ(ml, freq, xp=xp)
    m_inv = None
    if jacobi:
        d = op.diag()
        m_inv = lambda v: v / d              # noqa: E731
    cols, dvv = via_blocks(ml, freq, vias, xp=xp)
    w = xp.empty((ml.n, nv), complex)
    info = {"iters": [], "relres": []}
    for c in range(nv):
        x, iters, rel = _gmres(op, cols[:, c], xp, tol, restart,
                               maxiter, m_inv=m_inv)
        w[:, c] = x
        info["iters"].append(iters)
        info["relres"].append(rel)
    schur = dvv - cols.T @ w
    rhs = xp.zeros((nv, np_), complex)
    for q in range(np_):
        rhs[n0 + q, q] = 1.0
    iv = xp.linalg.solve(schur, rhs)
    y = iv[n0:n0 + np_, :]
    if xp is not np:
        y = xp.asnumpy(y)
    return s_from_y(np.asarray(y)), y, info
