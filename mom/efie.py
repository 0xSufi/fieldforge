# SPDX-License-Identifier: Apache-2.0
"""EFIE Galerkin over RWG basis, free space (M3.1).

Mixed-potential, e^{+jwt}/e^{-jkR} convention:
  Z_mn = j eta0 [ k * Avec_mn - Phi_mn / k ]
  f_n = +/- (l_n / 2 A_pm)(r - v_free), div f_n = +/- l_n / A_pm
Quadrature: 4 subtriangle centroids; self-cell G via analytic
small-disk 1/R (static) - jk/(4 pi) phase term. Gate (d) quantifies
the quadrature order empirically.
"""
from __future__ import annotations

import numpy as np

ETA0 = 376.730313668


def _quad(verts, tris, area):
    p0, p1, p2 = (verts[tris[:, i]] for i in range(3))
    m01, m12, m20 = (p0 + p1) / 2, (p1 + p2) / 2, (p2 + p0) / 2

    def c(a, b, cc):
        return (a + b + cc) / 3

    pts = np.stack([c(p0, m01, m20), c(p1, m12, m01),
                    c(p2, m20, m12), c(m01, m12, m20)], axis=1)
    w = np.repeat(area[:, None] / 4.0, 4, axis=1)
    return pts, w


def _half_tables(verts, tris, rwg):
    area, tp, fv, l_e = (rwg["area"], rwg["tri_pm"], rwg["free_v"],
                         rwg["len_e"])
    pts, w = _quad(verts, tris, area)
    Ne = len(l_e)
    H = 2 * Ne
    idx_t = np.arange(len(tris) * 4).reshape(len(tris), 4)
    qidx = np.empty((H, 4), int)
    qw = np.empty((H, 4))
    fvec = np.empty((H, 4, 3))
    dv = np.empty(H)
    for e in range(Ne):
        for s in range(2):
            h = 2 * e + s
            t = tp[e, s]
            sgn = 1.0 if s == 0 else -1.0
            qidx[h] = idx_t[t]
            qw[h] = w[t]
            fvec[h] = sgn * (l_e[e] / (2 * area[t])) \
                * (pts[t] - verts[fv[e, s]])
            dv[h] = sgn * l_e[e] / area[t]
    return pts, w, qidx, qw, fvec, dv


def assemble(verts, tris, rwg, k):
    """Dense Z (Ne x Ne), fully vectorized in blocks."""
    pts, w, qidx, qw, fvec, dv = _half_tables(verts, tris, rwg)
    Ne = len(rwg["len_e"])
    H = 2 * Ne
    P = pts.reshape(-1, 3)
    R = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    np.fill_diagonal(R, 1.0)
    G = np.exp(-1j * k * R) / (4 * np.pi * R)
    A_cell = w.reshape(-1)
    np.fill_diagonal(G, (np.sqrt(A_cell / np.pi) / 2
                         - 1j * k * A_cell / (4 * np.pi)) / A_cell)
    Zh = np.empty((H, H), complex)
    B = 512
    for i0 in range(0, H, B):
        i1 = min(i0 + B, H)
        Gi = G[qidx[i0:i1].reshape(-1)]
        for j0 in range(0, H, B):
            j1 = min(j0 + B, H)
            g = Gi[:, qidx[j0:j1].reshape(-1)].reshape(
                i1 - i0, 4, j1 - j0, 4)
            avec = np.einsum('ia,jb,iajb,iax,jbx->ij', qw[i0:i1],
                             qw[j0:j1], g, fvec[i0:i1], fvec[j0:j1],
                             optimize=True)
            phi = np.einsum('ia,jb,iajb->ij', qw[i0:i1], qw[j0:j1],
                            g, optimize=True)
            Zh[i0:i1, j0:j1] = 1j * ETA0 * (
                k * avec - np.outer(dv[i0:i1], dv[j0:j1]) * phi / k)
    return (Zh[0::2, 0::2] + Zh[0::2, 1::2]
            + Zh[1::2, 0::2] + Zh[1::2, 1::2])


def plane_wave_rhs(verts, tris, rwg, k, pol=(1, 0, 0),
                   kdir=(0, 0, -1)):
    """V_m = <f_m, E_inc>, E_inc = pol e^{-j k kdir.r}, |E|=1."""
    pts, w, qidx, qw, fvec, dv = _half_tables(verts, tris, rwg)
    kv = k * np.asarray(kdir, float)
    ph = np.exp(-1j * pts.reshape(-1, 3) @ kv)
    Ne = len(rwg["len_e"])
    V = np.zeros(Ne, complex)
    pol = np.asarray(pol, float)
    for h in range(2 * Ne):
        V[h // 2] += np.sum(qw[h] * ph[qidx[h]] * (fvec[h] @ pol))
    return V


def backscatter_rcs(verts, tris, rwg, k, I, kdir=(0, 0, -1),
                    pol=(1, 0, 0)):
    """Monostatic sigma (absolute area units of the mesh)."""
    pts, w, qidx, qw, fvec, dv = _half_tables(verts, tris, rwg)
    robs = -np.asarray(kdir, float)
    ph = np.exp(1j * k * pts.reshape(-1, 3) @ robs)
    Ne = len(rwg["len_e"])
    F = np.zeros(3, complex)
    for h in range(2 * Ne):
        F += I[h // 2] * np.einsum('a,a,ax->x', qw[h], ph[qidx[h]],
                                   fvec[h])
    Ft = F - (F @ robs) * robs
    pol_c = np.asarray(pol, float).astype(complex)
    return float((k * ETA0) ** 2 / (4 * np.pi)
                 * np.abs(Ft @ pol_c) ** 2)
