# SPDX-License-Identifier: Apache-2.0
"""Edge-singular basis augmentation (M3.8 item 2 - the tractable
core of conformal meshing).

The true longitudinal current diverges ~1/sqrt(d) at a strip edge;
uniform rooftops converge to Z0 only slowly (1.4% at 12 cells/w on
the Rautio standard). This module AUGMENTS the basis with edge
functions: the regular triangular x-rooftop along x times the
Maxwell half-profile p(u) = dy/(2 sqrt(dy u)) across the edge cell
row (integral dy, matching the rect basis units). The profile's
y-transform is closed form in Fresnel integrals

  int_0^dy p(u) cos(ku) du = dy sqrt(pi/(2 k dy)) C(sqrt(2k dy/pi))
  int_0^dy p(u) sin(ku) du = dy sqrt(pi/(2 k dy)) S(sqrt(2k dy/pi))

and edge rows sit ON the y lattice, so couplings collapse through
the same lattice tables as the fill. Edges GROUP by row: all edge
DOFs sharing a (row, side) share one y-transform, so each row
costs one (M,N)-GEMM; the x dependence is cos(kx m x_e) with x_e
ON the x lattice, so the mode sum against any other lattice DOF
reduces by the product-to-sum identity to gathers from the cmr /
smu tables the fill already carries. Total cost O(rows) GEMMs +
O(ne * n) gathers - board-scale viable (the first per-edge-GEMM
version was O(ne) GEMMs and unusable beyond ladder tests).

Edge functions are border DOFs - O(perimeter) of them. v1 scope:
x-directed current, y-edges, single-level RooftopZ, wall-gap
ports. Augmentation only: the rect basis stays; edges off =
bit-identical.
"""
from __future__ import annotations

import numpy as np
from scipy.special import fresnel

from .shielded import z_pars


def edge_transforms(ky, dy):
    """(Tc, Ts): cos/sin transforms of the integral-dy Maxwell
    half-profile over one cell; k=0 limits Tc=dy, Ts=0."""
    k = np.abs(ky)
    arg = np.sqrt(2.0 * k * dy / np.pi)
    s_f, c_f = fresnel(arg)
    with np.errstate(divide="ignore", invalid="ignore"):
        pref = dy * np.sqrt(np.pi / (2.0 * k * dy))
        tc = np.where(k > 0, pref * c_f, dy)
        ts = np.where(k > 0, pref * s_f, 0.0)
    return tc, ts


def edge_dofs(rz):
    """[(i, j, kind)] edge x-rooftops, kind 0 = lower edge of a
    strip (no metal below row j), 1 = upper (no metal above);
    same x-lattice rules as regular x DOFs (wall halves incl.)."""
    mask = rz.mask
    lower = mask.copy()
    lower[:, 1:] &= ~mask[:, :-1]
    upper = mask.copy()
    upper[:, :-1] &= ~mask[:, 1:]
    out = []
    for kind, em in ((0, lower), (1, upper)):
        for i in range(rz.nx + 1):
            left = em[i - 1] if i > 0 else None
            right = em[i] if i < rz.nx else None
            for j in range(rz.ny):
                ok = ((left is None or left[j]) and
                      (right is None or right[j]) and
                      not (left is None and right is None))
                if ok and (i == 0 or i == rz.nx):
                    ok = (left[j] if right is None else right[j])
                if ok:
                    out.append((i, j, kind))
    return out


def _edge_blocks(rz, freq, edges):
    """(colx, coly, zee) coupling blocks, row-grouped: one GEMM
    per distinct edge row, then pure table gathers (product-to-sum
    on the shared x lattice: cos a cos b = [cos(a-b)+cos(a+b)]/2
    against cmr, sin a cos b = [sin(a+b)+sin(a-b)]/2 against smu's
    half-integer lattice)."""
    t = rz._tables()
    kx, ky = t["kx"], t["ky"]
    krho2 = t["krho2"]
    z_tm, z_te = z_pars(freq, krho2, rz.stack)
    kx2, ky2 = t["kx2"], t["ky2"]
    gxx = -(kx2 * z_tm + ky2 * z_te) / krho2
    gxy = -(kx[:, None] * ky[None, :]) * (z_tm - z_te) / krho2
    gxx[:, 0] = 0.0
    gxy[0, :] = 0.0
    gxy[:, 0] = 0.0
    a, b = rz.a, rz.b
    nx, ny = rz.nx, rz.ny
    dx, dy = a / nx, b / ny
    em = np.where(np.arange(len(kx)) == 0, 1.0, 2.0)
    en = np.where(np.arange(len(ky)) == 0, 1.0, 2.0)
    fx = dx * np.sinc(kx * dx / 2 / np.pi) ** 2
    fy = dy * np.sinc(ky * dy / 2 / np.pi)
    gxw = dx * np.sinc(kx * dx / 2 / np.pi)
    gyw = dy * np.sinc(ky * dy / 2 / np.pi) ** 2
    tc, ts = edge_transforms(ky, dy)
    # modal weights (minus sign of Z = -<B,E(B)> applied at the
    # gathers)
    core_xx = (em[:, None] / a) * (2.0 / b) * gxx * \
        (fx * fx)[:, None]
    core_xy = (2.0 / a) * (en[None, :] / b) * gxy * \
        (fx * gxw)[:, None]
    ei = np.array([e[0] for e in edges])
    ej = np.array([e[1] for e in edges])
    ek = np.array([e[2] for e in edges])
    wh_e = np.where((ei == 0) | (ei == nx), 0.5, 1.0)
    # group by (edge row, side): lower at y = j dy carries
    # sin Tc + cos Ts, upper at y = (j+1) dy carries sin Tc - cos Ts
    ylint = np.where(ek == 0, ej, ej + 1)
    key = ylint * 2 + ek
    uk, inv = np.unique(key, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(uk))]
    yl = (uk // 2) * dy
    gsgn = np.where(uk % 2 == 0, 1.0, -1.0)
    yrow = np.sin(np.outer(yl, ky)) * tc[None, :] \
        + gsgn[:, None] * np.cos(np.outer(yl, ky)) * ts[None, :]
    yhalf = fy[:, None] * np.sin(
        np.outer(ky, (np.arange(ny) + 0.5) * dy))   # (N, ny)
    ycosl = gyw[:, None] * np.cos(
        np.outer(ky, np.arange(ny + 1) * dy))       # (N, ny+1)
    cmr = t["cmr"]        # cos(pi m p/nx), p = 0..2nx
    smu = t["smu"]        # sin(pi m (t-1/2)/nx), t = 0..2nx+1
    ne = len(edges)
    colx = np.empty((ne, rz.nux), complex)
    coly = np.empty((ne, rz.nuy), complex)
    for g, idx in enumerate(groups):
        eig = ei[idx][:, None]
        whg = wh_e[idx][:, None]
        # edge -> regular x: T1[p, jp] = sum_mn cmr[m,p] core
        #   yrow_g[n] yhalf[n,jp]; entry = (T1[|i-ei|]+T1[i+ei])/2
        t1 = cmr.T @ (core_xx @ (yrow[g][:, None] * yhalf))
        kd = np.abs(rz.ix[None, :] - eig)
        ks = rz.ix[None, :] + eig
        colx[idx] = -0.5 * (t1[kd, rz.jx[None, :]]
                            + t1[ks, rz.jx[None, :]]) \
            * rz.wx_half[None, :] * whg
        # edge -> regular y (cross-pol): regular factor
        #   sin(pi m (iy+1/2)/nx); sum index (iy+ei) direct, diff
        #   index (iy+1/2-ei) with odd sign when negative
        t2 = smu[:, 1:].T @ (core_xy @ (yrow[g][:, None] * ycosl))
        d = rz.iy[None, :] - eig
        kdy = np.where(d >= 0, d, -d - 1)
        sgd = np.where(d >= 0, 1.0, -1.0)
        ksy = rz.iy[None, :] + eig
        coly[idx] = -0.5 * (t2[ksy, rz.jy[None, :]]
                            + sgd * t2[kdy, rz.jy[None, :]]) \
            * rz.wy_half[None, :] * whg
    # edge-edge: all row pairs in one GEMM, then gathers
    ng = len(groups)
    gi, gj = np.triu_indices(ng)
    u = cmr.T @ (core_xx @ (yrow[gi] * yrow[gj]).T)  # (2nx+1, np)
    zee = np.zeros((ne, ne), complex)
    for p, (g, h) in enumerate(zip(gi, gj)):
        ia, ib = groups[g], groups[h]
        kd = np.abs(ei[ia][:, None] - ei[ib][None, :])
        ks = ei[ia][:, None] + ei[ib][None, :]
        blk = -0.5 * (u[kd, p] + u[ks, p]) \
            * wh_e[ia][:, None] * wh_e[ib][None, :]
        zee[np.ix_(ia, ib)] = blk
        if g != h:
            zee[np.ix_(ib, ia)] = blk.T
    return colx, coly, zee


def assemble_with_edges(rz, freq, xp=np):
    """(zz, edges): augmented (n+ne) matrix. The rect block fills
    on xp (GPU fill for board-scale) and lands on the host; the
    edge borders are host GEMMs + gathers (O(rows) GEMMs)."""
    z = rz.assemble(freq, xp=xp)
    if xp is not np:
        z = xp.asnumpy(z)
        from .rooftop import _free_pool
        _free_pool(xp)
    edges = edge_dofs(rz)
    ne = len(edges)
    n = rz.n
    zz = np.zeros((n + ne, n + ne), complex)
    zz[:n, :n] = z
    del z
    if ne == 0:
        return zz, edges
    colx, coly, zee = _edge_blocks(rz, freq, edges)
    zz[n:, :rz.nux] = colx
    zz[:rz.nux, n:] = colx.T
    zz[n:, rz.nux:n] = coly
    zz[rz.nux:n, n:] = coly.T
    zz[n:, n:] = zee
    return zz, edges


def nport_y_edges(rz, freq, ports, xp=np):
    """N x N wall-gap Y of the edge-augmented system. Same
    convention as mom.ports.nport_y: ports = [(side, level, ysel)]
    (level ignored - v1 is single-level), unexcited gaps are
    shorts, xa ports carry the mirror sign on row+column. Wall
    edge DOFs inside the ysel window carry the same gap voltage
    (profile integral = dy matches the rect units) and sum into
    the port current. xp=cupy: GPU rect fill + equilibrated
    FGMRES-IR solve of the augmented system."""
    zz, edges = assemble_with_edges(rz, freq, xp=xp)
    n = rz.n
    ne = len(edges)
    ei = np.array([e[0] for e in edges]) if ne \
        else np.empty(0, int)
    ej = np.array([e[1] for e in edges]) if ne \
        else np.empty(0, int)
    vs, sels, sgn = [], [], []
    for side, _level, ysel in ports:
        v = np.zeros(n + ne)
        vr, sr = rz.wall_port_rhs(side, ysel=ysel)
        v[:n] = vr
        iw = 0 if side == 'x0' else rz.nx
        m = ei == iw
        if ysel is not None:
            m &= (ej >= ysel[0]) & (ej < ysel[1])
        we = np.where(m)[0]
        v[n + we] = rz.b / rz.ny
        vs.append(v)
        sels.append(np.concatenate([sr, n + we]))
        sgn.append(1.0 if side == 'x0' else -1.0)
    rhs = np.stack([g * v for g, v in zip(sgn, vs)], axis=1)
    if xp is np:
        sol = np.linalg.solve(zz, rhs)
    else:
        from .gpu import solve_mixed
        from .rooftop import _free_pool
        zd = xp.asarray(zz)
        del zz
        sol, _, _ = solve_mixed(zd, xp.asarray(rhs), xp)
        sol = xp.asnumpy(sol)
        del zd
        _free_pool(xp)
    npo = len(ports)
    y = np.empty((npo, npo), complex)
    for p in range(npo):
        for q in range(npo):
            y[p, q] = sgn[p] * np.sum(sol[sels[p], q]) \
                * (rz.b / rz.ny)
    return y


def two_port_y_edges(rz, freq):
    """Whole-wall 2x2 Y (the Z0-ladder driver)."""
    return nport_y_edges(rz, freq,
                         [('x0', 0, None), ('xa', 0, None)])
