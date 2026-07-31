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
the same lattice tables as the fill: per edge, one small
lattice-GEMM + gather (the via-column trick). Edge functions are
border DOFs - O(perimeter) of them. v1 scope: x-directed current,
y-edges, single-level RooftopZ, wall-gap ports (the Z0-ladder
physics). Augmentation only: the rect basis stays; edges off =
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


def assemble_with_edges(rz, freq):
    """(zz, edges): augmented (n+ne) matrix; edge couplings via
    per-edge lattice-GEMM + gather."""
    t = rz._tables()
    z = rz.assemble(freq)
    edges = edge_dofs(rz)
    ne = len(edges)
    n = rz.n
    zz = np.zeros((n + ne, n + ne), complex)
    zz[:n, :n] = z
    if ne == 0:
        return zz, edges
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
    m_n = len(kx)
    em = np.where(np.arange(m_n) == 0, 1.0, 2.0)
    en = np.where(np.arange(len(ky)) == 0, 1.0, 2.0)
    fx = dx * np.sinc(kx * dx / 2 / np.pi) ** 2
    fy = dy * np.sinc(ky * dy / 2 / np.pi)
    gxw = dx * np.sinc(kx * dx / 2 / np.pi)
    gyw = dy * np.sinc(ky * dy / 2 / np.pi) ** 2
    tc, ts = edge_transforms(ky, dy)
    # modal weights (minus sign of Z = -<B,E(B)> included)
    core_xx = (em[:, None] / a) * (2.0 / b) * gxx * \
        (fx * fx)[:, None]
    core_xy = (2.0 / a) * (en[None, :] / b) * gxy * \
        (fx * gxw)[:, None]
    ei = np.array([e[0] for e in edges])
    ej = np.array([e[1] for e in edges])
    ek = np.array([e[2] for e in edges])
    wh_e = np.where((ei == 0) | (ei == nx), 0.5, 1.0)
    # edge y-rows (ne, N): lower at y=j dy: sin(ky y)Tc+cos(ky y)Ts
    # upper at y=(j+1)dy: sin Tc - cos Ts
    yl = np.where(ek == 0, ej, ej + 1) * dy
    sin_e = np.sin(np.outer(yl, ky))
    cos_e = np.cos(np.outer(yl, ky))
    sgn = np.where(ek == 0, 1.0, -1.0)[:, None]
    yrow = sin_e * tc[None, :] + sgn * cos_e * ts[None, :]
    cosx_e = np.cos(np.outer(kx, ei * dx))       # (M, ne)
    # lattice tables shared by the gathers
    cmr = t["cmr"]                                # cos(pi m r/nx)
    yhalf = fy[:, None] * np.sin(
        np.outer(ky, (np.arange(ny) + 0.5) * dy))   # (N, ny)
    ycosl = gyw[:, None] * np.cos(
        np.outer(ky, np.arange(ny + 1) * dy))       # (N, ny+1)
    sxhalf = np.sin(np.outer(kx,
                             (np.arange(nx) + 0.5) * dx))  # (M,nx)
    # --- per-edge couplings ---
    # core_* carry the dyad WITHOUT the overall minus of
    # Z = -<B, E(B)>; each coupling below applies it explicitly
    for e in range(ne):
        s_e = (core_xx * cosx_e[:, e][:, None])   # (M, N)
        # edge -> regular x: Q[r, jp] = sum_mn core cosx_e
        #   cmr[m,r] yrow_e[n] yhalf[n,jp]; gather at (i_p, j_p)
        q = -(cmr.T @ ((s_e * yrow[e][None, :]) @ yhalf))
        col = q[rz.ix, rz.jx] * rz.wx_half * wh_e[e]
        zz[n + e, :rz.nux] = col
        zz[:rz.nux, n + e] = col
        # edge -> regular y (cross-pol): x-factor sin half-lattice,
        # y-factor gyw cos integer lattice
        s_xy = (core_xy * cosx_e[:, e][:, None])
        q2 = -(sxhalf.T @ ((s_xy * yrow[e][None, :]) @ ycosl))
        col2 = q2[rz.iy, rz.jy] * rz.wy_half * wh_e[e]
        zz[n + e, rz.nux:n] = col2
        zz[rz.nux:n, n + e] = col2
        # edge -> edge (e onto all f): small GEMMs
        v = (s_e * yrow[e][None, :]) @ yrow.T     # (M, ne)
        row = -np.sum(cosx_e * v, axis=0) * wh_e * wh_e[e]
        zz[n + e, n:] = row
    # symmetrize the edge block exactly
    zz[n:, n:] = 0.5 * (zz[n:, n:] + zz[n:, n:].T)
    return zz, edges


def two_port_y_edges(rz, freq):
    """Wall-gap 2x2 Y of the edge-augmented system (edge dofs at
    the walls carry the same gap voltage; profile integral = dy
    matches the rect units)."""
    zz, edges = assemble_with_edges(rz, freq)
    n = rz.n
    ne = len(edges)
    ei = np.array([e[0] for e in edges]) if ne else np.array([])
    vs, sels = [], []
    for side, iw in (("x0", 0), ("xa", rz.nx)):
        v = np.zeros(n + ne)
        vr, sr = rz.wall_port_rhs(side)
        v[:n] = vr
        sel = [sr]
        if ne:
            we = np.where(ei == iw)[0]
            v[n + we] = rz.b / rz.ny
            sel.append(n + we)
        vs.append(v)
        sels.append(np.concatenate(sel))
    sgn = [1.0, -1.0]
    sol = np.linalg.solve(zz, np.stack(
        [g * v for g, v in zip(sgn, vs)], axis=1))
    y = np.empty((2, 2), complex)
    for p in range(2):
        for q in range(2):
            y[p, q] = sgn[p] * np.sum(
                sol[sels[p], q]) * (rz.b / rz.ny)
    return y
