# SPDX-License-Identifier: Apache-2.0
"""Shielded layered Green's functions (M3.2a).

Rectangular PEC box: x in [0,a], y in [0,b], PEC side walls, PEC
ground at z=0, PEC cover at z=c. Dielectric layers stack bottom-up in
z; surface currents live at ONE layer interface z=h (single metal
level; multi-level needs Michalski formulation-C care - out of scope).

Spectral modal sum, e^{+jwt} (consistent with mom.efie):
  kx_m = m pi/a, ky_n = n pi/b. Per mode, a transmission-line solve
  up/down the stack (PEC short at both ends) gives the parallel input
  impedances Z_TM, Z_TE seen by the current sheet. Then
    Gxx~  = -(kx^2 Z_TM + ky^2 Z_TE)/krho^2      (Ex from Jx)
    Gyy~  = -(ky^2 Z_TM + kx^2 Z_TE)/krho^2
    Gxy~  = -kx ky (Z_TM - Z_TE)/krho^2
    G_A~  = Z_TE/(jw)              (vector potential, xx = yy)
    K_Phi~= jw (Z_TM - Z_TE)/krho^2       (scalar potential)
  Free-space (both sides open) limits, e^{+jwt}, Im(kz) <= 0:
    Z_TM -> kz/(2 w eps),  Z_TE -> w mu/(2 kz),
    G_A~ -> mu/(2 j kz),   K_Phi~ -> 1/(2 j eps kz).
Mode functions (Galerkin bookkeeping lives in mom.rooftop):
  Jx, Ex ~ cos(kx x) sin(ky y)   [m >= 0, n >= 1]
  Jy, Ey ~ sin(kx x) cos(ky y)   [m >= 1, n >= 0]
  charge, potential ~ sin sin    [m, n >= 1]
Completeness weights: eps_m/a per cos-index (eps_0=1 else 2), 2/a per
sin-index. Units SI (m, Hz); eps_r may be complex (loss: eps'' > 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi
C0 = 299792458.0


def xp_of(a):
    """numpy-or-cupy of an array, without importing cupy for numpy
    input (M3.5: one code path fills on either device)."""
    if type(a).__module__.split(".")[0] == "cupy":
        import cupy
        return cupy
    return np


@dataclass(frozen=True)
class Stack:
    """Layers bottom-up: ((eps_r, t_m), ...); metal at interface
    `iface` = top of layer iface-1 (1 <= iface <= len(layers)-1)."""
    layers: tuple
    iface: int

    def __post_init__(self):
        n = len(self.layers)
        if not (n >= 2 and 1 <= self.iface <= n - 1):
            raise ValueError("need >=2 layers, 1<=iface<=n-1")

    @property
    def height(self):
        return float(sum(t for _, t in self.layers))

    @property
    def z_metal(self):
        return float(sum(t for _, t in self.layers[:self.iface]))


def _safe_tan(z):
    """tan(x+jy) = (tan x + j tanh y)/(1 - j tan x tanh y); tanh
    saturates, so this never overflows for large |Im| (evanescent
    thick layers), unlike np.tan."""
    xp = xp_of(z)
    tx = xp.tan(xp.real(z))
    ty = xp.tanh(xp.imag(z))
    return (tx + 1j * ty) / (1.0 - 1j * tx * ty)


def kz_of(k2, krho2):
    """kz = sqrt(k^2 - krho^2), branch Im(kz) <= 0 (e^{-j kz z} decays
    for z>0 under e^{+jwt})."""
    xp = xp_of(krho2)
    kz = xp.sqrt(xp.asarray(k2 - krho2, complex))
    return xp.where(kz.imag > 0, -kz, kz)


def _cascade(z_load_over_zc, zc, kz, d):
    """Impedance transform through one layer, normalized to avoid
    overflow: zin/zc = (zl + j t)/(1 + j zl t), t = tan(kz d)."""
    t = _safe_tan(kz * d)
    zl = z_load_over_zc
    return (zl + 1j * t) / (1.0 + 1j * zl * t)


def z_pars(freq, krho2, stack, wall_zs=0.0):
    """(Z_TM, Z_TE) seen by the current sheet at stack.iface: the
    TL cascades looking down and up, in parallel. Vectorized over
    krho2 (any shape). wall_zs terminates the floor/cover with a
    Leontovich surface impedance Rs(1+j) instead of the PEC short
    (0.0) - conductor loss of the reference planes."""
    w = 2 * np.pi * freq
    krho2 = xp_of(krho2).asarray(krho2, float)
    ztm, zte = [], []
    for half in (stack.layers[:stack.iface][::-1],
                 stack.layers[stack.iface:]):
        # walk away from the interface toward the wall termination
        zn_tm = zn_te = None
        # build from the wall back: iterate from far end
        for eps_r, d in half[::-1]:
            k2 = w * w * MU0 * EPS0 * eps_r
            kz = kz_of(k2, krho2)
            zc_tm = kz / (w * EPS0 * eps_r)
            zc_te = w * MU0 / kz
            if zn_tm is None:
                zn_tm = _cascade(wall_zs / zc_tm, zc_tm, kz, d)
                zn_te = _cascade(wall_zs / zc_te, zc_te, kz, d)
                prev_tm, prev_te = zc_tm, zc_te
            else:
                zn_tm = _cascade(zn_tm * prev_tm / zc_tm, zc_tm, kz, d)
                zn_te = _cascade(zn_te * prev_te / zc_te, zc_te, kz, d)
                prev_tm, prev_te = zc_tm, zc_te
        ztm.append(zn_tm * prev_tm)
        zte.append(zn_te * prev_te)
    y_tm = 1.0 / ztm[0] + 1.0 / ztm[1]
    y_te = 1.0 / zte[0] + 1.0 / zte[1]
    return 1.0 / y_tm, 1.0 / y_te


def y_total(freq, krho2, stack):
    """Y_up + Y_down per polarization (poles of Z_par are its zeros:
    the box resonances). Returns (Y_TM, Y_TE)."""
    z_tm, z_te = z_pars(freq, krho2, stack)
    return 1.0 / z_tm, 1.0 / z_te


def _iface_ladder(freq, krho2, stack, wall_zs=0.0):
    """Per-interface TL state for the multi-level solver (M3.3a).
    Interfaces are indexed 1..N-1 (between layers i-1 and i). For
    each interface: (Zdn, Zup) looking toward floor / cover, per
    polarization. One bottom-up and one top-down cascade pass."""
    w = 2 * np.pi * freq
    krho2 = xp_of(krho2).asarray(krho2, float)
    n = len(stack.layers)
    lay = []
    for eps_r, d in stack.layers:
        k2 = w * w * MU0 * EPS0 * eps_r
        kz = kz_of(k2, krho2)
        lay.append((kz, kz / (w * EPS0 * eps_r), w * MU0 / kz, d))
    zdn = {}
    zt = zs_n = None
    for i, (kz, zctm, zcte, d) in enumerate(lay):
        # impedance looking DOWN from the top of layer i
        if i == 0:
            zt = _cascade(wall_zs / zctm, zctm, kz, d) * zctm
            zs_n = _cascade(wall_zs / zcte, zcte, kz, d) * zcte
        else:
            zt = _cascade(zt / zctm, zctm, kz, d) * zctm
            zs_n = _cascade(zs_n / zcte, zcte, kz, d) * zcte
        zdn[i + 1] = (zt, zs_n)
    zup = {}
    zt = zs_n = None
    for i in range(n - 1, -1, -1):
        kz, zctm, zcte, d = lay[i]
        # impedance looking UP from the bottom of layer i
        if i == n - 1:
            zt = _cascade(wall_zs / zctm, zctm, kz, d) * zctm
            zs_n = _cascade(wall_zs / zcte, zcte, kz, d) * zcte
        else:
            zt = _cascade(zt / zctm, zctm, kz, d) * zctm
            zs_n = _cascade(zs_n / zcte, zcte, kz, d) * zcte
        zup[i] = (zt, zs_n)
    return lay, zdn, zup


def _vratio(kz, zc, d, z_load):
    """Voltage transfer across one passive layer toward its load:
    V(far)/V(near) = 2 e^{-j kz d} / [(1 + zc/zl)
    + (1 - zc/zl) e^{-2j kz d}] - every exponential decays for
    Im(kz) <= 0, so this never overflows (evanescent-thick safe)."""
    e = xp_of(kz).exp(-1j * kz * d)
    r = zc / z_load
    return 2.0 * e / ((1.0 + r) + (1.0 - r) * e * e)


def z_transfer(freq, krho2, stack, i_src, i_obs, wall_zs=0.0):
    """(Zt_TM, Zt_TE): voltage at interface i_obs per unit sheet
    current at interface i_src (M3.3a transfer immittance). Equals
    z_pars at i_obs == i_src, and is reciprocal in (i_src, i_obs) by
    TL network theory. Interfaces 1..len(layers)-1."""
    lay, zdn, zup = _iface_ladder(freq, krho2, stack, wall_zs)
    lo, hi = min(i_src, i_obs), max(i_src, i_obs)
    ztm_par = 1.0 / (1.0 / zdn[i_src][0] + 1.0 / zup[i_src][0])
    zte_par = 1.0 / (1.0 / zdn[i_src][1] + 1.0 / zup[i_src][1])
    xp = xp_of(ztm_par)
    ttm = xp.ones_like(ztm_par)
    tte = xp.ones_like(zte_par)
    if i_obs > i_src:
        # walk UP through layers lo..hi-1; load at the top of layer
        # i is zup[i+1]... looking up FROM interface i+1 = zup[i+1]
        for i in range(lo, hi):
            kz, zctm, zcte, d = lay[i]
            ttm = ttm * _vratio(kz, zctm, d, zup[i + 1][0])
            tte = tte * _vratio(kz, zcte, d, zup[i + 1][1])
    elif i_obs < i_src:
        # walk DOWN through layers hi-1..lo; load looking down from
        # interface i = zdn[i]
        for i in range(hi - 1, lo - 1, -1):
            kz, zctm, zcte, d = lay[i]
            ttm = ttm * _vratio(kz, zctm, d, zdn[i][0])
            tte = tte * _vratio(kz, zcte, d, zdn[i][1])
    return ztm_par * ttm, zte_par * tte


def spectral_dyad(freq, kx, ky, stack):
    """(Gxx~, Gxy~, Gyy~) at mode grid kx x ky (broadcast); Ex~ =
    Gxx~ Jx~ + Gxy~ Jy~. Requires krho2 > 0 (no (0,0) mode)."""
    kx = np.asarray(kx, float)
    ky = np.asarray(ky, float)
    kx2 = kx * kx
    ky2 = ky * ky
    krho2 = kx2 + ky2
    z_tm, z_te = z_pars(freq, krho2, stack)
    gxx = -(kx2 * z_tm + ky2 * z_te) / krho2
    gyy = -(ky2 * z_tm + kx2 * z_te) / krho2
    gxy = -kx * ky * (z_tm - z_te) / krho2
    return gxx, gxy, gyy


def ga_kphi(freq, krho2, stack):
    """(G_A~, K_Phi~): mixed-potential split. Identity (regression):
    Gxx~ = -jw G_A~ + j kx^2 K_Phi~/w, checked in tests."""
    w = 2 * np.pi * freq
    krho2 = np.asarray(krho2, float)
    z_tm, z_te = z_pars(freq, krho2, stack)
    return z_te / (1j * w), 1j * w * (z_tm - z_te) / krho2


def _lanczos(m, mmax):
    x = np.pi * m / (mmax + 1)
    s = np.ones_like(x)
    nz = x != 0
    s[nz] = np.sin(x[nz]) / x[nz]
    return s


def kphi_point(freq, stack, a, b, src, dst, mmax, nmax,
               smooth=True):
    """Real-space K_Phi(dst|src), both on the metal plane. sin-sin
    modes, m,n >= 1; Lanczos sigma smoothing tames the oscillatory
    algebraic tail of the truncated sum."""
    m = np.arange(1, mmax + 1)
    n = np.arange(1, nmax + 1)
    kx = m * np.pi / a
    ky = n * np.pi / b
    krho2 = kx[:, None] ** 2 + ky[None, :] ** 2
    _, kphi = ga_kphi(freq, krho2, stack)
    wx = np.sin(kx * src[0]) * np.sin(kx * dst[0])
    wy = np.sin(ky * src[1]) * np.sin(ky * dst[1])
    if smooth:
        wx = wx * _lanczos(m.astype(float), mmax)
        wy = wy * _lanczos(n.astype(float), nmax)
    return (2.0 / a) * (2.0 / b) * np.einsum('m,n,mn->', wx, wy, kphi)


def ga_xx_point(freq, stack, a, b, src, dst, mmax, nmax,
                smooth=True):
    """Real-space G_A^xx(dst|src) on the metal plane. cos-sin modes,
    m >= 0, n >= 1, Neumann weight eps_m."""
    m = np.arange(0, mmax + 1)
    n = np.arange(1, nmax + 1)
    kx = m * np.pi / a
    ky = n * np.pi / b
    krho2 = kx[:, None] ** 2 + ky[None, :] ** 2
    ga, _ = ga_kphi(freq, krho2, stack)
    em = np.where(m == 0, 1.0, 2.0)
    wx = em * np.cos(kx * src[0]) * np.cos(kx * dst[0])
    wy = np.sin(ky * src[1]) * np.sin(ky * dst[1])
    if smooth:
        wx = wx * _lanczos(m.astype(float), mmax)
        wy = wy * _lanczos(n.astype(float), nmax)
    return (1.0 / a) * (2.0 / b) * np.einsum('m,n,mn->', wx, wy, ga)


def _line_profile(kz, span, dz):
    """Voltage shape on a shorted line: sin(kz(span-dz))/sin(kz span)
    in the overflow-stable form e^{-j kz dz}(1-e^{-2j kz(span-dz)}) /
    (1-e^{-2j kz span}) (Im kz <= 0 makes every exponential decay)."""
    e = np.exp
    return (e(-1j * kz * dz) * (1 - e(-2j * kz * (span - dz)))
            / (1 - e(-2j * kz * span)))


def uniform_box_ga_kphi_point(freq, eps_r, a, b, c, h, src, dst,
                              mmax, nmax):
    """(G_A^xx, K_Phi) real-space for a UNIFORM-fill box only, with
    the observation allowed OFF the metal plane (dst z in (0,c)). In
    a uniform fill the TM and TE lines share kz, so both kernels
    scale by the same shorted-line profile away from the source
    plane; the e^{-krho dz} decay makes the modal sum absolutely
    convergent (unlike z=z', which is only sigma-summable)."""
    st = Stack(((eps_r, h), (eps_r, c - h)), 1)
    w = 2 * np.pi * freq
    k2 = w * w * MU0 * EPS0 * eps_r
    dz = dst[2] - h

    def val(kx_w, ky_w, kx, ky, which):
        krho2 = kx[:, None] ** 2 + ky[None, :] ** 2
        ga, kphi = ga_kphi(freq, krho2, st)
        kz = kz_of(k2, krho2)
        s = (_line_profile(kz, c - h, dz) if dz >= 0
             else _line_profile(kz, h, -dz))
        g = (ga if which == 'ga' else kphi) * s
        return np.einsum('m,n,mn->', kx_w, ky_w, g)

    m = np.arange(0, mmax + 1)
    n1 = np.arange(1, nmax + 1)
    kxc = m * np.pi / a
    kys = n1 * np.pi / b
    em = np.where(m == 0, 1.0, 2.0)
    ga_v = (1.0 / a) * (2.0 / b) * val(
        em * np.cos(kxc * src[0]) * np.cos(kxc * dst[0]),
        np.sin(kys * src[1]) * np.sin(kys * dst[1]), kxc, kys, 'ga')
    m1 = np.arange(1, mmax + 1)
    kxs = m1 * np.pi / a
    kphi_v = (2.0 / a) * (2.0 / b) * val(
        np.sin(kxs * src[0]) * np.sin(kxs * dst[0]),
        np.sin(kys * src[1]) * np.sin(kys * dst[1]), kxs, kys, 'kphi')
    return ga_v, kphi_v


def image_sum_uniform(kind, k, eps, a, b, c, src, dst, nimg):
    """Analytic cross-check for a UNIFORM-fill box: PEC-image lattice
    of e^{-jkR}/(4 pi R). kind='kphi' (point charge / eps, sign
    sx*sy*sz) or 'ga_xx' (x-directed current * mu0, sign sy*sz —
    reflection across the x walls preserves a normal current, across
    y/z walls reverses a tangential one). src/dst = (x, y, z)."""
    p = np.arange(-nimg, nimg + 1)
    px, py, pz = np.meshgrid(p, p, p, indexing='ij')
    tot = 0.0 + 0.0j
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                xi = 2 * a * px + sx * src[0]
                yi = 2 * b * py + sy * src[1]
                zi = 2 * c * pz + sz * src[2]
                r = np.sqrt((dst[0] - xi) ** 2 + (dst[1] - yi) ** 2
                            + (dst[2] - zi) ** 2)
                sgn = (sx * sy * sz) if kind == 'kphi' else (sy * sz)
                tot += sgn * np.sum(np.exp(-1j * k * r) / r)
    tot /= 4 * np.pi
    return tot / eps if kind == 'kphi' else MU0 * tot
