# SPDX-License-Identifier: Apache-2.0
"""Vias + interior ports for the shielded multi-level solver (M3.3c).

A via DOF = uniform vertical current tube over ONE cell footprint
spanning ONE dielectric layer between two metal interfaces (thru-via
= stacked DOFs; M3.4 adds their cross-layer mutual z-coupling via
the chained current integral cross_layer_x, validated against the
stacked dense reference tl_stack_bvp). Per box mode, vertical
current excites the TM line only (Jz makes no Hz):

    series source density  v_s(z) = -g j~z
    longitudinal field     Ez(z)  = -g I_line(z) - j~z/(j w eps)
    g = krho / (j w eps0 eps_r)

(the SECOND Ez term is the direct source term from Ampere's law -
z-curl of H gives j w eps Ez = -krho I - j~z; dropping it loses the
cell's own reactance. j~z is the CURRENT DENSITY coefficient: the
via DOF is total current I_v, density I_v/(dx dy).)

(the sign of g enters Z_vh once; it is pinned by the grounded-stub
inductance test). The TL section Green's function on the via's layer,
with end loads from the interface ladder (impedances looking OUT):

    G_I(z, z') = kz f_lo(z<) f_hi(z>) / (j Zc W)
    f_lo = cos(kz z) + j (Z_lo/Zc) sin(kz z)
    f_hi = cos(kz (d-z)) + j (Z_hi/Zc) sin(kz (d-z))
    W = kz [ (1 + rl rh) sin(kz d) - j (rl + rh) cos(kz d) ]

G_I is continuous at z = z' (only V jumps), so Gauss quadrature of
the z-integrals converges spectrally; for our mode range
|Im kz| d <= ~40 the direct trig evaluation cannot overflow float64
(guarded). tl_section_bvp is the brute-force ground truth the
closed forms are gated against BEFORE they touch the matrix.

Coupling normalization is pinned to the validated horizontal dyad:
the same V -> Et chain gives Ex = (kx/krho) V phi_x, which for a
horizontal source reproduces Gxx~'s TM part exactly.

Junction continuity is pulse-charge style: the via end charge lives
in the junction cell with the strips' rooftop divergence; the shared
potential enforces KCL at cell level (no attachment modes).

Interior port: unit series voltage on a via DOF; Zin = 1/I_via.
"""
from __future__ import annotations

import numpy as np

from .shielded import EPS0, _iface_ladder, _vratio, xp_of


def tl_section_bvp(kz, zc, d, z_lo, z_hi, npts=3001):
    """Dense FD reference: uniform section [0, d] terminated by
    z_lo / z_hi (looking out), UNIT-density series voltage source
    over the whole section. Returns (z, V, I)."""
    z = np.linspace(0.0, d, npts)
    h = z[1] - z[0]
    n = npts
    a = np.zeros((2 * n, 2 * n), complex)
    b = np.zeros(2 * n, complex)
    for i in range(n - 1):
        a[i, i] = -1.0
        a[i, i + 1] = 1.0
        a[i, n + i] = 0.5 * 1j * kz * zc * h
        a[i, n + i + 1] = 0.5 * 1j * kz * zc * h
        b[i] = h
        a[n + i, n + i] = -1.0
        a[n + i, n + i + 1] = 1.0
        a[n + i, i] = 0.5 * 1j * (kz / zc) * h
        a[n + i, i + 1] = 0.5 * 1j * (kz / zc) * h
    a[n - 1, 0] = 1.0
    a[n - 1, n] = z_lo
    a[2 * n - 1, n - 1] = 1.0
    a[2 * n - 1, 2 * n - 1] = -z_hi
    x = np.linalg.solve(a, b)
    return z, x[:n], x[n:]


def tl_stack_bvp(sections, src_idx, z_lo, z_hi, npts_per=1200):
    """Dense FD reference over a CASCADE of uniform sections
    [(kz, zc, d), ...], UNIT-density series source over section
    src_idx only, terminated z_lo / z_hi (looking out) at the outer
    ends. V and I continuous at the joints. Returns (z, V, I,
    bounds) with bounds = cumulative section edges. The stacked
    ground truth for the M3.4 cross-layer via mutuals."""
    zs, kzs, zcs, src = [], [], [], []
    z0 = 0.0
    bounds = [0.0]
    for s, (kz, zc, d) in enumerate(sections):
        pts = np.linspace(z0, z0 + d, npts_per + 1)
        take = pts if s == 0 else pts[1:]
        zs.append(take)
        kzs.append(np.full(len(pts) - 1, kz, complex))
        zcs.append(np.full(len(pts) - 1, zc, complex))
        src.append(np.full(len(pts) - 1, 1.0 if s == src_idx
                           else 0.0))
        z0 += d
        bounds.append(z0)
    z = np.concatenate(zs)
    kz_e = np.concatenate(kzs)      # per-interval parameters
    zc_e = np.concatenate(zcs)
    src_e = np.concatenate(src)
    n = len(z)
    a = np.zeros((2 * n, 2 * n), complex)
    b = np.zeros(2 * n, complex)
    for i in range(n - 1):
        h = z[i + 1] - z[i]
        a[i, i] = -1.0
        a[i, i + 1] = 1.0
        a[i, n + i] = 0.5 * 1j * kz_e[i] * zc_e[i] * h
        a[i, n + i + 1] = 0.5 * 1j * kz_e[i] * zc_e[i] * h
        b[i] = h * src_e[i]
        a[n + i, n + i] = -1.0
        a[n + i, n + i + 1] = 1.0
        a[n + i, i] = 0.5 * 1j * (kz_e[i] / zc_e[i]) * h
        a[n + i, i + 1] = 0.5 * 1j * (kz_e[i] / zc_e[i]) * h
    a[n - 1, 0] = 1.0
    a[n - 1, n] = z_lo
    a[2 * n - 1, n - 1] = 1.0
    a[2 * n - 1, 2 * n - 1] = -z_hi
    x = np.linalg.solve(a, b)
    return z, x[:n], x[n:], bounds


def _flo(kz, rl, z):
    xp = xp_of(kz)
    return xp.cos(kz * z) + 1j * rl * xp.sin(kz * z)


def _fhi(kz, rh, d, z):
    xp = xp_of(kz)
    return xp.cos(kz * (d - z)) + 1j * rh * xp.sin(kz * (d - z))


def _wro(kz, rl, rh, d):
    xp = xp_of(kz)
    return kz * ((1 + rl * rh) * xp.sin(kz * d)
                 - 1j * (rl + rh) * xp.cos(kz * d))


def _dbl_exact(kz, zc, rl, rh, d):
    """Exact int_0^d int_0^d G_I dz dz' in the decaying-exponential
    basis (numerically stable for arbitrary |Im kz| d):
      G_I 2 zc [1 - rho_l rho_h E2] = E(|z-z'|) + rho_l E(z+z')
        + rho_h E(2d-z-z') + rho_l rho_h E2 E(-(z-z'))
    with E(x) = e^{-j kz x} (|E| <= 1 for Im kz <= 0),
    E2 = E(2d), rho = (1 - r)/(1 + r)."""
    xp = xp_of(kz)
    with np.errstate(over="ignore", invalid="ignore"):
        rol = (1.0 - rl) / (1.0 + rl)
        roh = (1.0 - rh) / (1.0 + rh)
        jk = 1j * kz
        e1 = xp.exp(-jk * d)
        e2 = e1 * e1
        t1 = 2.0 * (d - (1.0 - e1) / jk) / jk
        tref = 2.0 / jk * ((1.0 - e1) / jk - (1.0 - e2) / (2 * jk))
        t4 = 2.0 * rol * roh * ((e1 - e2) / jk - d * e2) / jk
        return ((t1 + (rol + roh) * tref + t4)
                / (2.0 * zc * (1.0 - rol * roh * e2)))


def section_kernels(kz, zc, d, z_lo, z_hi, nq=16):
    """Per-mode closed-form responses of one uniform section with a
    UNIT-density series source over [0, d] (all array-valued over
    the mode grid):
      dbl   = int_0^d dz int_0^d dz' G_I(z, z')
      i_lo  = I(0)  = int G_I(0, z') dz'
      i_hi  = I(d)  = int G_I(d, z') dz'
    Gauss-Legendre in z (G_I continuous; spectral convergence)."""
    xp = xp_of(kz)
    # float64 headroom: worst intermediate is f_lo*f_hi ~ e^{2|kz|d}
    # before the ~e^{|kz|d} division by W; 2*650 < 708 = log(1e308).
    # Fine-grid boards reach |kz|d ~ 300 (dx ~ 0.03 mm).
    assert float(xp.max(xp.abs(xp.imag(kz)) * d)) < 650.0, \
        "kz*d overflow"
    rl = z_lo / zc
    rh = z_hi / zc
    pref = kz / (1j * zc * _wro(kz, rl, rh, d))
    xg, wg = np.polynomial.legendre.leggauss(nq)
    zq = 0.5 * d * (xg + 1.0)
    wq = 0.5 * d * wg
    fhi_q = [_fhi(kz, rh, d, z) for z in zq]
    # dbl = 2 int_0^d f_hi(z) F_lo(z) dz with the INNER integral
    # analytic: F_lo(z) = sin(kz z)/kz - j rl (cos(kz z) - 1)/kz.
    # The integrand is smooth in z BUT carries an exp(|kz|(2z-d))
    # boundary layer for evanescent modes - Gauss-16 is converged
    # only up to |Im kz| d ~ 15 (the M3.4 split-layer identity
    # caught 2e-4 errors at 31). Deep-evanescent modes use the
    # EXACT closed form in the decaying-exponential basis instead
    # (stable at any |kz| d; reflection coefficients
    # rho = (1-r)/(1+r) are well-conditioned there because the
    # outward ladder impedances approach the half-space zc ratios).
    dbl_g = 0.0
    for q in range(nq):
        f_lo_run = (xp.sin(kz * zq[q]) / kz
                    - 1j * rl * (xp.cos(kz * zq[q]) - 1.0) / kz)
        dbl_g = dbl_g + wq[q] * fhi_q[q] * f_lo_run
    dbl_g = 2.0 * pref * dbl_g
    dbl = xp.where(xp.abs(xp.imag(kz)) * d < 15.0, dbl_g,
                   _dbl_exact(kz, zc, rl, rh, d))
    # end-current weights: analytic (the Gauss form carries the
    # same evanescent boundary layer as dbl - exact is free here)
    i_flo = _int_flo(kz, rl, d)
    i_fhi = _int_fhi(kz, rh, d)
    i_lo = pref * _flo(kz, rl, 0.0) * i_fhi     # f_lo(0) = 1
    i_hi = pref * _fhi(kz, rh, d, d) * i_flo    # f_hi(d) = 1
    return {"dbl": dbl, "i_lo": i_lo, "i_hi": i_hi,
            "i_flo": i_flo, "i_fhi": i_fhi, "pref": pref}


def via_tm_tables(freq, krho2, stack, layer_idx, wall_zs=0.0):
    """Ladder + section kernels for vias in layer `layer_idx`
    (spanning interfaces layer_idx .. layer_idx+1). Also returns
    the TL voltage responses at BOTH section ends per unit-density
    source (v_lo = -z_lo*i_lo going out at the bottom, v_hi =
    +z_hi*i_hi at the top) and the ladder for propagating those
    voltages to other interfaces."""
    lay, zdn, zup = _iface_ladder(freq, krho2, stack, wall_zs)
    kz, zctm, _, d = lay[layer_idx]
    z_lo = zdn[layer_idx][0] if layer_idx >= 1 else None
    if layer_idx == 0:
        raise ValueError("via in the bottom layer touches the floor "
                         "wall; ground vias span layer 0..iface - "
                         "use z_lo = wall (0.0)")
    # top layer: the termination above is the PEC cover wall (the
    # mirror of the ground-via floor short)
    z_hi = zup[layer_idx + 1][0] if layer_idx + 1 <= len(lay) - 1 \
        else xp_of(zctm).zeros_like(zctm) + wall_zs
    k = section_kernels(kz, zctm, d, z_lo, z_hi)
    k.update({"kz": kz, "zc": zctm, "d": d, "lay": lay,
              "zdn": zdn, "zup": zup,
              "v_lo": -z_lo * k["i_lo"], "v_hi": z_hi * k["i_hi"]})
    return k


def ground_via_tm_tables(freq, krho2, stack, wall_zs=0.0):
    """Via spanning layer 0: bottom end ON the floor wall
    (z_lo = wall_zs, a short for PEC)."""
    lay, zdn, zup = _iface_ladder(freq, krho2, stack, wall_zs)
    kz, zctm, _, d = lay[0]
    z_lo = xp_of(zctm).zeros_like(zctm) + wall_zs
    z_hi = zup[1][0]
    k = section_kernels(kz, zctm, d, z_lo, z_hi)
    k.update({"kz": kz, "zc": zctm, "d": d, "lay": lay,
              "zdn": zdn, "zup": zup,
              "v_lo": -z_lo * k["i_lo"], "v_hi": z_hi * k["i_hi"]})
    return k


def _int_flo(kz, rl, d):
    """int_0^d f_lo dz (analytic)."""
    xp = xp_of(kz)
    return (xp.sin(kz * d) / kz
            - 1j * rl * (xp.cos(kz * d) - 1.0) / kz)


def _int_fhi(kz, rh, d):
    """int_0^d f_hi dz (analytic)."""
    xp = xp_of(kz)
    return (xp.sin(kz * d) / kz
            + 1j * rh * (1.0 - xp.cos(kz * d)) / kz)


def cross_layer_x(k, li, kind, lj):
    """X = int_{layer lj} I(z) dz per UNIT-density series source
    over the via section (li, kind) - the cross-layer analogue of
    `dbl` (M3.4). Current is CONTINUOUS across the shunt-free
    interface cascade, so: end current of the source section
    (i_hi / i_lo), times per-layer current transfer ratios
    (1 / f_hi(0) upward, 1 / f_lo(d) downward - the source-free
    shapes pinned to the outward terminations), times the analytic
    integral of the shape in layer lj. No direct term off the
    source layer. Validated against tl_stack_bvp."""
    lay, zdn, zup = k["lay"], k["zdn"], k["zup"]
    nlay = len(lay)
    top = li + 1
    bot = li if kind == 'span' else None

    def _rh(i, zc):
        # termination above layer i: interface ladder, or the PEC
        # cover wall for the topmost layer
        return (zup[i + 1][0] / zc) if i + 1 <= nlay - 1 else \
            xp_of(zc).zeros_like(zc)
    if lj >= top:
        cur = k["i_hi"]
        for i in range(top, lj):
            kz, zc, _, d = lay[i]
            cur = cur / _fhi(kz, _rh(i, zc), d, 0.0)
        kz, zc, _, d = lay[lj]
        rh = _rh(lj, zc)
        return cur * _int_fhi(kz, rh, d) / _fhi(kz, rh, d, 0.0)
    if bot is not None and lj < bot:
        cur = k["i_lo"]
        for i in range(bot - 1, lj, -1):
            kz, zc, _, d = lay[i]
            rl = (zdn[i][0] / zc) if i > 0 else \
                xp_of(zc).zeros_like(zc)        # floor short
            cur = cur / _flo(kz, rl, d)
        kz, zc, _, d = lay[lj]
        rl = (zdn[lj][0] / zc) if lj > 0 else xp_of(zc).zeros_like(zc)
        return cur * _int_flo(kz, rl, d) / _flo(kz, rl, d)
    raise ValueError("cross_layer_x called on the source layer")


VIA_SIGN = 1.0      # Z_vh sign convention; pinned by the grounded-
                    # stub test (inductive Im(Zin) > 0 at low f)


def _via_blocks_chunked(ml, freq, vias, xp, t):
    """via_blocks with the mode grid processed in m-axis chunks
    (M3.6): the full-grid via tables alone (~10 arrays through the
    interface ladder) exceed 24 GB VRAM on board-spanning nets.
    Accumulates the via-h GEMM partials (P += cmr[sl].T @ wx[sl])
    and the via-via reductions per chunk; live memory is
    O(chunk x N) + O(nv x levels x lattice x N) accumulators
    (nv is small on the chunked nets - they are drop-mode)."""
    a, b = ml.a, ml.b
    nx, ny = ml.nx, ml.ny
    dx, dy = a / nx, b / ny
    kx, ky = t["kx"], t["ky"]
    m_n = kx.shape[0]
    n_n = ky.shape[0]
    w = 2 * np.pi * freq
    nv = len(vias)
    n = ml.n
    nlev = len(ml.rz)
    sy = dy * xp.sinc(ky * dy / 2 / np.pi)
    fy = dy * xp.sinc(ky * dy / 2 / np.pi)
    gy = dy * xp.sinc(ky * dy / 2 / np.pi) ** 2
    dvv = xp.zeros((nv, nv), complex)
    # fold accumulators (see rooftop._kc_tables): mode-index
    # periodicity folds the m/n sums onto one 2nx x 2ny period in
    # exact c128; the lattice GEMMs after the loop are tiny.
    # krho2 slices come from the separable kx2/ky2 factors (no
    # full-grid arrays on the device).
    two_nx = t["cmr2"].shape[0]
    two_ny = t["cns2"].shape[0]
    px = [[xp.zeros((two_nx, two_ny), complex)
           for _ in range(nlev)] for _ in range(nv)]
    py = [[xp.zeros((two_nx, two_ny), complex)
           for _ in range(nlev)] for _ in range(nv)]

    def nfold(wv, alt):
        out = xp.zeros((wv.shape[0], two_ny), complex)
        for k0 in range(0, wv.shape[1], two_ny):
            blk = wv[:, k0:k0 + two_ny]
            if alt and (k0 // two_ny) % 2:
                out[:, :blk.shape[1]] -= blk
            else:
                out[:, :blk.shape[1]] += blk
        return out

    kinds = sorted({(li, kind) for li, ic, jc, kind in vias})
    from .via import ground_via_tm_tables, via_tm_tables
    # sub-chunk within fold blocks (sign depends only on kb; the
    # via tables' quadrature temps alone are ~16 chunk arrays)
    sub = max(1, (24 << 20) // (16 * n_n))
    subs = [(kb, m0, rem)
            for kb, b0 in enumerate(range(0, m_n, two_nx))
            for m0, rem in
            ((mm, mm - b0)
             for mm in range(b0, min(b0 + two_nx, m_n), sub))]
    for kb, m0, rem in subs:
        b0 = m0 - rem
        sl = slice(m0, min(m0 + sub, min(b0 + two_nx, m_n)))
        kxs = kx[sl]
        kr2 = t["kx2"][sl] + t["ky2"]
        if m0 == 0:
            kr2[0, 0] = 1.0   # (0,0) never used: sin(0) kills it
        krho = xp.sqrt(kr2)
        sx = dx * xp.sinc(kxs * dx / 2 / np.pi)
        fx = dx * xp.sinc(kxs * dx / 2 / np.pi) ** 2
        gx = dx * xp.sinc(kxs * dx / 2 / np.pi)
        tabs = {}
        for li, kind in kinds:
            tabs[(li, kind)] = (
                ground_via_tm_tables(freq, kr2, ml.stack)
                if kind == 'ground' else
                via_tm_tables(freq, kr2, ml.stack, li))
        tps = []
        for li, ic, jc, kind in vias:
            tps.append((sx[:, None] * sy[None, :]
                        * xp.sin(kxs * (ic + 0.5) * dx)[:, None]
                        * xp.sin(ky * (jc + 0.5) * dy)[None, :])
                       / (dx * dy))
        for p, (li, ic, jc, kind) in enumerate(vias):
            k = tabs[(li, kind)]
            eps_r = ml.stack.layers[li][0]
            g = krho / (1j * w * EPS0 * eps_r)
            eps = EPS0 * eps_r
            tp = tps[p]
            for q, (lj, ic2, jc2, kind2) in enumerate(vias):
                if q < p:
                    continue
                tq = tps[q]
                if (lj, kind2) == (li, kind):
                    val = xp.sum((2 / a) * (2 / b) * tp * tq
                                 * (-g * g * k["dbl"]
                                    + k["d"] / (1j * w * eps)))
                else:
                    xt = cross_layer_x(k, li, kind, lj)
                    g_j = krho / (1j * w * EPS0
                                  * ml.stack.layers[lj][0])
                    val = xp.sum((2 / a) * (2 / b) * tp * tq
                                 * (-g * g_j * xt))
                dvv[p, q] += val
                if q != p:
                    dvv[q, p] += val
            for ql in range(nlev):
                if_l = ml.ifaces[ql]
                vresp = _vresp_at(k, li, kind, if_l, ml.stack)
                wmode = VIA_SIGN * (2 / a) * (2 / b) * g * vresp \
                    * tp
                nr = wmode.shape[0]
                # wx projects via cmr (m: +1) and snv (n: (-1)^k);
                # wy via smu (m: (-1)^k) and cns (n: +1)
                wx = -wmode * (kxs[:, None] / krho) \
                    * fx[:, None] * fy[None, :]
                px[p][ql][rem:rem + nr] += nfold(wx, True)
                del wx
                wy = -wmode * (ky[None, :] / krho) \
                    * gx[:, None] * gy[None, :]
                if kb % 2:
                    py[p][ql][rem:rem + nr] -= nfold(wy, False)
                else:
                    py[p][ql][rem:rem + nr] += nfold(wy, False)
                del wy, wmode
    cols = xp.empty((n, nv), complex)
    for p in range(nv):
        for ql, r in enumerate(ml.rz):
            ix, jx, iy, jy, wxh, wyh = r._dofs_dev(xp)
            o = ml.off[ql]
            tx = t["cmr2"].T @ px[p][ql] @ t["snv2"]
            cols[o:o + r.nux, p] = tx[ix, jx + 1] * wxh
            ty = t["smu2"].T @ py[p][ql] @ t["cns2"]
            cols[o + r.nux:o + r.n, p] = ty[iy + 1, jy] * wyh
    return cols, dvv


def via_blocks(ml, freq, vias, xp=np):
    """(cols, dvv): via-to-horizontal coupling columns (n, nv) and
    the via-via block (nv, nv). Shared by the dense extension
    (extend_with_vias) and the M3.5 matrix-free bordered solve.
    Big mode grids on the GPU chunk over the m-axis (M3.6)."""
    from .rooftop import _CHUNK_MODES
    t = ml.rz[0]._tables_dev(xp)
    if xp is not np and \
            t["kx"].shape[0] * t["ky"].shape[0] > _CHUNK_MODES:
        return _via_blocks_chunked(ml, freq, vias, xp, t)
    a, b = ml.a, ml.b
    nx, ny = ml.nx, ml.ny
    dx, dy = a / nx, b / ny
    kx, ky = t["kx"], t["ky"]
    krho2 = t["krho2"]
    krho = xp.sqrt(krho2)
    w = 2 * np.pi * freq
    nv = len(vias)
    n = ml.n
    cols = xp.empty((n, nv), complex)
    dvv = xp.empty((nv, nv), complex)
    # via transverse transforms (sin-sin family, m,n >= 1 content;
    # m=0 or n=0 rows vanish through sin(0))
    sx = dx * xp.sinc(kx * dx / 2 / np.pi)
    sy = dy * xp.sinc(ky * dy / 2 / np.pi)
    tabs = {}
    xtabs = {}
    for p, (li, ic, jc, kind) in enumerate(vias):
        key = (li, kind)
        if key not in tabs:
            from .via import ground_via_tm_tables, via_tm_tables
            tabs[key] = (ground_via_tm_tables(freq, krho2, ml.stack)
                         if kind == 'ground' else
                         via_tm_tables(freq, krho2, ml.stack, li))
    for p, (li, ic, jc, kind) in enumerate(vias):
        k = tabs[(li, kind)]
        eps_r = ml.stack.layers[li][0]
        g = krho / (1j * w * EPS0 * eps_r)
        # transform of the UNIT-TOTAL-CURRENT tube: density
        # 1/(dx dy) over the cell
        tp = (sx[:, None] * sy[None, :]
              * xp.sin(kx * (ic + 0.5) * dx)[:, None]
              * xp.sin(ky * (jc + 0.5) * dy)[None, :]) / (dx * dy)
        # --- via-via: same layer = TL term + DIRECT term; cross
        # layer (M3.4) = -g_i g_j X with X the chained current
        # integral (no direct term off the source layer) ---
        eps = EPS0 * eps_r
        for q, (lj, ic2, jc2, kind2) in enumerate(vias):
            if q < p:
                continue
            tq = (sx[:, None] * sy[None, :]
                  * xp.sin(kx * (ic2 + 0.5) * dx)[:, None]
                  * xp.sin(ky * (jc2 + 0.5) * dy)[None, :]) \
                / (dx * dy)
            if (lj, kind2) == (li, kind):
                val = xp.sum((2 / a) * (2 / b) * tp * tq
                             * (-g * g * k["dbl"]
                                + k["d"] / (1j * w * eps)))
            else:
                ckey = (li, kind, lj)
                if ckey not in xtabs:
                    xtabs[ckey] = cross_layer_x(k, li, kind, lj)
                g_j = krho / (1j * w * EPS0
                              * ml.stack.layers[lj][0])
                val = xp.sum((2 / a) * (2 / b) * tp * tq
                             * (-g * g_j * xtabs[ckey]))
            dvv[p, q] = dvv[q, p] = val
        # --- via-horizontal, every level ---
        for ql, r in enumerate(ml.rz):
            if_l = ml.ifaces[ql]
            vresp = _vresp_at(k, li, kind, if_l, ml.stack)
            wmode = VIA_SIGN * (2 / a) * (2 / b) * g * vresp * tp
            col = _via_h_column(r, wmode, krho, kx, ky, t, xp)
            o = ml.off[ql]
            cols[o:o + r.n, p] = col
    return cols, dvv


def extend_with_vias(ml, freq, z, vias, xp=np, out=None):
    """Augment a MultiRooftopZ matrix with via DOFs. vias =
    [(layer_idx, ic, jc, kind), ...], kind in ('span', 'ground'):
    'span' = between interfaces layer_idx..layer_idx+1, 'ground' =
    layer 0 floor via (layer_idx must be 0). Returns the augmented
    (n+nv) x (n+nv) matrix (on xp). With `out` (preallocated, with
    Z already assembled into out[:n, :n] - the M3.5 no-copy path) z
    is ignored. M3.4: via-via coupling includes CROSS LAYER mutuals
    (chained current integral, cross_layer_x)."""
    n = ml.n
    nv = len(vias)
    if out is None:
        zz = xp.zeros((n + nv, n + nv), complex)
        zz[:n, :n] = z
    else:
        zz = out
    cols, dvv = via_blocks(ml, freq, vias, xp)
    zz[:n, n:] = cols
    zz[n:, :n] = cols.T
    zz[n:, n:] = dvv
    return zz


def _vresp_at(k, li, kind, if_l, stack):
    """TL voltage at interface if_l per unit-density via source.
    Section ends: bottom interface = li (or floor for ground vias),
    top interface = li + 1. Propagate outward with _vratio."""
    bot = li if kind == 'span' else None       # ground via: floor
    top = li + 1
    if if_l == top:
        v = k["v_hi"]
    elif bot is not None and if_l == bot:
        v = k["v_lo"]
    elif if_l > top:
        v = k["v_hi"]
        for i in range(top, if_l):
            kz, zctm, _, d = k["lay"][i]
            v = v * _vratio(kz, zctm, d, k["zup"][i + 1][0])
    elif bot is not None and if_l < bot:
        v = k["v_lo"]
        for i in range(bot - 1, if_l - 1, -1):
            kz, zctm, _, d = k["lay"][i]
            v = v * _vratio(kz, zctm, d, k["zdn"][i][0])
    else:
        v = xp_of(k["v_hi"]).zeros_like(k["v_hi"])
    return v


def _via_h_column(r, wmode, krho, kx, ky, t, xp=np):
    """<B_h, Ex/Ey from the via> for every DOF of one level:
    Ex = (kx/krho) V phi_cos_sin; test transforms are the level's
    rooftop transforms (Fx Fy / Gx Gy are inside t's prefactors -
    rebuild the bare transforms here). The DOF positions sit on the
    grid lattice, so the modal sum collapses onto the cos/sin GEMM
    tables (M3.5): two small GEMMs + an O(n) gather instead of the
    O(modes x dofs) einsum that was ~half the fill wall-clock."""
    a, b = r.a, r.b
    dx, dy = a / r.nx, b / r.ny
    fx = dx * xp.sinc(kx * dx / 2 / np.pi) ** 2
    fy = dy * xp.sinc(ky * dy / 2 / np.pi)
    gx = dx * xp.sinc(kx * dx / 2 / np.pi)
    gy = dy * xp.sinc(ky * dy / 2 / np.pi) ** 2
    wx = -wmode * (kx[:, None] / krho) * fx[:, None] * fy[None, :]
    wy = -wmode * (ky[None, :] / krho) * gx[:, None] * gy[None, :]
    ix, jx, iy, jy, wxh, wyh = r._dofs_dev(xp)
    col = xp.empty(r.n, complex)
    # cos(pi m i/nx) = cmr[m, i]; sin(pi n (j+1/2)/ny) = snv[n, j+1]
    tx = t["cmr"].T @ wx @ t["snv"]
    col[:r.nux] = tx[ix, jx + 1] * wxh
    # sin(pi m (i+1/2)/nx) = smu[m, i+1]; cos(pi n j/ny) = cns[n, j]
    ty = t["smu"].T @ wy @ t["cns"]
    col[r.nux:] = ty[iy + 1, jy] * wyh
    return col
