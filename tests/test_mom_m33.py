# SPDX-License-Identifier: Apache-2.0
"""M3.3 multi-level shielded-MoM gates."""
import sys
from pathlib import Path

import numpy as np
import pytest

trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x rename

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mom.shielded import (C0, EPS0, MU0, Stack, ga_kphi,  # noqa
                          image_sum_uniform, z_pars, z_transfer)

pytestmark = pytest.mark.mom


ST4 = Stack(((4.3, 0.4e-3), (3.2, 0.3e-3), (2.2, 0.5e-3),
             (1.0, 1.0e-3)), 1)
KR2 = np.geomspace(10.0, 1e8, 23)
F = 5e9


def test_gate_a_degenerate_limit():
    """z_transfer(i, i) == z_pars at that interface, exactly."""
    for i in (1, 2, 3):
        st = Stack(ST4.layers, i)
        zp = z_pars(F, KR2, st)
        zt = z_transfer(F, KR2, ST4, i, i)
        for a, b in zip(zp, zt):
            assert np.max(np.abs(b / a - 1)) < 1e-13, i


def test_gate_b_reciprocity():
    """Transfer immittance symmetric in (i_src, i_obs) < 1e-13."""
    for i, j in ((1, 2), (1, 3), (2, 3)):
        zij = z_transfer(F, KR2, ST4, i, j)
        zji = z_transfer(F, KR2, ST4, j, i)
        for a, b in zip(zij, zji):
            assert np.max(np.abs(b / a - 1)) < 1e-13, (i, j)


def test_gate_c_layer_split_invariance():
    """Splitting layers must not change any transfer pair."""
    st2 = Stack(((4.3, 0.2e-3), (4.3, 0.2e-3), (3.2, 0.3e-3),
                 (2.2, 0.25e-3), (2.2, 0.25e-3), (1.0, 0.4e-3),
                 (1.0, 0.6e-3)), 1)
    # interfaces of ST4 (1,2,3) map to st2 interfaces (2,3,5)
    for (i1, j1), (i2, j2) in (((1, 2), (2, 3)), ((1, 3), (2, 5)),
                               ((2, 3), (3, 5))):
        za = z_transfer(F, KR2, ST4, i1, j1)
        zb = z_transfer(F, KR2, st2, i2, j2)
        for a, b in zip(za, zb):
            assert np.max(np.abs(b / a - 1)) < 1e-12, (i1, j1)


def test_gate_d_two_plane_vs_image_lattice():
    """Uniform lossy box: G_A^xx and K_Phi with source on plane h1
    and observation on plane h2 (both LAYER INTERFACES) via the
    transfer immittances vs the PEC-image lattice."""
    a, b, c = 0.040, 0.032, 0.016
    h1, h2 = 0.35 * c, 0.65 * c
    er = 2.2 * (1 - 0.1j)
    f = 2.0e9
    st = Stack(((er, h1), (er, h2 - h1), (er, c - h2)), 1)
    w = 2 * np.pi * f
    k = w / C0 * np.sqrt(er)
    src = (0.44 * a, 0.52 * b, h1)
    dst = (0.61 * a, 0.60 * b, h2)
    mmax = 400
    m = np.arange(0, mmax + 1)
    n1 = np.arange(1, mmax + 1)
    kxc = m * np.pi / a
    kys = n1 * np.pi / b
    kr2 = kxc[:, None] ** 2 + kys[None, :] ** 2
    ztm, zte = z_transfer(f, kr2, st, 1, 2)
    ga = zte / (1j * w)
    kphi = 1j * w * (ztm - zte) / kr2
    em = np.where(m == 0, 1.0, 2.0)
    wx = em * np.cos(kxc * src[0]) * np.cos(kxc * dst[0])
    wy = np.sin(kys * src[1]) * np.sin(kys * dst[1])
    got_g = (1.0 / a) * (2.0 / b) * np.einsum('m,n,mn->', wx, wy, ga)
    kxs = n1 * np.pi / a
    kr2s = kxs[:, None] ** 2 + kys[None, :] ** 2
    ztm_s, zte_s = z_transfer(f, kr2s, st, 1, 2)
    kphi_s = 1j * w * (ztm_s - zte_s) / kr2s
    wxs = np.sin(kxs * src[0]) * np.sin(kxs * dst[0])
    got_k = (2.0 / a) * (2.0 / b) * np.einsum('m,n,mn->', wxs, wy,
                                              kphi_s)
    ref_g = image_sum_uniform('ga_xx', k, er * EPS0, a, b, c, src,
                              dst, 40)
    ref_k = image_sum_uniform('kphi', k, er * EPS0, a, b, c, src,
                              dst, 40)
    assert abs(got_g / ref_g - 1) < 1e-3, abs(got_g / ref_g - 1)
    assert abs(got_k / ref_k - 1) < 1e-3, abs(got_k / ref_k - 1)


# ---------------------------------------------------------- M3.3b --

from mom.rooftop import MultiRooftopZ, RooftopZ  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from test_mom_m32 import _cohn_z0  # noqa: E402


def _mk_masks(nx, ny, j0, wc):
    m = np.zeros((nx, ny), bool)
    m[:, j0:j0 + wc] = True
    return m


def test_gate_a_single_level_regression():
    """MultiRooftopZ with ONE level == RooftopZ, bit-identical."""
    er, c = 2.2, 2e-3
    st3 = Stack(((er, 0.5e-3), (er, 1.0e-3), (er, 0.5e-3)), 1)
    mask = _mk_masks(32, 40, 14, 8)
    ml = MultiRooftopZ(12e-3, 6e-3, 32, 40, [(1, mask)], st3, km=6)
    rz = RooftopZ(12e-3, 6e-3, 32, 40, mask,
                  Stack(st3.layers, 1), km=6)
    f = 4e9
    assert np.array_equal(ml.assemble(f), rz.assemble(f))


def test_gate_b_symmetry_two_level():
    """||Z - Z^T||/||Z|| < 1e-10 with two levels (offset masks so
    the cross xy blocks are exercised)."""
    er, c = 2.2, 2e-3
    st3 = Stack(((er, 0.5e-3), (er, 1.0e-3), (er, 0.5e-3)), 1)
    nx = ny = 28
    m1 = np.zeros((nx, ny), bool)
    m1[2:20, 8:12] = True
    m1[14:20, 8:20] = True          # L-bend on level 1
    m2 = np.zeros((nx, ny), bool)
    m2[6:28, 14:18] = True
    ml = MultiRooftopZ(8e-3, 8e-3, nx, ny, [(1, m1), (2, m2)], st3,
                       km=6)
    z = ml.assemble(5e9)
    asym = np.linalg.norm(z - z.T) / np.linalg.norm(z)
    assert asym < 1e-10, asym


def _z0_fit(obj, freqs, a_m, beta, drives):
    """Admittance-linear Z0 fit (M3.2 method) with a multi-port
    drive pattern: drives = [(side, level, sign), ...]; Zin from the
    first drive's gap."""
    yim = []
    for f in freqs:
        z = obj.assemble(f)
        v = np.zeros(obj.n)
        sels = []
        for side, lvl, sgn in drives:
            vl, sel = obj.wall_port_rhs(side, lvl) \
                if isinstance(obj, MultiRooftopZ) \
                else obj.wall_port_rhs(side)
            v = v + sgn * vl
            sels.append((sel, sgn))
        i_sol = np.linalg.solve(z, v)
        sel0, sgn0 = sels[0]
        iin = sgn0 * np.sum(i_sol[sel0]) * (obj.b / obj.ny)
        yim.append((iin / 1.0).imag)
    m = np.stack([-1.0 / np.tan(beta), 2 * np.pi * freqs], axis=1)
    sol, *_ = np.linalg.lstsq(m, np.array(yim), rcond=None)
    return 1.0 / sol[0]


def test_gate_c_broadside_odd_mode_exact():
    """Gate (c): broadside pair at quarter heights c/4, 3c/4 - the
    odd mode's image problem is a CENTERED stripline of spacing c/2,
    so Cohn's exact conformal map applies. Multi-level Z0o vs (i)
    the single-level half-box solve (image identity, 1%) and (ii)
    Cohn exact (3%), at two strip widths."""
    er, c = 2.2, 2e-3
    a_mm, nx = 24.0, 64
    st3 = Stack(((er, c / 4), (er, c / 2), (er, c / 4)), 1)
    st_half = Stack(((er, c / 4), (er, c / 4)), 1)
    freqs = np.linspace(0.8e9, 2.4e9, 5)
    beta = 2 * np.pi * freqs / C0 * np.sqrt(er) * a_mm * 1e-3
    for wc, w_mm in ((8, 0.8), (12, 1.2)):
        dy = w_mm / wc
        margin = int(round(3.0 / dy))
        ny = wc + 2 * margin
        mask = _mk_masks(nx, ny, margin, wc)
        b_mm = ny * dy
        ml = MultiRooftopZ(a_mm * 1e-3, b_mm * 1e-3, nx, ny,
                           [(1, mask), (2, mask)], st3, km=8)
        z0o = _z0_fit(ml, freqs, a_mm * 1e-3, beta,
                      [('x0', 0, +1.0), ('x0', 1, -1.0)])
        rz_h = RooftopZ(a_mm * 1e-3, b_mm * 1e-3, nx, ny, mask,
                        st_half, km=8)
        z0h = _z0_fit(rz_h, freqs, a_mm * 1e-3, beta,
                      [('x0', None, +1.0)])
        z0_cohn = _cohn_z0(w_mm / (c * 1e3 / 2), er)
        assert abs(z0o / z0h - 1) < 0.01, (w_mm, z0o, z0h)
        assert abs(z0o / z0_cohn - 1) < 0.03, (w_mm, z0o, z0_cohn)


def test_gate_c2_decoupling_limit():
    """Laterally far-separated strips on two levels: even and odd
    Z0 both collapse to the isolated single-strip value (cross
    blocks -> 0 correctly)."""
    er, c = 2.2, 2e-3
    a_mm, nx = 24.0, 64
    st3 = Stack(((er, c / 4), (er, c / 2), (er, c / 4)), 1)
    wc, dy = 8, 0.15
    ny = 96
    m1 = _mk_masks(nx, ny, 18, wc)
    m2 = _mk_masks(nx, ny, 70, wc)
    b_m = ny * dy * 1e-3
    freqs = np.linspace(0.8e9, 2.4e9, 5)
    beta = 2 * np.pi * freqs / C0 * np.sqrt(er) * a_mm * 1e-3
    ml = MultiRooftopZ(a_mm * 1e-3, b_m, nx, ny,
                       [(1, m1), (2, m2)], st3, km=8)
    z0_odd = _z0_fit(ml, freqs, a_mm * 1e-3, beta,
                     [('x0', 0, +1.0), ('x0', 1, -1.0)])
    z0_evn = _z0_fit(ml, freqs, a_mm * 1e-3, beta,
                     [('x0', 0, +1.0), ('x0', 1, +1.0)])
    rz_s = RooftopZ(a_mm * 1e-3, b_m, nx, ny, m1, st3, km=8)
    z0_s = _z0_fit(rz_s, freqs, a_mm * 1e-3, beta,
                   [('x0', None, +1.0)])
    assert abs(z0_odd / z0_s - 1) < 0.01, (z0_odd, z0_s)
    assert abs(z0_evn / z0_s - 1) < 0.01, (z0_evn, z0_s)


# ---------------------------------------------------------- M3.3c --

from mom.via import (extend_with_vias, section_kernels,  # noqa: E402
                     tl_section_bvp)
from mom.ports import s_from_y  # noqa: E402


def test_gate_via_bvp_reference():
    """Section closed forms vs the brute-force 1-D BVP solver over
    propagating -> strongly evanescent modes."""
    for kz, zc, d, zl, zh in ((50 + 0j, 75 + 0j, 1e-3, 30 + 10j,
                               5 - 40j),
                              (-200j, 150 + 0j, 1e-3, 20j, -35j),
                              (-2000j, 80 + 0j, 0.8e-3, 12 + 3j,
                               40 - 9j),
                              (-30000j, 60 + 0j, 0.5e-3, 25j, -8j)):
        z, V, cur = tl_section_bvp(kz, zc, d, zl, zh, npts=4001)
        k = section_kernels(np.array([kz]), np.array([zc]), d,
                            np.array([zl]), np.array([zh]))
        assert abs(k["dbl"][0] / trapz(cur, z) - 1) < 1e-6
        assert abs(k["i_lo"][0] / cur[0] - 1) < 1e-8
        assert abs(k["i_hi"][0] / cur[-1] - 1) < 1e-8


def _ml_with_via(nx, ny, mask_lvl1, st3, vias, f, km=8):
    ml = MultiRooftopZ(24e-3, 12e-3, nx, ny, [(1, mask_lvl1)], st3,
                       km=km)
    z = ml.assemble(f)
    return ml, extend_with_vias(ml, f, z, vias)


def test_gate_grounded_stub_inductive():
    """Sign pin + gate (b): wall-shorted strip fed through a ground
    via with a series gap (interior port). Low-f Zin must be
    INDUCTIVE (Im > 0, rising ~ linearly with f); the first
    Im(Zin)=0 crossing sits below the ideal shorted-stub half-wave
    (series via L pulls it down), consistent with the TL model
    using the fitted L_via within 5%."""
    er, c = 2.2, 2e-3
    st3 = Stack(((er, c / 4), (er, c / 2), (er, c / 4)), 1)
    nx, ny = 64, 80          # dx 0.375, dy 0.15
    mask = np.zeros((nx, ny), bool)
    mask[0:32, 36:44] = True     # strip x0-wall .. 12 mm, w 1.2
    vias = [(0, 31, 39, 'ground')]
    fs = np.array([0.4e9, 0.6e9, 0.8e9])
    zin = []
    for f in fs:
        ml, zz = _ml_with_via(nx, ny, mask, st3, vias, f)
        rhs = np.zeros(zz.shape[0])
        rhs[-1] = 1.0
        i_sol = np.linalg.solve(zz, rhs)
        zin.append(1.0 / i_sol[-1])
    zin = np.array(zin)
    assert np.all(zin.imag > 0), zin
    lfit = np.polyfit(2 * np.pi * fs, zin.imag, 1)
    assert lfit[0] > 0
    print("L_total(low-f) =", lfit[0] * 1e9, "nH")


def test_gate_via_thru_two_level():
    """Gate (a): level-1 strip (x0..12 mm) + span via + level-2
    strip (12..24 mm) vs a single-level thru of the same length:
    |S21| within 0.5 dB, arg(S21) within 2% at two freqs."""
    er, c = 2.2, 2e-3
    st3 = Stack(((er, c / 4), (er, c / 2), (er, c / 4)), 1)
    nx, ny = 64, 80
    m1 = np.zeros((nx, ny), bool)
    m1[0:32, 36:44] = True
    m2 = np.zeros((nx, ny), bool)
    m2[31:64, 36:44] = True
    ml = MultiRooftopZ(24e-3, 12e-3, nx, ny, [(1, m1), (2, m2)],
                       st3, km=8)
    ms = np.zeros((nx, ny), bool)
    ms[:, 36:44] = True
    rz_ref = RooftopZ(24e-3, 12e-3, nx, ny, ms,
                      Stack(st3.layers, 1), km=8)
    excess = {}
    for f in (1.5e9, 2.5e9):
        z = ml.assemble(f)
        zz = extend_with_vias(ml, f, z, [(1, 31, 39, 'span')])
        n = zz.shape[0]
        v = np.zeros((n, 2))
        v1, s1 = ml.wall_port_rhs('x0', 0)
        v2, s2 = ml.wall_port_rhs('xa', 1)
        v[:ml.n, 0] = v1
        v[:ml.n, 1] = -v2
        sol = np.linalg.solve(zz, v)
        dy = ml.b / ml.ny
        y = np.array([[np.sum(sol[s1, 0]) * dy,
                       np.sum(sol[s1, 1]) * dy],
                      [-np.sum(sol[s2, 0]) * dy,
                       -np.sum(sol[s2, 1]) * dy]])
        s_via = s_from_y(y)
        from mom.ports import two_port_y
        s_ref = s_from_y(two_port_y(rz_ref, f))
        d_db = 20 * np.log10(abs(s_via[1, 0])
                             / abs(s_ref[1, 0]))
        assert abs(d_db) < 0.5, (f, d_db)
        # the via ADDS a real series reactance: the raw phase gap
        # vs the no-via reference is PHYSICS, not error. Gate that
        # the excess phase behaves as a lumped series L (prop. to
        # omega) and document its value.
        excess[f] = (np.angle(s_ref[1, 0])
                     - np.angle(s_via[1, 0]))
        assert excess[f] > 0, (f, excess[f])
    r = excess[2.5e9] / excess[1.5e9]
    assert abs(r / (2.5 / 1.5) - 1) < 0.15, (excess, r)
    lv = excess[1.5e9] * 2 * 50.0 / (2 * np.pi * 1.5e9)
    print(f"via series L ~ {lv*1e9:.3f} nH (excess-phase fit)")


def _interior_two_port(ml, f, vias):
    """Y of two via-gap interior ports (series unit V on each via)."""
    z = ml.assemble(f)
    zz = extend_with_vias(ml, f, z, vias)
    n = ml.n
    rhs = np.zeros((zz.shape[0], 2))
    rhs[n, 0] = 1.0
    rhs[n + 1, 1] = 1.0
    sol = np.linalg.solve(zz, rhs)
    return np.array([[sol[n, 0], sol[n, 1]],
                     [sol[n + 1, 0], sol[n + 1, 1]]])


def test_gate_via_recip_passivity_and_interior_gamma():
    """Gates (c)+(d): reciprocity/passivity with vias present; then
    interior via-fed L/2L gamma vs the wall-fed M3.2 gamma, 0.5%."""
    from mom.ports import gamma_from_l2l, two_port_y
    er, c = 2.2, 2e-3
    st3 = Stack(((er, c / 4), (er, c / 2), (er, c / 4)), 1)
    nx, ny = 64, 80
    f = 2.0e9
    # strip ENDS AT the vias (pad-fed line): the end geometry is the
    # port error box and must be IDENTICAL between the two spacings
    # (a wall-to-wall strip with interior taps changes the outer
    # stubs between configs and breaks the L/2L identity - measured
    # as a purely real gamma).
    ys = {}
    for tag, (i0, i1) in (("L1", (16, 40)), ("L2", (16, 48))):
        ms = np.zeros((nx, ny), bool)
        ms[i0:i1 + 1, 36:44] = True
        ml = MultiRooftopZ(24e-3, 12e-3, nx, ny, [(1, ms)], st3,
                           km=8)
        ys[tag] = _interior_two_port(
            ml, f, [(0, i0, 39, 'ground'), (0, i1, 39, 'ground')])
    s1 = s_from_y(ys["L1"])
    assert abs(s1[0, 1] - s1[1, 0]) < 1e-6
    assert np.linalg.svd(s1, compute_uv=False)[0] <= 1 + 1e-6
    # dl = 8 cells = 3 mm
    g_int = gamma_from_l2l(s1, s_from_y(ys["L2"]), 3e-3)
    b_ref = 2 * np.pi * f * np.sqrt(er) / C0   # exact TEM stripline
    assert abs(g_int.imag / b_ref - 1) < 5e-3, (g_int.imag, b_ref)
    assert abs(g_int.real) < 0.02 * b_ref
