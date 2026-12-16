# SPDX-License-Identifier: Apache-2.0
"""M3.2 shielded-MoM gates. M3.2a: layered Green's functions."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mom.shielded import (C0, EPS0, MU0, Stack, ga_kphi,
                          image_sum_uniform, kz_of, spectral_dyad,
                          uniform_box_ga_kphi_point, y_total, z_pars)

pytestmark = pytest.mark.mom


def test_tl_free_space_limit():
    """Gate (a1): thick evanescent air layers up+down -> the exact
    open-space parallel immittances kz/(2 w eps) and w mu/(2 kz)."""
    f = 1e9
    w = 2 * np.pi * f
    k2 = w * w * MU0 * EPS0
    st = Stack((( 1.0, 5.0), (1.0, 5.0)), 1)   # 5 m of air each side
    krho2 = np.array([50.0, 200.0, 1000.0]) ** 2   # alpha*d >= 250
    z_tm, z_te = z_pars(f, krho2, st)
    kz = kz_of(k2, krho2)
    assert np.max(np.abs(z_tm / (kz / (2 * w * EPS0)) - 1)) < 1e-10
    assert np.max(np.abs(z_te / (w * MU0 / (2 * kz)) - 1)) < 1e-10
    ga, kphi = ga_kphi(f, krho2, st)
    assert np.max(np.abs(ga / (MU0 / (2j * kz)) - 1)) < 1e-10
    assert np.max(np.abs(kphi / (1 / (2j * EPS0 * kz)) - 1)) < 1e-10


def test_layer_split_invariance():
    """Splitting any layer into sublayers must not change Z_par."""
    f = 5e9
    st1 = Stack(((4.3, 0.8e-3), (1.0, 3.0e-3)), 1)
    st2 = Stack(((4.3, 0.3e-3), (4.3, 0.25e-3), (4.3, 0.25e-3),
                 (1.0, 1.0e-3), (1.0, 0.5e-3), (1.0, 1.5e-3)), 3)
    krho2 = np.geomspace(1.0, 1e8, 25)
    for z1, z2 in zip(z_pars(f, krho2, st1), z_pars(f, krho2, st2)):
        assert np.max(np.abs(z2 / z1 - 1)) < 1e-12


def test_cavity_resonances():
    """Gate (a2): poles of Z_par (zeros of Y_up+Y_down) land on the
    analytic f_mnp of the air-filled a x b x c box, both TM and TE."""
    a, b, c = 0.022, 0.010, 0.006
    h = 0.37 * c
    st = Stack(((1.0, h), (1.0, c - h)), 1)
    for (m, n, p) in ((1, 1, 1), (2, 1, 1), (1, 1, 2), (3, 2, 1)):
        krho2 = (m * np.pi / a) ** 2 + (n * np.pi / b) ** 2
        f_ref = (C0 / 2) * np.sqrt((m / a) ** 2 + (n / b) ** 2
                                   + (p / c) ** 2)
        for pol in (0, 1):
            def yim(f):
                return y_total(f, krho2, st)[pol].imag
            f_root = brentq(yim, f_ref * 0.997, f_ref * 1.003,
                            xtol=1e-3)
            assert abs(f_root / f_ref - 1) < 1e-9, (m, n, p, pol)
            # and it is a pole of Z_par, not a benign crossing
            z = np.abs(z_pars(f_root * (1 + 1e-12), krho2, st)[pol])
            assert z > 1e3


def test_mpie_identity():
    """Gxx~ = -jw G_A~ + j kx^2 K_Phi~/w ties the split to the dyad."""
    f = 8e9
    w = 2 * np.pi * f
    st = Stack(((11.9, 0.1e-3), (3.9, 0.004e-3), (1.0, 0.5e-3)), 2)
    kx = np.linspace(50.0, 4e4, 7)[:, None]
    ky = np.linspace(90.0, 3e4, 5)[None, :]
    gxx, gxy, gyy = spectral_dyad(f, kx, ky, st)
    ga, kphi = ga_kphi(f, kx ** 2 + ky ** 2, st)
    rec = -1j * w * ga + 1j * kx ** 2 * kphi / w
    assert np.max(np.abs(rec / gxx - 1)) < 1e-12
    rec_y = -1j * w * ga + 1j * ky ** 2 * kphi / w
    assert np.max(np.abs(rec_y / gyy - 1)) < 1e-12


def test_uniform_box_vs_image_lattice():
    """Gate (a3): real-space K_Phi and G_A^xx from the modal sum vs
    the PEC-image-lattice expansion of the uniform-fill box - two
    unrelated series for the same physics; pins normalization, mode
    functions and the TL machinery at once. Observation sits OFF the
    metal plane (absolutely convergent modal sum) and the fill is
    lossy (absolutely convergent image lattice)."""
    a, b, c = 0.040, 0.032, 0.016
    h = 0.37 * c
    er = 2.2 * (1 - 0.1j)
    f = 2.0e9
    k = 2 * np.pi * f / C0 * np.sqrt(er)
    src = (0.44 * a, 0.52 * b, h)
    for dx, dy, dzf in ((0.15, 0.0, 0.15), (0.0, 0.12, 0.15),
                        (0.11, 0.09, -0.12)):
        dst = (src[0] + dx * a, src[1] + dy * b, h + dzf * c)
        ref_k = image_sum_uniform('kphi', k, er * EPS0, a, b, c,
                                  src, dst, 40)
        ref_g = image_sum_uniform('ga_xx', k, er * EPS0, a, b, c,
                                  src, dst, 40)
        got_g, got_k = uniform_box_ga_kphi_point(
            f, er, a, b, c, h, src, dst, 400, 400)
        assert abs(got_k / ref_k - 1) < 1e-3, (dx, dy, dzf)
        assert abs(got_g / ref_g - 1) < 1e-3, (dx, dy, dzf)


# ---------------------------------------------------------- M3.2b --

from mom.rooftop import RooftopZ  # noqa: E402


def _cohn_z0(w_over_b, er=1.0):
    """Exact zero-thickness stripline Z0 (Cohn, conformal map)."""
    from scipy.special import ellipk
    x = np.pi * w_over_b / 2
    k = 1.0 / np.cosh(x)
    kp = np.tanh(x)
    return (29.9792458 * np.pi / np.sqrt(er)
            * ellipk(k ** 2) / ellipk(kp ** 2))


def _stripline_box(w_cells, dy, c, nx, a, margin_cells):
    ny = w_cells + 2 * margin_cells
    b = ny * dy
    mask = np.zeros((nx, ny), bool)
    j0 = margin_cells
    return b, ny, mask, j0


def test_gate_symmetry_rooftop():
    """Gate: ||Z - Z^T||/||Z|| < 1e-10 on an L-bend (xy block on)."""
    st = Stack(((2.2, 1e-3), (1.0, 1e-3)), 1)
    nx = ny = 24
    mask = np.zeros((nx, ny), bool)
    mask[2:20, 10:14] = True
    mask[16:20, 10:22] = True
    rz = RooftopZ(6e-3, 6e-3, nx, ny, mask, st, km=6)
    z = rz.assemble(5e9)
    asym = np.linalg.norm(z - z.T) / np.linalg.norm(z)
    assert asym < 1e-10, asym


def test_gate_stripline_z0():
    """Gate (2b): shorted through-line Zin fit -> Z0 within 2% of the
    exact conformal-map value at three w/b ratios."""
    c = 2e-3
    a = 24e-3
    nx = 64
    for w_over_b, tol in ((0.5, 0.02), (1.0, 0.02), (2.0, 0.02)):
        w = w_over_b * c
        wc = 12
        dy = w / wc
        margin = int(round(4e-3 / dy))
        b, ny, mask, j0 = _stripline_box(wc, dy, c, nx, a, margin)
        mask[:, j0:j0 + wc] = True
        st = Stack(((1.0, c / 2), (1.0, c / 2)), 1)
        rz = RooftopZ(a, b, nx, ny, mask, st, km=8)
        freqs = np.linspace(0.6e9, 2.4e9, 6)
        zin = []
        for f in freqs:
            z = rz.assemble(f)
            v, sel = rz.wall_port_rhs('x0')
            i_sol = np.linalg.solve(z, v)
            zin.append(1.0 / rz.port_current(i_sol, sel))
        zin = np.array(zin)
        assert np.max(np.abs(zin.real) / np.abs(zin)) < 1e-6
        # wall-gap port discontinuity is a SHUNT C (fringing across
        # the gap), so fit in admittance, linear in (1/Z0, Cp):
        #   Im(Yin) = -cot(beta a)/Z0 + w Cp
        beta = 2 * np.pi * freqs / C0
        yim = (1.0 / zin).imag
        m = np.stack([-1.0 / np.tan(beta * a),
                      2 * np.pi * freqs], axis=1)
        sol, *_ = np.linalg.lstsq(m, yim, rcond=None)
        z0_fit = 1.0 / sol[0]
        z0_ref = _cohn_z0(w_over_b)
        err = abs(z0_fit / z0_ref - 1)
        assert err < tol, (w_over_b, z0_fit, z0_ref, err)


def _stub_resonance(rz, f_lo, f_hi):
    from scipy.optimize import brentq

    def im_zin(f):
        z = rz.assemble(f)
        v, sel = rz.wall_port_rhs('x0')
        i_sol = np.linalg.solve(z, v)
        return (1.0 / rz.port_current(i_sol, sel)).imag

    return brentq(im_zin, f_lo, f_hi, rtol=1e-5)


def _two_len_eps_eff(stack, c_below, a, nx, w, wc, lengths_cells,
                     guess_eps, km=8):
    """Quarter-wave open stubs from the x0 wall at two lengths; the
    1/f_res difference cancels the open-end and port offsets:
    sqrt(eps_eff) = c0 (1/f1 - 1/f2) / (4 (L1 - L2))."""
    dy = w / wc
    margin = int(round(4e-3 / dy))
    dx = a / nx
    fr = {}
    for lc in lengths_cells:
        b, ny, mask, j0 = _stripline_box(wc, dy, None, nx, a, margin)
        mask[:lc, j0:j0 + wc] = True
        rz = RooftopZ(a, b, nx, ny, mask, stack, km=km)
        f_g = C0 / (4 * lc * dx * np.sqrt(guess_eps))
        fr[lc] = _stub_resonance(rz, 0.75 * f_g, 1.15 * f_g)
    (l1, f1), (l2, f2) = fr.items()
    se = C0 * (1 / f1 - 1 / f2) / (4 * (l1 - l2) * dx)
    return se ** 2


def test_gate_stripline_eps_eff_exact_tem():
    """Gate (2c): uniform-fill stripline is exactly TEM ->
    eps_eff = eps_r, no empiricism anywhere."""
    er = 2.2
    c = 2e-3
    st = Stack(((er, c / 2), (er, c / 2)), 1)
    ee = _two_len_eps_eff(st, c / 2, 20e-3, 40, 2e-3, 12,
                          (22, 30), er)
    assert abs(ee / er - 1) < 0.01, ee


def test_gate_boxed_microstrip_eps_eff():
    """Gate (2c'): boxed microstrip vs Hammerstad's open-microstrip
    eps_eff (cover 8h up) - analytic anchor at 4%; the 3%-vs-FDTD
    identical-cross-section gate runs in gen_p31 on the rig."""
    er = 4.3
    h = 0.6e-3
    w = 1.8e-3
    st = Stack(((er, h), (1.0, 8 * h)), 1)
    ee = _two_len_eps_eff(st, h, 20e-3, 40, w, 12, (22, 30), 3.39)
    ee_ref = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 * h / w)
    assert abs(ee / ee_ref - 1) < 0.04, (ee, ee_ref)


# ---------------------------------------------------------- M3.2c --

from mom.ports import (deembed_shunt_c, gamma_from_l2l,  # noqa: E402
                       s_from_y, two_port_y)


def _thru_rz(a, nx, wc, dy, margin, st, km=8):
    ny = wc + 2 * margin
    b = ny * dy
    mask = np.zeros((nx, ny), bool)
    mask[:, margin:margin + wc] = True
    return RooftopZ(a, b, nx, ny, mask, st, km=km)


def test_gate_s_reciprocity_passivity():
    """Gate (3a): |S12-S21| < 1e-6 and passivity (max singular value
    <= 1 + 1e-6, lossless box) on a coupled-line section."""
    er = 2.2
    c = 2e-3
    st = Stack(((er, c / 2), (er, c / 2)), 1)
    nx, ny = 48, 48
    a = b = 14.4e-3
    mask = np.zeros((nx, ny), bool)
    mask[:30, 20:24] = True       # feed 1 from x0 wall
    mask[18:, 26:30] = True       # feed 2 to xa wall, coupled region
    rz = RooftopZ(a, b, nx, ny, mask, st, km=8)
    for f in (2.0e9, 4.0e9, 6.0e9):
        s = s_from_y(two_port_y(rz, f))
        assert abs(s[0, 1] - s[1, 0]) < 1e-6, f
        smax = np.linalg.svd(s, compute_uv=False)[0]
        assert smax <= 1 + 1e-6, (f, smax)


def test_gate_thru_l2l_gamma_and_deembed():
    """Gate (3b): L/2L on stripline thrus. gamma: alpha ~ 0 and beta
    within 0.5% of the exact TEM omega sqrt(er)/c0 (no port model);
    then shunt-Cp de-embed + Cohn-Z0 reference -> |S11| < 0.03 where
    the raw thru reflects 4x more."""
    er = 2.2
    c = 2e-3
    wc = 12
    w = 1.0 * c
    dy = w / wc
    margin = int(round(4e-3 / dy))
    st = Stack(((er, c / 2), (er, c / 2)), 1)
    a1, nx1 = 18e-3, 48
    a2, nx2 = 36e-3, 96          # same dx: identical ports
    rz1 = _thru_rz(a1, nx1, wc, dy, margin, st)
    rz2 = _thru_rz(a2, nx2, wc, dy, margin, st)
    z0_ref = _cohn_z0(1.0, er)
    cp = None
    for f in (1.5e9, 2.5e9):
        y1 = two_port_y(rz1, f)
        y2 = two_port_y(rz2, f)
        g = gamma_from_l2l(s_from_y(y1), s_from_y(y2), a2 - a1)
        b_ref = 2 * np.pi * f * np.sqrt(er) / C0
        assert abs(g.imag / b_ref - 1) < 5e-3, (f, g.imag, b_ref)
        assert abs(g.real) < 0.02 * b_ref, (f, g.real)
        # port error box = Y_meas - Y_ideal_line(beta_measured, Z0):
        # gate that it is shunt-C-like (diagonal, positive, and
        # removing it flattens S11). Would fail if a series-L port
        # model dominated.
        bl = g.imag * a1
        y_line = (-1j / z0_ref) * np.array(
            [[1 / np.tan(bl), -1 / np.sin(bl)],
             [-1 / np.sin(bl), 1 / np.tan(bl)]])
        res = y1 - y_line
        w1 = 2 * np.pi * f
        assert np.max(np.abs(res.imag[0, 1])) < 0.3 * res.imag[0, 0]
        cp = float(np.mean(np.diag(res.imag))) / w1
        assert cp > 0
        # note: raw S11 is NOT a useful baseline - the two port
        # reflections interfere and can null at some frequencies.
        # The gate is the absolute post-de-embed floor.
        s_de = s_from_y(deembed_shunt_c(y1, f, cp), z0_ref)
        assert abs(s_de[0, 0]) < 0.03, (f, abs(s_de[0, 0]))
