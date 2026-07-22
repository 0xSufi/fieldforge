# SPDX-License-Identifier: Apache-2.0
"""M3.2 shielded-MoM gates. M3.2a: layered Green's functions."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mom.shielded import (C0, EPS0, MU0, Stack, ga_kphi,
                          image_sum_uniform, kz_of, spectral_dyad,
                          uniform_box_ga_kphi_point, y_total, z_pars)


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
