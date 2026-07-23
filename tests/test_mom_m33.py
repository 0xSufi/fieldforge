# SPDX-License-Identifier: Apache-2.0
"""M3.3 multi-level shielded-MoM gates."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mom.shielded import (C0, EPS0, MU0, Stack, ga_kphi,  # noqa
                          image_sum_uniform, z_pars, z_transfer)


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
