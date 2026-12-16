# SPDX-License-Identifier: Apache-2.0
"""M3.7 gates: benchmark building blocks, adaptive band synthesis,
via-port de-embedding, board-path loss."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mom.absweep import absweep, fit_rational  # noqa: E402

pytestmark = pytest.mark.mom


def _synth_s(f):
    """Exact rational 2-port: two resonances + direct term."""
    s = 2j * np.pi * f
    p1 = -2e8 + 2j * np.pi * 2.0e9
    p2 = -4e8 + 2j * np.pi * 3.1e9
    s21 = 0.9e9 / (s - p1) + 0.9e9 / (s - np.conj(p1)) \
        + 0.5e9 / (s - p2) + 0.5e9 / (s - np.conj(p2))
    s11 = 0.15 + 0.4e9 / (s - p1) + 0.4e9 / (s - np.conj(p1))
    return np.array([[s11, s21], [s21, s11]])


def test_vector_fit_exact_rational():
    """VF recovers an exactly-rational S from 9 points: the
    physical (positive-frequency) poles land exactly; the
    conjugate tails are approximated loosely from positive-f data
    only, bounding the band error ~1e-3 - far below the 0.05 dB
    (~6e-3 relative) absweep working tolerance."""
    freqs = np.linspace(1e9, 4e9, 9)
    mats = [_synth_s(f) for f in freqs]
    model = fit_rational(freqs, mats, npairs=2)
    p_true = -2e8 + 2j * np.pi * 2.0e9
    assert min(abs(model.poles - p_true)) / abs(p_true) < 1e-4
    chk = np.linspace(1e9, 4e9, 301)
    err = max(np.max(np.abs(model(f) - _synth_s(f))) for f in chk)
    assert err < 2e-3, err


def test_absweep_converges_few_points():
    """Adaptive sampling reproduces the band to tol with far
    fewer points than uniform sampling."""
    calls = {"n": 0}

    def oracle(f):
        calls["n"] += 1
        return _synth_s(f)

    model, solved, info = absweep(oracle, 1e9, 4e9, tol_db=0.05,
                                  max_pts=14)
    assert info["converged"], info
    chk = np.linspace(1e9, 4e9, 401)
    for f in chk:
        a, b = np.abs(model(f)), np.abs(_synth_s(f))
        m = (a > 1e-6) | (b > 1e-6)
        d = np.abs(20 * np.log10(np.maximum(a[m], 1e-12))
                   - 20 * np.log10(np.maximum(b[m], 1e-12)))
        assert np.max(d) < 0.1, (f, np.max(d))
    assert calls["n"] <= 14


def test_board_path_loss_alphas():
    """M3.7 item 4: sigma and tan_d through board_to_mom -> L/2L
    alpha vs the exact anchors (coarse fast version of
    gen_p36_loss; the banked gate runs at cells_per_w=10)."""
    sys.path.insert(0, str(ROOT / "validation"))
    import gen_p36_loss as gl
    g_c = gl._gamma(gl.SIGMA, None)
    rs = np.sqrt(np.pi * gl.F * 4e-7 * np.pi / gl.SIGMA)
    a_c = 2 * rs * np.sqrt(gl.ER) / (gl.ETA0 * gl.B_MM * 1e-3)
    assert abs(np.real(g_c) / a_c - 1) < 0.05
    g_d = gl._gamma(None, gl.TAND)
    a_d = np.pi * gl.F * np.sqrt(gl.ER) * gl.TAND / 299792458.0
    assert abs(np.real(g_d) / a_d - 1) < 0.05


def test_via_port_deembed_standard():
    """M3.7 item 3: L-2L port fit + de-embed on one width; the
    de-embedded through referenced to its own Z0 is reflection-
    free, and eps_eff from gamma is TEM-exact within 1%."""
    sys.path.insert(0, str(ROOT / "validation"))
    import gen_p36_deembed as gd
    from mom.board import solve_iports
    from mom.deembed import deembed_via_ports, fit_via_port
    from mom.ports import gamma_from_l2l, s_from_y
    w_cells, l_cells = 13, 100
    z0line = float(gd.cohn_z0(w_cells * gd.DY / gd.B_GS, gd.ER))
    s1, _ = solve_iports(gd._thru(w_cells, l_cells), gd.F)
    s2, _ = solve_iports(gd._thru(w_cells, 2 * l_cells), gd.F)
    dl = l_cells * gd.DX
    gamma = gamma_from_l2l(s1, s2, dl)
    eps_eff = float((np.imag(gamma) * 299792458.0
                     / (2 * np.pi * gd.F)) ** 2)
    assert abs(eps_eff - gd.ER) / gd.ER < 0.01, eps_eff
    x, bsh, _ = fit_via_port(s1, s2, gamma, dl, z0line)
    s_de = deembed_via_ports(s1, x, bsh)
    eye = np.eye(2)
    y_de = np.linalg.solve(50.0 * (eye + s_de), (eye - s_de))
    s_own = s_from_y(y_de, z0=z0line)
    assert 20 * np.log10(abs(s_own[0, 0])) <= -30.0
