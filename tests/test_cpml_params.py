# SPDX-License-Identifier: Apache-2.0
"""pyff.cpml: does the absorber absorb, at the frequencies a board run
uses? The discrete 1D Yee equations are solved per frequency with the
very coefficient tables the GPU kernels get, so it needs no GPU.

Until 2026-12 the board solver used alpha_max = 0.2 per smallest cell.
On a board mesh (0.035 mm cells) that puts the CFS corner at 270 GHz:
the slab mostly stretched space, boards rang for nanoseconds, and S
came out up to 0.2 off and 3-6 % non-passive."""
import numpy as np
import pytest

from pyff.cpml import CpmlParams, axis_cpml_tables
from pyff.ffdtd_driver import C0_MM, grid_tables_from_lines

FMAX = 6e9


def board_axis(fine_mm=0.035, cap=1.1):
    """Fine cells at a board, graded out to 1.1 mm, 20 uniform cells,
    then 10 more for the absorber."""
    d = [fine_mm]
    while d[-1] < cap:
        d.append(min(d[-1] * 1.4, cap))
    d += [cap] * 30
    return np.concatenate([[0.0], np.cumsum(d)])


def reflection_db(params, f_hz, lines, depth=10):
    """|reflection| of a normally incident wave off the hi slab (and
    the metal wall behind it), exact for the discrete scheme."""
    t = grid_tables_from_lines(lines, lines, lines)
    be, ce, bh, ch = (np.asarray(a, complex) for a in axis_cpml_tables(
        t.x.primal, t.x.dual, t.dt_norm, 0, depth, params(t.scale_mm)))
    n, dt = len(be), t.dt_norm
    w = 2 * np.pi * f_hz * t.scale_mm / C0_MM
    z = np.exp(1j * w * dt)
    # psi = b psi/z + c dF  ->  F gains (dt/d + c / (1 - b/z)) dF
    ae = dt / np.asarray(t.x.dual, float) + ce / (1 - be / z)
    ah = dt / np.asarray(t.x.primal, float) + ch / (1 - bh / z)
    s2 = (z ** 0.5 - z ** -0.5) ** 2
    m = np.zeros((n, n), complex)
    rhs = np.zeros(n, complex)
    m[0, 0] = rhs[0] = 1.0                  # driven
    m[-1, -1] = 1.0                         # metal wall
    for i in range(1, n - 1):
        m[i, i - 1] = ae[i] * ah[i - 1]
        m[i, i + 1] = ae[i] * ah[i]
        m[i, i] = -s2 - m[i, i - 1] - m[i, i + 1]
    e = np.linalg.solve(m, rhs)
    k = n - 1 - depth - 12                  # in the uniform stretch
    d = float(t.x.primal[k])
    p = np.exp(-2j * np.arcsin(d / dt * np.sin(w * dt / 2)))
    fwd, back = np.linalg.solve([[1, 1], [p, 1 / p]], e[k:k + 2])
    return 20 * np.log10(abs(back / fwd))


def for_band(scale_mm):
    return CpmlParams.for_band(FMAX, scale_mm)


@pytest.mark.parametrize("f", (0.2 * FMAX, 0.5 * FMAX, FMAX))
@pytest.mark.parametrize("fine", (0.1, 0.035, 0.005))
def test_band_params_absorb_on_any_mesh(f, fine):
    assert reflection_db(for_band, f, board_axis(fine)) < -60.0


def test_per_cell_default_reflects_on_a_board_mesh():
    """Why for_band exists; not a property to keep."""
    got = reflection_db(lambda _s: CpmlParams(), 0.3 * FMAX,
                        board_axis())
    assert got > -30.0


def test_corner_is_a_physical_frequency():
    for scale in (0.005, 0.035, 0.5):
        a = CpmlParams.for_band(FMAX, scale).alpha_max
        assert a * C0_MM / scale / (2 * np.pi) == pytest.approx(
            0.05 * FMAX)
