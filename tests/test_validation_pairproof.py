# SPDX-License-Identifier: Apache-2.0
"""validation/gen_p39_pairproof.py: the Zdiff recipe on a network with
a known answer.

The first banked proof read 102.82 ohm off a pair whose model is a
143 ohm line - the extraction, not the solver. This pins the recipe
(taps open, quarter-wave window) against an ideal pair, and pins the
failure of the old one so nobody simplifies back to it."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

import gen_p39_pairproof as pp  # noqa: E402
from mom.mixedmode import mm_from_se  # noqa: E402
from mom.ports import s_from_y  # noqa: E402

Z0_LEG = 66.0            # uncoupled legs -> Zdiff = 132
LEN_M = 0.030
ER = 4.5
R_TAP = 0.5              # tap hangs off each line end through 0.5 ohm
STATIONS = [[0, 4], [1, 5], [2, 6], [3, 7]]   # [P, N]: vias, then taps


def leg_y(f):
    """4-port Y of one leg: ports 0,1 = line ends, 2,3 = taps."""
    th = 2 * np.pi * f * np.sqrt(ER) / 299792458.0 * LEN_M
    yl = np.array([[np.cos(th), -1.0], [-1.0, np.cos(th)]]) \
        / (1j * Z0_LEG * np.sin(th))
    g = 1.0 / R_TAP
    y = np.zeros((4, 4), complex)
    y[:2, :2] = yl + g * np.eye(2)
    y[2:, 2:] = g * np.eye(2)
    y[0, 2] = y[2, 0] = y[1, 3] = y[3, 1] = -g
    return y


def pair_s8(f):
    y = np.zeros((8, 8), complex)
    y[:4, :4] = leg_y(f)        # P leg: ports 0-3
    y[4:, 4:] = leg_y(f)        # N leg: ports 4-7
    return s_from_y(y)


F_QUARTER = 299792458.0 / (4 * LEN_M * np.sqrt(ER))     # 1.178 GHz


def test_abcd_of_an_ideal_line():
    th = np.pi / 3
    z0 = 80.0
    y = np.array([[np.cos(th), -1.0], [-1.0, np.cos(th)]]) \
        / (1j * z0 * np.sin(th))
    a, b, c, d = pp.abcd(s_from_y(y), 50.0)
    assert a == pytest.approx(np.cos(th), abs=1e-12)
    assert d == pytest.approx(np.cos(th), abs=1e-12)
    assert b == pytest.approx(1j * z0 * np.sin(th), abs=1e-9)
    assert c == pytest.approx(1j * np.sin(th) / z0, abs=1e-12)
    assert pp.image_z(s_from_y(y), 50.0) == pytest.approx(z0, abs=1e-9)


@pytest.mark.parametrize("frac", (0.75, 1.0, 1.25))
def test_open_tap_recipe_returns_the_line_impedance(frac):
    dd = pp.corridor_dd(pair_s8(frac * F_QUARTER), STATIONS)
    assert abs(pp.abcd(dd, 100.0)[0]) <= pp.A_MAX
    assert abs(pp.image_z(dd, 100.0)) == pytest.approx(2 * Z0_LEG,
                                                       rel=1e-9)


def test_reading_the_corridor_out_of_the_mixed_mode_file_is_wrong():
    """The old recipe: mixed-mode all four stations, take the block of
    the first two. The taps are then terminated in 100 ohm across the
    line, and the 'image impedance' is of that loaded network."""
    smm, _ = mm_from_se(pair_s8(F_QUARTER),
                        [tuple(st) for st in STATIONS])
    z_old = abs(pp.image_z(smm[:2, :2], 100.0))
    assert abs(z_old / (2 * Z0_LEG) - 1) > 0.2


def test_quarter_wave_window_rejects_the_half_wave_pole():
    f_half = 2 * F_QUARTER
    for f in (0.97 * f_half, 1.03 * f_half):
        dd = pp.corridor_dd(pair_s8(f), STATIONS)
        assert abs(pp.abcd(dd, 100.0)[0]) > pp.A_MAX


def test_banked_proof_is_gated_against_cohn():
    import json
    p = json.loads((ROOT / "validation" / "reports"
                    / "p39_diff.json").read_text())["pair_proof"]
    assert p["gate"] is True and abs(p["zdiff_err_pct"]) <= 5.0
    assert p["n_z_points"] >= 2
    assert all(q["a"] <= pp.A_MAX for q in p["points_below_box_mode"]
               if q["used"])
    assert p["cells_across_w"] == pytest.approx(4.0, abs=0.05)
    # the grid it replaced, read with the same recipe
    assert p["before"]["zdiff_err_pct"] > 5.0
    assert p["zdiff_rule_ohm"] == 85.0 and "not gated" in p["rule_note"]
