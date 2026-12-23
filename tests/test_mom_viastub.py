# SPDX-License-Identifier: Apache-2.0
"""mom.viastub: the analytic residual-barrel model, and its documented
Ka-band caveat.

Two different things are pinned here on purpose:

* the ANALYTIC stub (coax TL sections + antipad shunt C) is exact
  circuit theory and is tested against closed forms;
* the COMPOSITE of that stub with the solver's one-cell via port is
  wrong at Ka band - the port branch carries ~50x the physical barrel
  inductance, which drags the stub notch from ~25 GHz (FDTD reference)
  to ~40 GHz. That is why `--via-stub` defaults to OFF. The last two
  tests fail the day either half of that statement stops being true, so
  the default cannot drift away from the evidence in either direction.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mom.viastub import (C0, EPS0, ETA0, apply_stub_shunts,
                         reduce_with_loads, stub_y)

ROOT = Path(__file__).resolve().parent.parent
R_B, R_A = 0.3e-3, 0.4e-3          # barrel / antipad radius (m)
LR = np.log(R_A / R_B)


def _stub(*events):
    return {"branches": [list(events)], "r_barrel_m": R_B,
            "r_anti_m": R_A}


# ---------------------------------------------------------------- analytic

def test_no_stub_is_no_admittance():
    assert stub_y(10e9, None) == 0
    assert stub_y(10e9, {}) == 0
    assert stub_y(10e9, {"branches": [], "r_barrel_m": R_B,
                         "r_anti_m": R_A}) == 0


def test_short_open_stub_is_the_coax_capacitance():
    """Electrically short open line: Y -> j w C' l with the coax
    C' = 2 pi eps0 er / ln(r_a / r_b)."""
    er, length = 4.2, 1.2e-3
    f = 100e6
    y = stub_y(f, _stub(("diel", er, length)))
    c = 2 * np.pi * EPS0 * er * length / LR
    assert y.real == 0
    assert y.imag == pytest.approx(2 * np.pi * f * c, rel=1e-4)


def test_plane_crossing_is_a_shunt_capacitor():
    er, t = 4.2, 35e-6
    f = 10e9
    y = stub_y(f, _stub(("plane", er, t)))
    assert y == pytest.approx(
        1j * 2 * np.pi * f * 2 * np.pi * EPS0 * er * t / LR, rel=1e-12)


def test_quarter_wave_resonance_matches_the_docstring():
    """'1.2 mm residual in FR-4 -> ~30 GHz': the open stub's input
    admittance has its pole at f = c / (4 l sqrt(er))."""
    er, length = 4.2, 1.2e-3
    f_qw = C0 / (4 * length * np.sqrt(er))
    assert f_qw == pytest.approx(30.48e9, rel=2e-3)
    st = _stub(("diel", er, length))
    lo, hi = stub_y(0.999 * f_qw, st), stub_y(1.001 * f_qw, st)
    assert lo.imag > 0 > hi.imag                 # C below, L above
    z0 = ETA0 * LR / (2 * np.pi * np.sqrt(er))
    assert abs(lo) > 100 / z0 and abs(hi) > 100 / z0


def test_branch_order_is_truncation_plane_to_far_end():
    """Events are cascaded from the open end back to the port: swapping
    two unequal sections changes Y, so the order is load-bearing."""
    a, b = ("diel", 4.2, 0.4e-3), ("diel", 2.2, 0.9e-3)
    y_ab = stub_y(20e9, _stub(a, b))
    y_ba = stub_y(20e9, _stub(b, a))
    assert abs(y_ab - y_ba) > 1e-3 * abs(y_ab)
    # hand cascade for (a nearest the port, b at the open end)
    def sec(er, length, y_load, f=20e9):
        y0 = 2 * np.pi * np.sqrt(er) / (ETA0 * LR)
        t = np.tanh(1j * 2 * np.pi * f * np.sqrt(er) / C0 * length)
        return y0 * (y_load + y0 * t) / (y0 + y_load * t)
    assert y_ab == pytest.approx(sec(4.2, 0.4e-3, sec(2.2, 0.9e-3, 0)),
                                 rel=1e-12)


def test_loss_makes_the_stub_dissipative_never_active():
    st = _stub(("plane", 4.2, 35e-6), ("diel", 4.2, 1.2e-3))
    fs = np.linspace(1e9, 50e9, 99)
    lossless = np.array([stub_y(f, st) for f in fs])
    lossy = np.array([stub_y(f, st, tan_d=0.02) for f in fs])
    assert np.all(lossless.real == 0)
    assert np.all(lossy.real > 0)                # absorbs, never gains


def test_eps_fn_overrides_the_constant_loss_model():
    st = _stub(("diel", 4.2, 1.2e-3))
    via_fn = stub_y(20e9, st, tan_d=0.5,
                    eps_fn=lambda er, f: er * (1 - 0.02j))
    assert via_fn == pytest.approx(stub_y(20e9, st, tan_d=0.02),
                                   rel=1e-12)


def test_two_branches_add():
    a, b = ("diel", 4.2, 1.2e-3), ("diel", 4.2, 0.3e-3)
    both = {"branches": [[a], [b]], "r_barrel_m": R_B, "r_anti_m": R_A}
    assert stub_y(20e9, both) == pytest.approx(
        stub_y(20e9, _stub(a)) + stub_y(20e9, _stub(b)), rel=1e-12)


# ---------------------------------------------------------------- network

def _random_y(n, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return a + a.T + 3 * n * np.eye(n)          # symmetric, well posed


def test_apply_stub_shunts_only_touches_stub_port_diagonals():
    y = _random_y(3)
    st = _stub(("diel", 4.2, 1.2e-3))
    out = apply_stub_shunts(y, 20e9, [None, st, None])
    d = out - y
    assert d[1, 1] == pytest.approx(stub_y(20e9, st))
    d[1, 1] = 0
    assert not d.any()
    assert out is not y                           # input not mutated


def test_reduce_with_loads_limits():
    y = _random_y(4)
    assert np.array_equal(reduce_with_loads(y, range(4), [0] * 4), y)
    # nothing dropped: still the order asked for (the 4-port NV12 pair
    # came back in file order and its Zdiff read 19..306 ohm)
    order = [2, 0, 3, 1]
    assert np.array_equal(reduce_with_loads(y, order, [0] * 4),
                          y[np.ix_(order, order)])
    keep = [0, 2]
    # dropped ports left OPEN: the kept block of Z is the answer
    z = np.linalg.inv(y)
    y_open = reduce_with_loads(y, keep, [0] * 4)
    assert np.allclose(np.linalg.inv(y_open), z[np.ix_(keep, keep)],
                       rtol=1e-12, atol=0)
    # dropped ports SHORTED: the kept block of Y is the answer
    y_short = reduce_with_loads(y, keep, [1e15] * 4)
    assert np.allclose(y_short, y[np.ix_(keep, keep)], rtol=1e-9)
    # loads on KEPT ports are ignored
    assert np.array_equal(reduce_with_loads(y, keep, [9, 0, 9, 0]),
                          y_open)


# ---------------------------------------------------------------- caveat

def test_via_stub_correction_is_off_by_default_and_says_why():
    from mom.cli import build_parser
    ap = build_parser()
    assert ap.parse_args(["x"]).via_stub == "off"
    text = " ".join(ap.format_help().split())
    assert "DEFAULT OFF" in text and "CONVICTED at Ka" in text


@pytest.mark.mom
def test_ka_caveat_one_cell_via_port_still_convicts_the_composite():
    """The reason for the default, re-measured (coarser mesh than the
    p40 report, same conclusion). If the via-port kernel is ever fixed
    this fails - then update the --via-stub help, docs/quality-plan.md
    and reconsider the default; do not just relax the numbers."""
    sys.path.insert(0, str(ROOT / "validation"))
    from gen_p40_fdtd_via import TAND, W, build_geom
    from mom.board import board_to_mom_ml, solve_iports
    from mom.ports import s_from_y

    m = board_to_mom_ml(build_geom(), dx_mm=W / 4, sigma=None,
                        tan_d=TAND)
    stubs = m.meta["iport_stubs"]
    i_stub = [i for i, s in enumerate(stubs) if s]
    i_keep = [i for i, s in enumerate(stubs) if not s]
    assert len(i_stub) == 1 and len(i_keep) == 2
    sd = stubs[i_stub[0]]
    # the descriptor itself is right: one 1.2 mm dielectric span
    assert sd["branches"] == [[("diel", 4.2, pytest.approx(1.2e-3))]]
    f_qw = max(np.linspace(28e9, 33e9, 501),
               key=lambda f: abs(stub_y(f, sd)))
    assert f_qw == pytest.approx(30.5e9, rel=5e-3)

    # (1) one-cell port branch inductance vs the physical fat barrel
    _, y1 = solve_iports(m, 1.0e9)
    l_branch = (1.0 / y1[i_stub[0], i_stub[0]]).imag / (2 * np.pi * 1e9)
    l_fat = 4e-7 * np.pi / (2 * np.pi) * 0.3e-3 * np.log(
        sd["r_anti_m"] / sd["r_barrel_m"])
    assert l_fat == pytest.approx(17.3e-12, rel=0.01)
    ratio = l_branch / l_fat
    assert 30 < ratio < 80, (
        f"via-port branch L is {l_branch * 1e12:.0f} pH = {ratio:.0f}x "
        f"the physical {l_fat * 1e12:.1f} pH; the documented caveat "
        f"says ~50x")

    # (2) so the stub-corrected notch lands far above the FDTD one
    ref = json.loads((ROOT / "validation" / "reports"
                      / "p40_fdtd_via.json").read_text())
    f_fdtd = ref["f_ghz"][int(np.argmin(ref["s21_db"]))]
    # 25.2 GHz until the copper sheets (2026-12-21) stopped making each
    # plane a cell thick to Ez; 27.2 since (quarter wave 30.5)
    assert 26.0 < f_fdtd < 28.5
    fs = np.arange(34e9, 46.1e9, 1e9)
    db = []
    for f in fs:
        _, y = solve_iports(m, float(f))
        loads = [stub_y(float(f), s, tan_d=TAND) if s else 0.0
                 for s in stubs]
        s = s_from_y(reduce_with_loads(y, i_keep, loads))
        db.append(20 * np.log10(abs(s[1, 0])))
    f_mom = fs[int(np.argmin(db))] / 1e9
    assert min(db) < -10                          # a real notch
    assert f_mom - f_fdtd > 10, (
        f"stub notch: MoM {f_mom:.1f} GHz vs FDTD {f_fdtd:.1f} GHz - "
        f"the documented caveat says ~40 vs ~27")
