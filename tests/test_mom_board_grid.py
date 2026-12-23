# SPDX-License-Identifier: Apache-2.0
"""mom.board grid choice: cells across a trace, the anisotropic
(aspect) grid, and the width a trace is actually drawn at.

Background (quality plan phase 4, validation/reports/p41_width.json):
Z0 reads high by about 8.6% / N for N cells across a trace, and a
trace that is not a whole number of cells wide is drawn a cell
narrower or wider depending on where it sits. The fixture is the
NV12_L0L0 cross-section (0.11 mm traces, 0.9 mm pitch, er 4.5)."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

from gen_p39_diff import cohn_z0  # noqa: E402
from gen_p41_width import (B_MM, ER, PITCH_MM, S_MM, W_MM,  # noqa: E402
                           pair_geom, raster_cells, zdiff_l2l)
from mom.board import (ROUTE_ALIGNED_MIN, Z0_BIAS_PCT_PER_CELL,  # noqa: E402
                       board_to_mom_ml, raster_widths_mm)
from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa: E402
                        Polygon)

NM = 1_000_000


def model(along="x", offset_mm=0.0, **kw):
    return board_to_mom_ml(pair_geom(12.0, along=along,
                                     offset_mm=offset_mm),
                           dense_cap=None, **kw)


def test_raster_widths():
    assert raster_widths_mm(0.11, 4.0) == (0.11,)
    assert raster_widths_mm(0.11, 3.99) == (0.11,)     # snapped pitch
    assert raster_widths_mm(0.11, 2.2) == (0.1, 0.15)
    assert raster_widths_mm(0.2, 2.5) == (0.16, 0.24)
    # under one cell: it can only be one cell wide (or vanish)
    assert raster_widths_mm(0.11, 0.5) == (0.22,)


def test_square_grid_is_the_default_and_says_how_fine_it_is():
    m = model(cells_per_w=4)
    assert "aspect" not in m.meta and "dy_mm" not in m.meta
    # the pitch comes from the width as drawn (2A/P = w / (1 + w/L)
    # before 2026-12-23, which said 4.04 here)
    assert m.meta["cells_across_w"] == pytest.approx(4.0, abs=0.01)
    assert m.meta["w_min_mm"] == pytest.approx(W_MM, abs=1e-6)
    assert raster_cells(m) == 4
    # aspect=1 is the same grid, not a different code path's result
    m1 = model(cells_per_w=4, aspect=1.0)
    assert m1.meta == m.meta
    assert np.array_equal(m1.rz.rz[0].mask, m.rz.rz[0].mask)


def test_aspect_stretches_cells_along_the_route_only():
    sq = model(cells_per_w=4)
    an = model(cells_per_w=4, aspect=4)
    a = an.meta["aspect"]
    assert a["applied"] and a["axis"] == "x" and a["requested"] == 4.0
    assert a["aligned_frac"] > 0.98
    # across the route: unchanged; along it: 4x longer
    assert an.meta["dy_mm"] == pytest.approx(sq.meta["dx_mm"], rel=0.02)
    assert an.meta["dy_mm"] == pytest.approx(W_MM / 4, rel=0.004)
    assert an.meta["dx_mm"] == pytest.approx(4 * an.meta["dy_mm"],
                                             rel=0.02)
    assert an.meta["ny"] == pytest.approx(sq.meta["ny"], abs=2)
    assert an.meta["nx"] == pytest.approx(sq.meta["nx"] / 4, abs=2)
    assert raster_cells(an) == 4
    assert an.meta["cells_across_w"] == pytest.approx(4.0, abs=0.02)
    assert an.rz.n < sq.rz.n / 3.5
    assert len(an.meta["iports"]) == len(sq.meta["iports"]) == 4


def test_short_trace_is_a_whole_number_of_cells():
    """A 6 mm trace: 2A/P says 0.108 mm, which made the 0.11 mm trace
    4.07 cells wide (4 or 5 as drawn). Both grids take their pitch from
    the width as drawn."""
    def short(**kw):
        return board_to_mom_ml(pair_geom(6.0), dense_cap=None, **kw)
    m = short(cells_per_w=4)
    assert m.meta["cells_across_w"] == pytest.approx(4.0, abs=0.01)
    assert raster_cells(m) == 4
    assert short(cells_per_w=4, aspect=4).meta["cells_across_w"] \
        == pytest.approx(4.0, abs=0.02)


def test_aspect_follows_a_route_along_y():
    an = model(along="y", cells_per_w=4, aspect=4)
    assert an.meta["aspect"]["axis"] == "y"
    assert an.meta["dy_mm"] == pytest.approx(4 * an.meta["dx_mm"],
                                             rel=0.02)
    assert raster_cells(an) == 4
    # the x-routed board, transposed
    ax = model(cells_per_w=4, aspect=4)
    assert np.array_equal(an.rz.rz[0].mask, ax.rz.rz[0].mask.T)


def _bent_geom():
    """The fixture pair plus an equally long trace at right angles on
    the same layer: no single route direction."""
    g = pair_geom(12.0)
    xa = 7.0
    extra = CopperLayerGeometry("In1.Cu", (Polygon(outline=tuple(
        (int(x * NM), int(y * NM)) for x, y in (
            (xa, 0.2), (xa + W_MM, 0.2), (xa + W_MM, 3.8),
            (xa, 3.8)))),), net="SIGP")
    more = tuple(CopperLayerGeometry("In1.Cu", (Polygon(outline=tuple(
        (int(x * NM), int(y * NM)) for x, y in (
            (xq, 0.2), (xq + W_MM, 0.2), (xq + W_MM, 3.8),
            (xq, 3.8)))),), net="SIGP") for xq in (3.0, 5.0, 9.0,
                                                    11.0))
    return BoardGeometry(source=g.source, stackup=g.stackup,
                         outline=g.outline,
                         copper=g.copper + (extra,) + more,
                         nets=g.nets, ports=g.ports)


def test_aspect_is_refused_when_the_route_is_not_axis_aligned(capsys):
    g = _bent_geom()
    sq = board_to_mom_ml(g, dense_cap=None, cells_per_w=4)
    an = board_to_mom_ml(g, dense_cap=None, cells_per_w=4, aspect=4)
    a = an.meta["aspect"]
    assert a["applied"] is False
    assert a["aligned_frac"] < ROUTE_ALIGNED_MIN
    assert "dy_mm" not in an.meta
    assert (an.meta["nx"], an.meta["ny"]) == (sq.meta["nx"],
                                              sq.meta["ny"])
    assert np.array_equal(an.rz.rz[0].mask, sq.rz.rz[0].mask)
    assert "square cells kept" in capsys.readouterr().out


def test_long_cells_keep_the_pad_ports_on_their_traces():
    """A pad site 0.25 mm in from a trace end whose cell centre falls
    past the end: before the snap (mom.board._port_cell) all four sites
    were dropped and the auto end ports landed on ONE of the two
    traces - a 2-port, silently."""
    import gen_p39_diff as gd
    g = gd.coupled_geom(10.0)
    sq = board_to_mom_ml(g, cells_per_w=4, aspect=1.0)
    for a in (2.0, 4.0):
        m = board_to_mom_ml(g, cells_per_w=4, aspect=a)
        assert m.meta["aspect"]["applied"]
        ip = m.meta["iports"]
        assert len(ip) == 4
        # the same two rows (one per trace) as the square grid
        assert {p[2] for p in ip} == {p[2] for p in sq.meta["iports"]}


def test_fractional_width_is_drawn_two_or_three_cells_wide():
    """0.11 mm on a 0.05 mm grid: where the pair sits decides whether
    each trace is 0.10 or 0.15 mm - a 36% spread in modeled width."""
    counts = {raster_cells(model(dx_mm=0.05, offset_mm=o))
              for o in (0.0, 0.02)}
    assert counts == {2, 3}
    m = model(dx_mm=0.05)
    assert m.meta["cells_across_w"] == pytest.approx(2.2, abs=0.05)
    assert raster_widths_mm(m.meta["w_min_mm"],
                            m.meta["cells_across_w"]) \
        == pytest.approx((0.10, 0.15), abs=0.003)
    # cells_per_w makes the width a whole number of cells wherever
    # the pair sits
    assert {raster_cells(model(cells_per_w=4, aspect=4, offset_mm=o))
            for o in (0.0, 0.007, 0.013, 0.02)} == {4}


def test_cli_reports_trace_resolution(tmp_path, capsys):
    from mom.cli import main as cli_main
    from pyff.geomcache import save_geometry_cache
    cache = tmp_path / "pair.ffgeo.json"
    save_geometry_cache(cache, {"pair": pair_geom(6.0)})
    common = [str(cache), "--name", "pair", "--band", "2:2",
              "--points", "1", "--gpu", "off", "--loss", "off"]
    assert cli_main(common + ["--cells-per-w", "4", "--aspect", "8",
                              "--out", str(tmp_path / "a")]) == 0
    text = capsys.readouterr().out
    assert "WARNING: narrowest" not in text
    rep = json.loads((tmp_path / "a" / "pair.report.json").read_text())
    val = rep["validity"]
    assert val["cells_across_w"] == pytest.approx(4.0, abs=0.03)
    assert val["z0_bias_pct_est"] == pytest.approx(
        Z0_BIAS_PCT_PER_CELL / 4, abs=0.1)
    assert "raster_w_mm" not in val
    assert rep["grid"]["dy_mm"] == pytest.approx(W_MM / 4, rel=0.01)
    assert rep["grid"]["dx_mm"] == pytest.approx(2 * W_MM, rel=0.03)
    assert val["dy_mm"] == rep["grid"]["dy_mm"]

    assert cli_main(common + ["--dx-mm", "0.05",
                              "--out", str(tmp_path / "b")]) == 0
    text = capsys.readouterr().out
    assert re.search(r"WARNING: the 0\.11 mm trace is 2\.[12]\d? cells",
                     text)
    assert "not a whole number" in text
    assert re.search(r"modeled 0\.10\d* or 0\.15\d* mm wide", text)
    assert re.search(r"WARNING: narrowest trace is 2\.[12]\d? cells",
                     text)
    val = json.loads(
        (tmp_path / "b" / "pair.report.json").read_text())["validity"]
    assert val["raster_w_mm"] == pytest.approx([0.10, 0.15], abs=0.003)
    assert val["z0_bias_pct_est"] == pytest.approx(3.9, abs=0.2)
    assert "dy_mm" not in val


def test_run_request_carries_the_grid_options_and_warnings(tmp_path):
    from pyff.run_request import RunRequest, run
    geom = pair_geom(6.0)
    kw = dict(backend="mom", nets=("SIGP", "SIGN"), f_min_hz=2e9,
              f_max_hz=2e9, points=1, gpu="off")
    good = run(RunRequest(out_dir=tmp_path / "g", options={
        "cells_per_w": 4, "aspect": 8, "loss": "off"}, **kw), geom)
    assert good.quality["validity"]["cells_across_w"] == pytest.approx(
        4.0, abs=0.03)
    assert not [w for w in good.warnings if "cells wide" in w]
    coarse = run(RunRequest(out_dir=tmp_path / "c", options={
        "dx_mm": 0.05, "loss": "off"}, **kw), geom)
    assert any(re.match(r"the 0\.11 mm trace is 2\.[12]\d? cells", w)
               and "not a whole number" in w for w in coarse.warnings)
    assert any(re.match(r"narrowest trace is only 2\.[12]\d? cells", w)
               for w in coarse.warnings)


@pytest.mark.mom
def test_gate_zdiff_within_5pct_of_cohn_on_the_anisotropic_grid():
    """The quality-plan criterion, on the cheapest grid that meets it:
    4 cells across, 16x aspect (762 unknowns)."""
    ref = 2 * cohn_z0(W_MM, S_MM, B_MM, ER)[1]
    z, info = zdiff_l2l(cells_per_w=4, aspect=16)
    assert info["raster_cells"] == 4
    assert abs(z / ref - 1) <= 0.05
    assert z / ref - 1 == pytest.approx(0.025, abs=0.006)
    assert PITCH_MM - W_MM == pytest.approx(S_MM)


@pytest.mark.mom
def test_gate_square_005_grid_misses_by_more_than_5pct():
    """Why the fix exists: the grid the real pair was first solved on
    reads 8% high when it draws the trace 2 cells wide. If this ever
    passes 5%, the bias model above is stale."""
    ref = 2 * cohn_z0(W_MM, S_MM, B_MM, ER)[1]
    z, info = zdiff_l2l(dx_mm=0.05, offset_mm=0.02)
    assert info["raster_cells"] == 2
    assert z / ref - 1 == pytest.approx(0.0845, abs=0.01)


def test_banked_width_report_supports_the_bias_constant():
    rep = json.loads((ROOT / "validation" / "reports"
                      / "p41_width.json").read_text())
    assert rep["gate"] is True and all(rep["gates"].values())
    for k, v in rep["bias_pct_times_cells"].items():
        assert 7.0 <= v <= 9.0, (k, v)
    assert max(rep["bias_pct_times_cells"].values()) \
        <= Z0_BIAS_PCT_PER_CELL + 0.3
    c = rep["cases"]
    assert abs(c["aspect4"]["err_pct"]) <= 5.0
    assert c["square_005_2c"]["err_pct"] > 5.0
    assert c["square_005_3c"]["err_pct"] < -5.0
