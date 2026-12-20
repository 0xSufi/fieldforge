# SPDX-License-Identifier: Apache-2.0
"""build_board_simspec meshing gates (ff-p12-ports lane).

Regression for the P1.2-2 Jetson root cause: thin diagonal trace
segments crossing coarse (lambda/N) mesh regions caught no FDTD edges,
the engine silently dropped them, and the trace BROKE in the model
(port drove an isolated island through ~0.3 pF). The fix adds corridor
mesh lines at one-trace-width pitch along every diagonal edge of
refine_nets polygons; these tests pin that behavior.
"""
import numpy as np
import pytest

from pyff.board_sim import BoardPort, build_board_simspec
from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                        Polygon, Stackup, StackupLayer)

NM = 1_000_000
W = 0.15  # trace width (mm)


def _poly(pts):
    return Polygon(outline=tuple((int(x * NM), int(y * NM)) for x, y in pts))


def _diag_board():
    """0.15 mm trace: straight run, long 45-degree jog, straight run."""
    t_cu, h = 0.035, 0.5
    stack = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=4.3, loss_tangent=0.0, material="t"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(t_cu * NM),
                     kicad_layer=34)))
    w2 = W / 2
    trace = [
        _poly([(0, -w2), (4, -w2), (4, w2), (0, w2)]),
        # 45-degree segment from (4,0) to (10,6), drawn as a ribbon
        _poly([(4 - w2, 0), (4 + w2, 0), (10 + w2, 6), (10 - w2, 6)]),
        _poly([(10 - w2, 6), (14, 6 - w2 + w2), (14, 6 + w2), (10 - w2, 6 + w2)]),
    ]
    gnd = [_poly([(-2, -3), (16, -3), (16, 9), (-2, 9)])]
    g = BoardGeometry(
        source="test://diag", stackup=stack,
        copper=(CopperLayerGeometry("F.Cu", tuple(trace), net="SIG"),
                CopperLayerGeometry("B.Cu", tuple(gnd), net="GND")),
        nets=("SIG", "GND"))
    ports = [BoardPort(1, 0.0, 0.0, "+x", "F.Cu", "B.Cu", W),
             BoardPort(2, 14.0, 6.0, "-x", "F.Cu", "B.Cu", W)]
    return g, ports


class TestDiagonalCorridor:
    def test_mesh_pitch_along_diagonal_run(self):
        g, ports = _diag_board()
        spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                   name="diag", refine_nets=["SIG"])
        gx = np.asarray(spec.grid_x)
        gy = np.asarray(spec.grid_y)
        # inside the diagonal bbox both axes must be at <= ~1.2 trace
        # widths pitch so the ribbon cannot cross a cell untouched
        for lines, lo, hi in ((gx, 4.2, 9.8), (gy, 0.2, 5.8)):
            sel = lines[(lines >= lo) & (lines <= hi)]
            assert len(sel) > 3, "no corridor lines inside the diagonal bbox"
            assert float(np.max(np.diff(sel))) <= 1.2 * W, \
                "corridor pitch too coarse - diagonal trace can break"

    def test_axis_aligned_board_unaffected(self):
        g, ports = _diag_board()
        # same board with the diagonal replaced by an axis-aligned L
        w2 = W / 2
        trace = (
            _poly([(0, -w2), (10 + w2, -w2), (10 + w2, w2), (0, w2)]),
            _poly([(10 - w2, 0), (10 + w2, 0), (10 + w2, 6 + w2),
                   (10 - w2, 6 + w2)]),
            _poly([(10 - w2, 6 - w2), (14, 6 - w2), (14, 6 + w2),
                   (10 - w2, 6 + w2)]),
        )
        from dataclasses import replace
        g2 = replace(g, copper=(
            CopperLayerGeometry("F.Cu", trace, net="SIG"),
            g.copper[1]))
        spec = build_board_simspec(g2, ports, excite_port=1, fmax_hz=6e9,
                                   name="ortho", refine_nets=["SIG"])
        spec_d = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                     name="diag", refine_nets=["SIG"])
        # the corridor logic must not blow up axis-aligned boards
        n_ortho = len(spec.grid_x) * len(spec.grid_y)
        n_diag = len(spec_d.grid_x) * len(spec_d.grid_y)
        assert n_ortho < 0.6 * n_diag, \
            "axis-aligned board should mesh far lighter than diagonal"


def _guide_heavy_board():
    """The diagonal trace drawn as a fan of 40 slightly rotated ribbons,
    the way arcs and teardrops arrive from KiCad: each edge brings its
    own guide lines."""
    from dataclasses import replace
    g, ports = _diag_board()
    w2 = W / 2
    fan = tuple(_poly([(4 - w2, 0), (4 + w2, 0),
                       (10 + w2, 6 - 0.011 * q), (10 - w2, 6 - 0.011 * q)])
                for q in range(40))
    sig, gnd = g.copper
    return replace(g, copper=(
        replace(sig, polygons=sig.polygons + fan), gnd)), ports


class TestGuideLinesDoNotPileUp:
    def _spec(self):
        g, ports = _guide_heavy_board()
        return build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                   name="fan", refine_nets=["SIG"])

    def test_no_cell_below_a_twentieth_of_the_trace(self):
        """StickHub reached W / 60, which made 36 M cells and 5 fs."""
        spec = self._spec()
        for ax in (spec.grid_x, spec.grid_y):
            assert float(np.min(np.diff(ax))) >= W / 20

    def test_diagonal_steps_stay_fine(self):
        """Coarse stairs slow the wave (w/2 steps: 0.9 ps per mm)."""
        spec = self._spec()
        for ax, lo, hi in ((spec.grid_x, 4.2, 9.8),
                           (spec.grid_y, 0.2, 5.8)):
            a = np.asarray(ax)
            sel = a[(a >= lo) & (a <= hi)]
            assert float(np.max(np.diff(sel))) <= 2.01 * W / 6

    def test_grid_hardly_grows_with_the_number_of_edges(self):
        g, ports = _diag_board()
        one = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                  name="one", refine_nets=["SIG"])
        fan = self._spec()
        assert len(fan.grid_x) <= 2.5 * len(one.grid_x)
        assert len(fan.grid_y) <= 2.5 * len(one.grid_y)

    def test_port_lines_stay_exact(self):
        g, ports = _guide_heavy_board()
        spec = self._spec()
        for p in ports:
            assert p.x_mm in spec.grid_x
            assert p.y_mm - W / 2 in spec.grid_y
            assert p.y_mm + W / 2 in spec.grid_y

    def test_port_along_y_gets_its_box_on_the_grid(self):
        g, ports = _guide_heavy_board()
        turned = [BoardPort(1, 5.0, 3.0, "+y", "F.Cu", "B.Cu", W, 0.45),
                  BoardPort(2, 9.0, 8.0, "-y", "F.Cu", "B.Cu", W, 0.45)]
        spec = build_board_simspec(g, turned, excite_port=1, fmax_hz=6e9,
                                   name="b", refine_nets=["SIG"])
        gx, gy = np.asarray(spec.grid_x), np.asarray(spec.grid_y)
        for p, far in zip(turned, (3.45, 7.55)):
            for v in (p.y_mm, far):
                assert np.abs(gy - v).min() < 1e-9
            for v in (p.x_mm - W / 2, p.x_mm + W / 2):
                assert np.abs(gx - v).min() < 1e-9

    def test_ports_a_few_um_out_of_line_share_a_line(self):
        """HackRF neapolitan: a feed plane 2.5 um from another port's
        line made a 2.5 um cell."""
        g, ports = _guide_heavy_board()
        p = ports[0]
        near = [p, BoardPort(2, p.x_mm + 0.0025, p.y_mm + 3.0, p.direction,
                             p.layer, p.ref_layer, W, p.length_mm)]
        spec = build_board_simspec(g, near, excite_port=1, fmax_hz=6e9,
                                   name="b", refine_nets=["SIG"])
        gx = np.asarray(spec.grid_x)
        assert p.x_mm in gx
        assert np.diff(gx).min() > 0.33 * W / 6 * 0.99


def _pec_label(g, ports):
    """Connected-metal labels of the rasterized board, and a lookup."""
    from scipy import ndimage

    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_solver import rasterize_materials
    spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                               name="b", refine_nets=["SIG"])
    grid = [np.asarray(a) for a in (spec.grid_x, spec.grid_y, spec.grid_z)]
    mat, eps, _ = rasterize_materials(
        g, grid_tables_from_lines(*grid), *grid)
    pec = np.asarray(eps)[np.asarray(mat)] < 0
    lab, _n = ndimage.label(pec)

    def at(x, y, layer):
        z = g.stackup.copper_sheet_z_nm(layer) / NM
        i, j, k = (int(np.argmin(np.abs(a - v)))
                   for a, v in zip(grid, (x, y, z)))
        return int(lab[i, j, k])
    return at


def test_part_to_an_unmodeled_net_does_not_short_the_trace():
    """StickHub C12: a supply capacitor whose strip crossed the signal."""
    from dataclasses import replace

    from pyff.model import Bridge
    g, ports = _diag_board()
    pour = CopperLayerGeometry(
        "F.Cu", (_poly([(1, -2), (3, -2), (3, -0.5), (1, -0.5)]),),
        net="GND")
    g = replace(g, copper=g.copper + (pour,))

    def cap(net_b):
        return Bridge("C12", "0.1uF", "C", int(2 * NM), int(-1 * NM),
                      int(2 * NM), int(1 * NM), "F.Cu", "GND", net_b)
    at = _pec_label(replace(g, bridges=(cap("+5V"),)), ports)
    assert at(0.5, 0.0, "F.Cu") != 0
    assert at(0.5, 0.0, "F.Cu") != at(2.0, -1.5, "F.Cu")
    # a part between two modeled nets still joins them
    at = _pec_label(replace(g, bridges=(cap("SIG"),)), ports)
    assert at(0.5, 0.0, "F.Cu") == at(2.0, -1.5, "F.Cu")


def test_a_diagonal_is_drawn_about_as_wide_as_it_is():
    """One large cell anywhere in a trace's bounding box used to fatten
    all of it: 150 um came out 215 um wide."""
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_solver import rasterize_materials
    g, ports = _diag_board()
    spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                               name="d", refine_nets=["SIG"])
    x, y, z = (np.asarray(a) for a in (spec.grid_x, spec.grid_y,
                                       spec.grid_z))
    mat, eps, _ = rasterize_materials(
        g, grid_tables_from_lines(x, y, z), x, y, z)
    k = int(np.argmin(np.abs(
        z - g.stackup.copper_sheet_z_nm("F.Cu") / NM)))
    pec = (np.asarray(eps)[np.asarray(mat)] < 0)[:-1, :-1, k]
    cx = (x[1:] + x[:-1]) / 2
    sel = (cx > 5.0) & (cx < 9.0)
    area = float((pec * np.diff(x)[:, None] * np.diff(y)[None, :])[sel].sum())
    # the fixture's ribbon is W wide measured along x
    assert area / 4.0 == pytest.approx(W, rel=0.12)


class TestCurrentLoopSpansTheConductor:
    """The GPU port's current loop: all of the copper under the port."""

    LINES = np.arange(0.0, 2.01, 0.1)            # 20 cells of 0.1 mm

    def _span(self, lo, hi, centre, w=0.4):
        from pyff.ffdtd_solver import _conductor_span
        pec = np.zeros(20, bool)
        pec[lo:hi] = True
        nominal = np.where((self.LINES >= centre - w / 2 - 1e-9)
                           & (self.LINES <= centre + w / 2 + 1e-9))[0]
        return _conductor_span(pec, self.LINES, centre, int(nominal[0]),
                               int(nominal[-1]), w), (int(nominal[0]),
                                                      int(nominal[-1]))

    def test_track_of_the_nominal_width_is_unchanged(self):
        got, nominal = self._span(8, 12, 1.0)
        assert got == nominal == (8, 12)

    def test_pad_wider_than_the_track_and_off_centre(self):
        got, nominal = self._span(7, 14, 1.0)
        assert nominal == (8, 12) and got == (7, 14)

    def test_pour_or_port_off_the_copper_keeps_the_nominal_span(self):
        assert self._span(0, 20, 1.0)[0] == (8, 12)      # > 3 widths
        assert self._span(14, 18, 1.0)[0] == (8, 12)     # centre bare

