# SPDX-License-Identifier: Apache-2.0
"""build_board_simspec meshing gates (ff-p12-ports lane).

Regression for the P1.2-2 Jetson root cause: thin diagonal trace
segments crossing coarse (lambda/N) mesh regions caught no FDTD edges,
the engine silently dropped them, and the trace BROKE in the model
(port drove an isolated island through ~0.3 pF). The fix adds corridor
mesh lines at one-trace-width pitch along every diagonal edge of
refine_nets polygons; these tests pin that behavior.
"""
from dataclasses import replace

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
    def _spec(self, pin_edges=True):
        g, ports = _guide_heavy_board()
        return build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                   name="fan", refine_nets=["SIG"],
                                   pin_edges=pin_edges)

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

    def test_unpinned_edges_keep_their_one_third_pair(self):
        """GPU FDTD (pin_edges=False): the feed plane is a line. A side of
        the port is a line, or, if the trace's edge there gets the 1/3-2/3
        pair, not: a line on the edge would undo the pair (p47). Port 1's
        trace has both edges, port 2's only the upper one."""
        g, ports = _guide_heavy_board()
        spec = self._spec(pin_edges=False)
        gy = np.asarray(spec.grid_y)
        res = W / 6

        def on(v):
            return np.abs(gy - v).min() < 1e-6
        paired = []
        for p in ports:
            assert p.x_mm in spec.grid_x
            for edge, inside in ((p.y_mm - W / 2, 1), (p.y_mm + W / 2, -1)):
                pair = (on(edge + inside * res / 3)
                        and on(edge - inside * 2 * res / 3))
                assert on(edge) != pair, (p.number, edge)
                paired.append(pair)
        assert paired == [True, True, False, True]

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


def test_a_straight_run_ends_on_its_inner_line_in_long_cells():
    """GPU FDTD mesh (pin_edges=False), the route as one outline: the
    straight run before the jog is copper to the inner line of each
    edge's 1/3-2/3 pair, both sides,
    also where its cells are long along it. The cell outside an edge
    holds a third of a cell of trace; a cell coarse only along the trace
    used to take it whole wherever the polygon's box went on past the
    edge - here on the side toward the jog (p44, 2026-12-23)."""
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_solver import rasterize_materials
    g, ports = _diag_board()
    h, k = W / 2, W / 2 * np.tan(np.pi / 8)
    one = _poly([(0, -h), (4 + k, -h), (10 + k, 6 - h), (14, 6 - h),
                 (14, 6 + h), (10 - k, 6 + h), (4 - k, h), (0, h)])
    sig, gnd = g.copper
    g = replace(g, copper=(replace(sig, polygons=(one,)), gnd))
    spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                               name="d", refine_nets=["SIG"],
                               pin_edges=False)
    x, y, z = (np.asarray(a) for a in (spec.grid_x, spec.grid_y,
                                       spec.grid_z))
    mat, eps, _ = rasterize_materials(
        g, grid_tables_from_lines(x, y, z), x, y, z)
    k = int(np.argmin(np.abs(
        z - g.stackup.copper_sheet_z_nm("F.Cu") / NM)))
    pec = (np.asarray(eps)[np.asarray(mat)] < 0)[:-1, :-1, k]
    cx = (x[1:] + x[:-1]) / 2
    rows = np.where((cx > 0.5) & (cx < 3.5))[0]
    assert (np.diff(x)[rows] > 0.6 * W).any()      # some long cells
    inner = W / 2 - W / 6 / 3
    for i in rows:
        js = np.where(pec[i] & (np.abs((y[1:] + y[:-1]) / 2) < 1.0))[0]
        assert y[js[0]] == pytest.approx(-inner, abs=1e-6), x[i]
        assert y[js[-1] + 1] == pytest.approx(inner, abs=1e-6), x[i]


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



class TestCutPlanesGoOn:
    """bridge3090 pair: ground planes cut 3 mm from the nets rang against
    each other and the run never ended."""

    def _plane(self, cutout):
        from dataclasses import replace

        from pyff.ffdtd_driver import grid_tables_from_lines
        from pyff.ffdtd_solver import rasterize_materials
        from pyff.run_board_ffdtd import open_grid
        g, ports = _diag_board()             # plane: x -2..16, y -3..9
        g = replace(g, cutout=cutout and tuple(int(v * NM) for v in cutout))
        spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                   name="c", refine_nets=["SIG"])
        x, y, z = (np.asarray(a) for a in open_grid(spec))
        mat, eps, _ = rasterize_materials(
            g, grid_tables_from_lines(x, y, z), x, y, z)
        pec = np.asarray(eps)[np.asarray(mat)] < 0

        def sheet(layer):
            k = int(np.argmin(np.abs(
                z - g.stackup.copper_sheet_z_nm(layer) / NM)))
            return pec[:-1, :-1, k]
        return sheet, (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2

    def test_without_a_cutout_the_plane_ends_where_it_is_drawn(self):
        sheet, cx, cy = self._plane(None)
        gnd = sheet("B.Cu")
        assert gnd[(cx > -2) & (cx < 16)][:, (cy > -3) & (cy < 9)].all()
        assert not gnd[cx < -2].any() and not gnd[cx > 16].any()
        assert not gnd[:, cy < -3].any() and not gnd[:, cy > 9].any()

    def test_a_plane_cut_on_every_side_fills_the_grid(self):
        sheet, _cx, _cy = self._plane((-2, -3, 16, 9))
        assert sheet("B.Cu").all()
        assert not sheet("F.Cu").all()       # the trace is not carried on

    def test_only_the_cut_sides_go_on(self):
        """East of the plane the window is 1 mm further out: the plane
        ends in the board there and stays as drawn."""
        sheet, cx, cy = self._plane((-2, -3, 17, 9))
        gnd = sheet("B.Cu")
        assert gnd[cx < 16].all()
        assert not gnd[cx > 16].any()

    def test_trace_inside_the_cutout_is_as_drawn(self):
        a, _cx, _cy = self._plane(None)
        b, _cx, _cy = self._plane((-2, -3, 16, 9))
        assert (a("F.Cu") == b("F.Cu")).all()


def _via_through_a_plane(clear_mm=0.3525):
    """F.Cu trace, via, B.Cu trace; a ground plane on In1 between them
    with the via's clearance hole. Grid: fine across, 0.2 mm along."""
    from shapely.geometry import Point, box

    from pyff.extract import _shapely_to_model
    from pyff.model import Via
    h = 0.2
    stack = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(0.035 * NM), kicad_layer=0),
        StackupLayer("c1", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=4.5, loss_tangent=0.0, material="t"),
        StackupLayer("In1.Cu", LayerRole.COPPER, int(0.035 * NM),
                     kicad_layer=4),
        StackupLayer("c2", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=4.5, loss_tangent=0.0, material="t"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(0.035 * NM),
                     kicad_layer=34)))
    plane = box(-2 * NM, -3 * NM, 10 * NM, 3 * NM).difference(
        Point(4 * NM, 0).buffer(clear_mm * NM, 32))
    g = BoardGeometry(
        source="test://via", stackup=stack,
        copper=(CopperLayerGeometry(
                    "F.Cu", (_poly([(0, -.1), (4, -.1), (4, .1), (0, .1)]),),
                    net="SIG"),
                CopperLayerGeometry(
                    "B.Cu", (_poly([(4, -.1), (8, -.1), (8, .1), (4, .1)]),),
                    net="SIG"),
                CopperLayerGeometry("In1.Cu", _shapely_to_model(plane),
                                    net="GND")),
        vias=(Via(int(4 * NM), 0, int(0.2 * NM), int(0.45 * NM),
                  "F.Cu", "B.Cu", net="SIG"),),
        nets=("SIG", "GND"))
    x = np.round(np.concatenate([np.arange(-3, 3.4, 0.2),
                                 np.arange(3.4, 4.6, 0.02),
                                 np.arange(4.6, 11.01, 0.2)]), 6)
    y = np.round(np.arange(-4.1, 4.11, 0.2), 6)   # cell centres on y = 0
    z = np.round(np.concatenate([np.arange(-1.0, 0.0, 0.2),
                                 [0.0, 0.035, 0.085, 0.135, 0.185, 0.235,
                                  0.285, 0.335, 0.385, 0.435, 0.47],
                                 np.arange(0.6, 1.6, 0.2)]), 6)
    return g, x, y, z


class TestViaThroughAPlane:
    """bridge3090 NV12 pair: each via crossed the planes through a
    0.13 mm clearance ring, in cells 0.2 mm long, and stayed welded to
    them. Every port then drove a short."""

    def _raster(self):
        from pyff.ffdtd_driver import grid_tables_from_lines
        from pyff.ffdtd_solver import _rasterize
        g, x, y, z = _via_through_a_plane()
        mg, _eps, _kap = _rasterize(g, grid_tables_from_lines(x, y, z),
                                    x, y, z)
        return g, mg, x, y, z

    def test_via_is_not_welded_to_the_plane_it_crosses(self):
        from scipy import ndimage

        from pyff.ffdtd_solver import joined_nets
        g, mg, x, y, z = self._raster()
        assert joined_nets(mg) == []
        lab, _n = ndimage.label(mg.mat == mg.pec_idx)

        def at(xv, yv, layer):
            k = mg.sheet_k(g.stackup, layer)
            return int(lab[int(np.searchsorted(x, xv) - 1),
                           int(np.searchsorted(y, yv) - 1), k])
        top, bottom, plane = (at(1.0, 0.0, "F.Cu"), at(7.0, 0.0, "B.Cu"),
                              at(1.0, 2.0, "In1.Cu"))
        assert top and top == bottom         # the via still carries the net
        assert plane and plane != top

    def test_a_weld_is_reported(self):
        from pyff.ffdtd_solver import joined_nets
        g, mg, x, y, z = self._raster()
        k = mg.sheet_k(g.stackup, "In1.Cu")
        j = int(np.searchsorted(y, 0.0) - 1)
        i0, i1 = (int(np.searchsorted(x, v) - 1) for v in (4.0, 5.0))
        mg.mat[i0:i1 + 1, j, k] = mg.pec_idx   # a strap across the ring
        assert joined_nets(mg) == [("GND", "SIG")]


class TestSheetsAreSheets:
    """A copper cell used to be PEC: Ex, Ey and Ez of the cell pinned.
    That is a sheet one cell thick to the electric field and none to the
    magnetic field, and without its far row of edges. On bridge3090's
    0.19 mm layers a stripline read 12 % low and 7 % slow."""

    def _raster(self):
        from pyff.ffdtd_driver import grid_tables_from_lines
        from pyff.ffdtd_solver import _rasterize, _sheets
        g, x, y, z = _via_through_a_plane()
        mg, eps, kap = _rasterize(g, grid_tables_from_lines(x, y, z),
                                  x, y, z)
        mat = mg.mat.copy()
        _sheets(mg, mat, eps, kap)
        return g, mg, mat, np.asarray(eps), x, y, z

    @staticmethod
    def _cell(lines, v):
        return int(np.searchsorted(lines, v, side="right") - 1)

    def test_a_copper_cell_pins_ex_and_ey_and_leaves_ez(self):
        from pyff.ffdtd_solver import sheet_eps
        g, mg, mat, eps, x, y, z = self._raster()
        k = mg.sheet_k(g.stackup, "In1.Cu")
        i, j = self._cell(x, 1.0), self._cell(y, 2.0)
        assert eps[mat[i, j, k]] == sheet_eps(0, 4.5)
        # nothing of the plane is left above or below its node plane
        assert eps[mat[i, j, k + 1]] == 4.5 and eps[mat[i, j, k - 1]] == 4.5

    def test_the_far_edges_of_a_strip_are_pinned_by_their_owners(self):
        from pyff.ffdtd_solver import sheet_eps
        g, mg, mat, eps, x, y, z = self._raster()
        k = mg.sheet_k(g.stackup, "F.Cu")
        i, j = self._cell(x, 1.0), self._cell(y, 0.0)   # the one cell across
        row = [float(eps[mat[i, q, k]]) for q in (j - 1, j, j + 1, j + 2)]
        assert row == [4.5, sheet_eps(0, 4.5), sheet_eps(1, 4.5), 4.5]
        # along the strip, past its end at x = 8 on B.Cu: Ey of the next cell
        kb = mg.sheet_k(g.stackup, "B.Cu")
        ie = self._cell(x, 7.9)
        col = [float(eps[mat[q, j, kb]]) for q in (ie, ie + 1, ie + 2)]
        assert col[0] == sheet_eps(0, 1.0)      # B.Cu's own thickness: air
        assert col[1] == sheet_eps(2, 1.0) and col[2] == 1.0

    def test_a_barrel_stays_metal_through_the_planes_it_crosses(self):
        g, mg, mat, eps, x, y, z = self._raster()
        i, j = self._cell(x, 4.0), self._cell(y, 0.0)
        k0, k1 = (mg.sheet_k(g.stackup, n) for n in ("F.Cu", "B.Cu"))
        assert all(mat[i, j, k] == mg.pec_idx for k in range(k0, k1))
        # its last sheet it only touches
        assert eps[mat[i, j, k1]] <= -2.0

    def test_inner_copper_layers_are_not_an_air_gap(self):
        g, mg, mat, eps, x, y, z = self._raster()
        k = mg.sheet_k(g.stackup, "In1.Cu")
        # in the via's clearance hole, at the level of the plane's copper
        i, j = self._cell(x, 4.3), self._cell(y, 0.0)
        assert eps[mg.base[i, j, k]] == 4.5
        # above the top foil it is still air
        assert eps[mg.base[i, j, mg.sheet_k(g.stackup, "F.Cu") - 1]] == 1.0

    def test_prepreg_fills_before_core(self):
        from pyff.ffdtd_solver import _resin_of
        layers = [StackupLayer("F.Cu", LayerRole.COPPER, 35_000,
                               kicad_layer=0),
                  StackupLayer("pp", LayerRole.DIELECTRIC_PREPREG, 100_000,
                               epsilon_r=3.8),
                  StackupLayer("In1.Cu", LayerRole.COPPER, 35_000,
                               kicad_layer=4),
                  StackupLayer("core", LayerRole.DIELECTRIC_CORE, 100_000,
                               epsilon_r=4.6),
                  StackupLayer("In2.Cu", LayerRole.COPPER, 35_000,
                               kicad_layer=6),
                  StackupLayer("pp2", LayerRole.DIELECTRIC_PREPREG, 100_000,
                               epsilon_r=3.8),
                  StackupLayer("B.Cu", LayerRole.COPPER, 35_000,
                               kicad_layer=34)]
        assert [_resin_of(layers, q) for q in (0, 2, 4, 6)] == [
            None, 1, 5, None]

    def test_copper_is_the_sheet_not_the_row_past_its_edge(self):
        """The SIBC masks are copper_cells. All metal was the mask until
        the cells past each strip edge, which pin one edge, came with
        sheets: the conductor-loss instruments' strips read a cell wide
        on two sides (p31 2-6 dB hot)."""
        from pyff.ffdtd_solver import copper_cells
        g, mg, mat, eps, x, y, z = self._raster()
        k = mg.sheet_k(g.stackup, "F.Cu")
        i, j = self._cell(x, 1.0), self._cell(y, 0.0)
        cu = copper_cells(mat[i, j - 1:j + 3, k], eps)
        assert cu.tolist() == [False, True, False, False]
        assert copper_cells(mat, eps)[mat == mg.pec_idx].all()  # barrels

    def test_markers_decode(self):
        from pyff.ffdtd_solver import sheet_eps
        assert sheet_eps(0, 1.0) == -2.0          # PEC stays (-2, 0)
        assert sheet_eps(2, 4.5) == -2005.5


class TestCellsUnderAPort:
    """The stack is meshed at an eighth of the board's thickness, graded
    from the copper layers: 44 um cells beside a 0.11 mm trace and 4 of
    them down to its plane on 0.19 mm layers. Such a stripline read 7.7 %
    low in impedance; 3.4 % with 18 um cells at the sheet."""

    @staticmethod
    def _stripline(h):
        cu = int(0.035 * NM)
        names = (("In1.Cu", 4), ("In2.Cu", 6), ("In3.Cu", 8))
        layers = []
        for q, (n, kl) in enumerate(names):
            if q:
                layers.append(StackupLayer(
                    f"d{q}", LayerRole.DIELECTRIC_CORE, int(h * NM),
                    epsilon_r=4.5, loss_tangent=0.0, material="t"))
            layers.append(StackupLayer(n, LayerRole.COPPER, cu,
                                       kicad_layer=kl))
        plane = (_poly([(-3, -3), (13, -3), (13, 3), (-3, 3)]),)
        g = BoardGeometry(
            source="test://strip", stackup=Stackup(layers=tuple(layers)),
            copper=(CopperLayerGeometry("In1.Cu", plane, net="GND"),
                    CopperLayerGeometry("In3.Cu", plane, net="GND"),
                    CopperLayerGeometry("In2.Cu", (_poly(
                        [(0, -.055), (10, -.055), (10, .055), (0, .055)]),),
                        net="SIG")),
            nets=("SIG", "GND"))
        ports = [BoardPort(1, 0.0, 0.0, "+x", "In2.Cu", "In1.Cu", 0.11),
                 BoardPort(2, 10.0, 0.0, "-x", "In2.Cu", "In1.Cu", 0.11)]
        return g, ports

    @staticmethod
    def _cells(g, ports, a, b):
        spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                   name="s", refine_nets=["SIG"])
        z = np.asarray(spec.grid_z)
        za, zb = sorted(g.stackup.copper_sheet_z_nm(n) / NM for n in (a, b))
        return int(((z > za + 1e-9) & (z < zb - 1e-9)).sum()) + 1, z

    def test_a_thin_trace_on_thin_layers_is_meshed_for_the_trace(self):
        from pyff.board_sim import MIN_GAP_CELLS
        g, ports = self._stripline(0.185714)
        under, z = self._cells(g, ports, "In1.Cu", "In2.Cu")
        over, _z = self._cells(g, ports, "In2.Cu", "In3.Cu")
        assert under >= MIN_GAP_CELLS and over >= MIN_GAP_CELLS
        # a sixth of the trace width on both sides of its sheet
        q = int(np.argmin(np.abs(z - g.stackup.copper_sheet_z_nm("In2.Cu")
                                 / NM)))
        assert max(z[q + 1] - z[q], z[q] - z[q - 1]) <= 1.05 * 0.11 / 6
        # every stackup interface is still a mesh line
        for layer in g.stackup.layers:
            for v in g.stackup.z_span_nm(layer.name):
                assert np.min(np.abs(z - v / NM)) < 1e-9
        # ... and no slivers: nothing was halved to grade against them
        inner = z[(z >= 0.0) & (z <= 0.48)]
        assert np.diff(inner).min() > 0.015
        assert len(z) < 60

    def test_a_trace_that_has_the_cells_keeps_its_mesh(self):
        from pyff import board_sim
        g, ports = _diag_board()            # 0.5 mm core ...
        wide = [BoardPort(p.number, p.x_mm, p.y_mm, p.direction, p.layer,
                          p.ref_layer, 3.0) for p in ports]   # ... 3 mm wide
        cells, z = self._cells(g, wide, "F.Cu", "B.Cu")
        assert cells >= board_sim.MIN_GAP_CELLS
        planes = [v / NM for layer in g.stackup.layers
                  for v in g.stackup.z_span_nm(layer.name)]
        stack = [float(v) for v in z if min(planes) <= v <= max(planes)]
        assert board_sim._gap_lines(g, wide, planes, stack, 6.0, 1.5) == (
            stack, 0.0)

    def test_cells_grow_from_the_trace_and_end_on_the_far_side(self):
        from pyff.board_sim import _toward
        lines, last = _toward(1.0, 0.0, 0.1, 0.25, 1.3)   # downward
        cells = -np.diff([1.0] + lines + [0.0])
        assert cells[0] == pytest.approx(0.1, rel=0.2)
        assert np.all(np.diff(cells) >= -1e-12) and cells.max() <= 0.3
        assert last == pytest.approx(cells[-1])
        assert _toward(0.0, 0.03, 0.05, 0.1, 1.3) == ([], 0.03)


class TestPortsBetweenTwoPlanes:
    """A port feeds its trace against one plane. Between two planes that
    launches a wave between them as well: on a stripline 0.8 mm from its
    planes eps_eff read 4.41 for 4.5, on bridge3090's pair S12 was 0.13
    off S21. The planes are joined behind the feed."""

    @staticmethod
    def _raster(g, ports):
        from pyff.ffdtd_driver import grid_tables_from_lines
        from pyff.ffdtd_solver import _rasterize
        spec = build_board_simspec(g, ports, excite_port=1, fmax_hz=6e9,
                                   name="s", refine_nets=["SIG"])
        x, y, z = (np.asarray(v, float) for v in (
            spec.grid_x, spec.grid_y, spec.grid_z))
        mg, eps, kap = _rasterize(g, grid_tables_from_lines(x, y, z),
                                  x, y, z)
        at = [int(np.argmin(np.abs(z - g.stackup.copper_sheet_z_nm(n) / NM)))
              for n in ("In1.Cu", "In2.Cu", "In3.Cu")]
        cell = (int(np.argmin(np.abs(x))), int(np.argmin(np.abs(y))))
        return mg, eps, kap, x, at, cell

    def _tie(self, g, ports):
        from pyff.ffdtd_solver import _tie_planes
        mg, eps, kap, x, (k1, k2, k3), cell = self._raster(g, ports)
        before = mg.mat.copy()
        at = _tie_planes(mg, cell, k2, k1, 0, -1, 0.11)
        return mg, eps, kap, before, at, (k1, k2, k3), cell

    def test_the_planes_are_joined_behind_the_feed(self):
        from pyff.ffdtd_solver import _sheets, joined_nets
        g, ports = TestCellsUnderAPort._stripline(0.185714)
        mg, eps, kap, before, at, (k1, _k2, k3), (i, j) = self._tie(g, ports)
        # as far behind the feed as the trace is from its plane, 0.1 mm
        # and more from the end of the trace
        assert at["behind_mm"] == pytest.approx(0.1857, abs=0.06)
        assert at["x_mm"] < -0.1 and at["y_mm"] == pytest.approx(0, abs=0.02)
        new = np.argwhere(mg.mat != before)
        assert set(new[:, 2]) == set(range(k1 + 1, k3))   # plane to plane
        assert len(set(new[:, 0])) == 1 and new[0, 0] < i - 1
        assert abs(new[:, 1] - j).max() <= 4              # the port's width
        assert mg.solid[new[:, 0], new[:, 1], new[:, 2]].all()
        assert mg.solid[new[0, 0], j, k1]                 # ... and into it
        assert joined_nets(mg) == []
        mat = mg.mat.copy()
        _sheets(mg, mat, eps, kap)
        e = np.asarray(eps)[mat[new[0, 0], j, k1:k3]]
        assert ((e < 0) & (e > -2)).all()                 # metal, Ez too

    def test_a_port_with_one_plane_is_left_alone(self):
        g, ports = TestCellsUnderAPort._stripline(0.185714)
        g = replace(g, copper=tuple(c for c in g.copper
                                    if c.layer_name != "In3.Cu"))
        mg, _e, _k, before, at, _ks, _c = self._tie(g, ports)
        assert at is None and np.array_equal(mg.mat, before)

    def test_a_plane_of_another_net_is_not_tied(self):
        g, ports = TestCellsUnderAPort._stripline(0.185714)
        g = replace(g, nets=g.nets + ("VCC",), copper=tuple(
            replace(c, net="VCC") if c.layer_name == "In3.Cu" else c
            for c in g.copper))
        mg, _e, _k, before, at, _ks, _c = self._tie(g, ports)
        assert at is None and np.array_equal(mg.mat, before)

    def test_no_tie_through_other_copper(self):
        from pyff.ffdtd_solver import joined_nets
        g, ports = TestCellsUnderAPort._stripline(0.185714)
        # another net's track on the trace's layer, across behind the port
        g = replace(g, nets=g.nets + ("B",), copper=g.copper + (
            CopperLayerGeometry("In2.Cu", (_poly(
                [(-3, -1), (-0.3, -1), (-0.3, 1), (-3, 1)]),), net="B"),))
        mg, _e, _k, before, at, _ks, _c = self._tie(g, ports)
        # the one place left is the 0.3 mm between the two, less 0.1 mm
        # of clearance on either side
        assert at is None or -0.2 <= at["x_mm"] <= -0.1
        assert joined_nets(mg) == []
