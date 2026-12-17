# SPDX-License-Identifier: Apache-2.0
"""Graded-grid v0 unit tests: smoothness bound, max resolution, 1/3-2/3
edge snapping, fixed-line preservation, polygon edge extraction."""
import numpy as np
import pytest

from pyff.mesh import (
    GridBuilder,
    GridSpec,
    MetalEdge,
    check_smoothness,
    one_third_two_third,
    open_boundary_lines,
    polygon_axis_edges,
    smooth_mesh_lines,
)

RATIO = 1.5


def assert_grid_ok(lines, max_res, ratio=RATIO, fixed=()):
    cells = np.diff(lines)
    assert np.all(cells > 0), "duplicate or unsorted lines"
    assert np.max(cells) <= max_res * (1 + 1e-6), f"cell {np.max(cells)} > {max_res}"
    assert check_smoothness(lines) <= ratio * (1 + 1e-6)
    for f in fixed:
        assert np.min(np.abs(lines - f)) < 1e-9, f"fixed line {f} lost"


class TestSmoothMeshLines:
    def test_uniform_fill(self):
        lines = smooth_mesh_lines([0.0, 10.0], max_res=1.0)
        assert_grid_ok(lines, 1.0, fixed=[0.0, 10.0])
        assert len(lines) >= 11

    def test_graded_from_fine_feature(self):
        # a 0.1-wide feature at the left of a 20-long domain
        lines = smooth_mesh_lines([0.0, 0.1, 20.0], max_res=2.0)
        assert_grid_ok(lines, 2.0, fixed=[0.0, 0.1, 20.0])
        # growth must be gradual: the cell right of 0.1 can't exceed 0.1*1.5
        cells = np.diff(lines)
        i = int(np.argmin(np.abs(lines - 0.1)))
        assert cells[i] <= 0.1 * RATIO * (1 + 1e-6)

    def test_fine_feature_in_middle(self):
        lines = smooth_mesh_lines([-10.0, -0.05, 0.05, 10.0], max_res=1.0)
        assert_grid_ok(lines, 1.0, fixed=[-10.0, -0.05, 0.05, 10.0])

    def test_fixed_lines_never_move(self):
        fixed = [0.0, 0.3333, 1.0, 4.5, 11.0]
        lines = smooth_mesh_lines(fixed, max_res=0.7)
        for f in fixed:
            assert f in lines

    def test_min_res_merges_near_duplicates(self):
        lines = smooth_mesh_lines([0.0, 1e-7, 5.0, 5.0 + 2e-7, 10.0],
                                  max_res=1.0, min_res=1e-3)
        assert_grid_ok(lines, 1.0)
        assert np.min(np.diff(lines)) > 1e-3 * 0.5

    def test_already_fine_grid_untouched(self):
        fine = np.linspace(0, 1, 21)
        out = smooth_mesh_lines(fine, max_res=0.05)
        assert np.allclose(out, fine)

    def test_pathological_wide_ratio(self):
        # 1 um next to 100 mm gap - worst realistic case (via pad vs board)
        lines = smooth_mesh_lines([0.0, 0.001, 100.0], max_res=5.0)
        assert_grid_ok(lines, 5.0, fixed=[0.0, 0.001, 100.0])


class TestOneThirdTwoThird:
    def test_placement_lower_edge(self):
        # metal to the right (inside_sign=+1): line res/3 inside, 2res/3 outside
        out = one_third_two_third([MetalEdge(10.0, +1)], res=0.3)
        assert pytest.approx(10.1) == out[0]
        assert pytest.approx(9.8) == out[1]

    def test_placement_upper_edge(self):
        out = one_third_two_third([MetalEdge(10.0, -1)], res=0.3)
        assert pytest.approx(9.9) == out[0]
        assert pytest.approx(10.2) == out[1]


class TestPolygonEdges:
    # CCW rectangle in mathematical orientation
    RECT = [(0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)]

    def test_x_edges_signs(self):
        edges = polygon_axis_edges(self.RECT, axis=0)
        by_coord = {e.coord: e.inside_sign for e in edges}
        assert by_coord == {4.0: -1, 0.0: +1}  # metal left of x=4, right of x=0

    def test_y_edges_signs(self):
        edges = polygon_axis_edges(self.RECT, axis=1)
        by_coord = {e.coord: e.inside_sign for e in edges}
        assert by_coord == {0.0: +1, 2.0: -1}

    def test_cw_polygon_flips(self):
        cw = list(reversed(self.RECT))
        by_coord = {e.coord: e.inside_sign for e in polygon_axis_edges(cw, axis=0)}
        assert by_coord == {4.0: -1, 0.0: +1}  # same physical answer

    def test_oblique_segments_ignored(self):
        tri = [(0.0, 0.0), (4.0, 1.0), (0.0, 2.0)]
        assert polygon_axis_edges(tri, axis=1) == []
        # the single vertical segment (x=0) is picked up
        xe = polygon_axis_edges(tri, axis=0)
        assert len(xe) == 1 and xe[0].coord == 0.0 and xe[0].inside_sign == +1


class TestGridBuilder:
    def test_microstrip_like_grid(self):
        """A 3-wide trace on a 20-wide board: metal edges refined, board
        edges present, everything smooth."""
        spec = GridSpec(metal_res=0.3, max_res=2.0)
        gb = GridBuilder(spec)
        gb.add_polygon([(-1.5, 0.0), (1.5, 0.0), (1.5, 50.0), (-1.5, 50.0)])
        gb.add_fixed(0, -10.0, 10.0)
        x = gb.bake_axis(0)
        assert_grid_ok(x, 2.0, fixed=[-10.0, 10.0])
        # 1/3-2/3 lines around the +-1.5 metal edges must survive baking
        for want in (1.5 + 0.2, 1.5 - 0.1, -1.5 - 0.2, -1.5 + 0.1):
            assert np.min(np.abs(x - want)) < 1e-9, f"missing 1/3-2/3 line at {want}"

    def test_z_axis_fixed_only(self):
        spec = GridSpec(metal_res=0.3, max_res=0.5)
        gb = GridBuilder(spec)
        gb.add_fixed(2, 0.0, 0.035, 1.6, 1.635, 5.0, -5.0)
        z = gb.bake_axis(2)
        assert_grid_ok(z, 0.5, fixed=[0.0, 0.035, 1.6, 1.635])


class TestOpenBoundary:
    LINES = [0.0, 0.1, 0.25, 0.5, 1.0, 1.4, 1.6, 1.7]

    def test_board_lines_kept_and_absorber_outside(self):
        x = open_boundary_lines(self.LINES, air=8.0, n_absorber=10)
        n = len(self.LINES)
        i0 = int(np.where(x == 0.0)[0][0])
        assert np.array_equal(x[i0:i0 + n], self.LINES)
        assert np.all(np.diff(x) > 0)
        # the innermost absorber line is at least `air` off the board mesh
        assert x[10] <= -8.0 + 1e-9
        assert x[-11] >= 1.7 + 8.0 - 1e-9

    def test_graded_and_capped(self):
        x = open_boundary_lines(self.LINES, air=8.0, n_absorber=10)
        d = np.diff(x)
        assert d.max() <= 0.5 + 1e-12            # largest board cell
        out = d[:list(x).index(0.0) + 1]
        assert np.max(out[:-1] / out[1:]) <= 1.3 + 1e-9
        assert np.allclose(d[:10], d[0])         # equal absorber cells

    def test_no_air(self):
        x = open_boundary_lines(self.LINES, air=0.0, n_absorber=3)
        assert len(x) == len(self.LINES) + 6


def test_board_path_keeps_the_absorber_off_the_board():
    """With its cells taken from inside the board mesh the absorber
    started 0.12 mm from the trace."""
    from test_run_request import microstrip_board

    from pyff.board_sim import build_board_simspec, ports_from_geometry
    from pyff.run_board_ffdtd import (ABSORBER_CELLS, AIR_WAVELENGTHS,
                                      open_grid)
    g = microstrip_board()
    spec = build_board_simspec(g, ports_from_geometry(g, nets=["SIG"]),
                               excite_port=1, fmax_hz=6e9, name="m",
                               refine_nets=["SIG"])
    air = AIR_WAVELENGTHS * 299.792458 / 6.0
    d = ABSORBER_CELLS
    for ax, opened in zip((spec.grid_x, spec.grid_y, spec.grid_z),
                          open_grid(spec)):
        assert opened[d] <= ax[0] - air + 1e-9
        assert opened[-d - 1] >= ax[-1] + air - 1e-9
    # what the old path did, so the comparison stays on record
    assert spec.grid_z[d] > -0.2
