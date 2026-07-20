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
