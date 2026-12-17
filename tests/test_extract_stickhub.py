# SPDX-License-Identifier: Apache-2.0
"""StickHub through the extractor: chips on both sides, routing under
them. Until 2026-12 every pad was drawn on every copper layer, which
tied /U1D+ to /U1D- (U1 is on the back, the pair runs on the front) and
12 of the 22 signal ports sat on no copper or on the wrong layer."""
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "validation" / "boards" / "stickhub" / "StickHub.kicad_pcb"
PAIRS = [(f"/U{q}D+", f"/U{q}D-") for q in range(1, 5)]
MM = 1_000_000

pytestmark = [
    pytest.mark.kicad,
    pytest.mark.skipif(
        shutil.which("pcbnew") is None or shutil.which("xvfb-run") is None,
        reason="requires KiCad 9.x and Xvfb")]


@pytest.fixture(scope="module")
def extracted():
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    nets = [n for p in PAIRS for n in p] + ["GND"]
    with headless_board(BOARD) as (_kicad, board):
        return extract_geometry(board, nets, board_path=str(BOARD))


def _copper(geometry, net, layer):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    return unary_union([Polygon(p.outline, p.holes)
                        for c in geometry.copper
                        if c.net == net and c.layer_name == layer
                        for p in c.polygons])


def test_no_copper_of_different_nets_overlaps(extracted):
    _g, report = extracted
    assert not [w for w in report.warnings if "copper-overlap" in w]


def test_back_side_chip_has_no_pads_on_the_front(extracted):
    from shapely.geometry import Point
    g, _report = extracted
    u1_pad19 = Point(153.5166 * MM, 101.8701 * MM)
    assert _copper(g, "/U1D+", "B.Cu").contains(u1_pad19)
    assert not _copper(g, "/U1D+", "F.Cu").contains(u1_pad19)


def test_every_signal_port_sits_on_its_own_copper(extracted):
    from shapely.geometry import Point
    g, _report = extracted
    ports = [p for p in g.ports if p.net != "GND"]
    assert len(ports) == 16
    step = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
    for p in ports:
        ux, uy = step[p.direction]
        own = _copper(g, p.net, p.layer_name)
        for d in (0.05, 0.2, 0.4):          # along the port structure
            at = Point(p.x_nm + ux * d * MM, p.y_nm + uy * d * MM)
            assert own.contains(at), (p.net, p.name, p.layer_name, d)


def test_ports_over_no_ground_are_refused(extracted):
    """The far ends of /U1D+- run beside their ground, not over it: one
    over bare board, one over the pair's other trace."""
    from pyff.board_sim import (clip_geometry, ports_from_geometry,
                                require_port_returns)
    g, _report = extracted
    nets = list(PAIRS[0])
    g = clip_geometry(g, nets, margin_mm=3.0)
    ports = ports_from_geometry(g, nets=nets)
    with pytest.raises(ValueError, match="no return path") as e:
        require_port_returns(g, ports, nets)
    assert [p.number for p in ports
            if f"port {p.number} at" in str(e.value)] == [2, 4]
