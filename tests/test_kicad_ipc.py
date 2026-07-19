# SPDX-License-Identifier: Apache-2.0
"""P0.1 integration test: headless KiCad IPC API against the microwave demo.

Verifies the exact API surface the extractor (P0.3) depends on:
board metadata, nets, pads, pad polygons, and the stackup.
"""
import shutil
from pathlib import Path

import pytest

BOARD = Path(__file__).parent.parent / "validation" / "boards" / "microwave" / "microwave.kicad_pcb"

needs_kicad = pytest.mark.skipif(
    shutil.which("pcbnew") is None or shutil.which("xvfb-run") is None,
    reason="requires KiCad 9.x and Xvfb",
)


@pytest.fixture(scope="module")
def board_session():
    from pyff.kicad_session import headless_board

    with headless_board(BOARD) as (kicad, board):
        yield kicad, board


@needs_kicad
@pytest.mark.kicad
class TestIpcApi:
    def test_version_is_kicad9(self, board_session):
        kicad, _ = board_session
        v = kicad.get_version()
        assert v.major == 9

    def test_board_identity(self, board_session):
        _, board = board_session
        assert board.name == "microwave.kicad_pcb"
        assert board.get_copper_layer_count() == 2

    def test_pads_present(self, board_session):
        _, board = board_session
        assert len(board.get_pads()) == 8

    def test_pad_polygons(self, board_session):
        _, board = board_session
        pads = board.get_pads()
        polys = board.get_pad_shapes_as_polygons(pads[:3])
        assert len(polys) == 3

    def test_stackup_exposes_copper_thickness(self, board_session):
        """The critical P0 question: stackup fields over IPC (risk register #9)."""
        _, board = board_session
        stackup = board.get_stackup()
        layers = stackup.layers
        assert layers, "stackup returned no layers"
        copper = [l for l in layers if l.material_name == "copper"]
        assert copper, "no copper layers in stackup"
        # microwave demo: 35 um copper foil, thickness reported in nm
        assert copper[0].thickness == 35_000
