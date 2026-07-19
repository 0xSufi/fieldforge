# SPDX-License-Identifier: Apache-2.0
"""P0.3 extractor integration tests on the StickHub demo (USB hub, real
diff pairs, zones, vias). Requires KiCad + Xvfb; skipped otherwise."""
import shutil
from pathlib import Path

import pytest

BOARD = Path(__file__).parent.parent / "validation" / "boards" / "stickhub" / "StickHub.kicad_pcb"
DIFF_PAIR = ["/U1D+", "/U1D-"]
NETS = DIFF_PAIR + ["GND"]

needs_kicad = pytest.mark.skipif(
    shutil.which("pcbnew") is None or shutil.which("xvfb-run") is None,
    reason="requires KiCad 9.x and Xvfb",
)


@pytest.fixture(scope="module")
def extraction():
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board

    with headless_board(BOARD) as (kicad, board):
        geometry, report = extract_geometry(board, NETS, board_path=str(BOARD))
    return geometry, report


@needs_kicad
@pytest.mark.kicad
class TestStickHubExtraction:
    def test_stackup_two_copper_with_dielectric(self, extraction):
        geometry, _ = extraction
        coppers = geometry.stackup.copper_layers()
        assert [c.name for c in coppers] == ["F.Cu", "B.Cu"]
        assert all(c.thickness_nm > 0 for c in coppers)
        ds = [l for l in geometry.stackup.layers if l.role.value in ("core", "prepreg")]
        assert len(ds) == 1
        assert ds[0].epsilon_r is not None and 1.0 < ds[0].epsilon_r < 12.0
        assert geometry.stackup.board_thickness_nm() > 1_000_000

    def test_diff_pair_copper_extracted(self, extraction):
        geometry, _ = extraction
        by_net = {}
        for c in geometry.copper:
            by_net.setdefault(c.net, []).append(c)
        for net in DIFF_PAIR:
            assert net in by_net, f"no copper extracted for {net}"
            total_polys = sum(len(c.polygons) for c in by_net[net])
            assert total_polys >= 1

    def test_polygons_are_valid_and_sane(self, extraction):
        from shapely.geometry import Polygon as ShpPolygon

        geometry, _ = extraction
        checked = 0
        for c in geometry.copper:
            for p in c.polygons:
                sp = ShpPolygon(p.outline, p.holes)
                assert sp.is_valid, f"invalid polygon on {c.layer_name}/{c.net}"
                assert sp.area > 0
                checked += 1
        assert checked > 0

    def test_gnd_zone_has_holes(self, extraction):
        """The GND pour must carry clearance holes (it surrounds other nets)."""
        geometry, _ = extraction
        gnd = [c for c in geometry.copper if c.net == "GND"]
        assert gnd
        assert any(len(p.holes) > 0 for c in gnd for p in c.polygons)

    def test_ports_found_for_diff_pair(self, extraction):
        geometry, _ = extraction
        for net in DIFF_PAIR:
            ports = [p for p in geometry.ports if p.net == net]
            assert 1 <= len(ports) <= 4, f"{net}: unexpected port count {len(ports)}"

    def test_ports_carry_direction_and_width(self, extraction):
        """Regression: renumbering in extract_geometry must not drop the
        v2 port fields (the GUI's automatic port synthesis needs them)."""
        geometry, _ = extraction
        sig_ports = [p for p in geometry.ports if p.net in DIFF_PAIR]
        assert sig_ports
        for p in sig_ports:
            assert p.direction in ("+x", "-x", "+y", "-y")
            assert p.width_nm and p.width_nm > 0

    def test_report_provenance(self, extraction):
        _, report = extraction
        assert report.counts["tracks"] > 0
        assert report.counts["zone_polygons"] > 0
        assert report.counts["pad_shapes"] > 0

    def test_round_trip_through_json(self, extraction):
        from pyff.model import BoardGeometry

        geometry, _ = extraction
        assert BoardGeometry.from_json(geometry.to_json()) == geometry
