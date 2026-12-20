# SPDX-License-Identifier: Apache-2.0
"""P0.3 gauntlet: extraction on >=3 public boards this repo did not create.

Boards (cloned into ../test-boards by validation/fetch_boards.sh):
- Antmicro Jetson Orin Baseboard - KiCad 8 format, 8 copper layers, CSI pairs
- Great Scott Gadgets HackRF One - KiCad 6 format, 4 layers, RF baseband pairs
- Winterbloom Castor & Pollux mainboard - KiCad 9 format, 4 layers

Each case: open headless -> extract a diff pair -> assert copper, stackup,
ports, and JSON round-trip. Exercises three format generations through the
same IPC path.
"""
import shutil
from pathlib import Path

import pytest

TB = Path(__file__).parent.parent.parent / "test-boards"

CASES = [
    pytest.param(
        TB / "jetson-orin-baseboard" / "jetson-orin-baseboard.kicad_pcb",
        ["CSI0_CLK_P", "CSI0_CLK_N"],
        8,          # copper layers
        id="antmicro-jetson-orin-8L",
    ),
    pytest.param(
        TB / "hackrf" / "hardware" / "hackrf-one" / "hackrf-one.kicad_pcb",
        ["/baseband/IA+", "/baseband/IA-"],
        4,
        id="hackrf-one-4L",
    ),
    pytest.param(
        TB / "Castor_and_Pollux" / "hardware" / "mainboard" / "mainboard.kicad_pcb",
        ["GND"],    # synth module: no diff pairs; extract the plane net
        4,
        id="castor-pollux-4L",
    ),
]

needs_kicad = pytest.mark.skipif(
    shutil.which("pcbnew") is None or shutil.which("xvfb-run") is None,
    reason="requires KiCad 9.x and Xvfb",
)


@needs_kicad
@pytest.mark.kicad
@pytest.mark.parametrize("board_path,nets,n_copper", CASES)
def test_public_board_extraction(board_path, nets, n_copper):
    if not board_path.exists():
        pytest.skip(f"{board_path} not fetched (run validation/fetch_boards.sh)")

    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board
    from pyff.model import BoardGeometry

    with headless_board(board_path) as (kicad, board):
        geometry, report = extract_geometry(board, nets, board_path=str(board_path))

    # stackup: right copper count, monotonically increasing z, dielectric data
    coppers = geometry.stackup.copper_layers()
    assert len(coppers) == n_copper
    z = [geometry.stackup.z_span_nm(c.name) for c in coppers]
    assert z == sorted(z), "copper layers out of stackup order"
    ds = [l for l in geometry.stackup.layers if l.role.value in ("core", "prepreg")]
    assert len(ds) == n_copper - 1
    assert all(d.epsilon_r and 1.0 < d.epsilon_r < 12.0 for d in ds)

    # copper actually extracted for every requested net
    nets_with_copper = {c.net for c in geometry.copper}
    for net in nets:
        assert net in nets_with_copper, f"no copper for {net} ({report.counts})"

    # every polygon valid
    from shapely.geometry import Polygon as ShpPolygon

    for c in geometry.copper:
        for p in c.polygons:
            sp = ShpPolygon(p.outline, p.holes)
            assert sp.is_valid and sp.area > 0

    # signal nets get plausible port sites
    if len(nets) > 1:
        for net in nets:
            assert any(p.net == net for p in geometry.ports), f"no ports on {net}"

    # lossless round trip
    assert BoardGeometry.from_json(geometry.to_json()) == geometry


LNA = TB / "hackrf" / "hardware" / "LNA915" / "LNA915.kicad_pcb"
MARZ = TB / "hackrf" / "hardware" / "marzipan" / "marzipan.kicad_pcb"


@needs_kicad
@pytest.mark.kicad
@pytest.mark.skipif(not LNA.exists(), reason="test-boards not fetched")
def test_site_kind_tagging_and_overlap_guard():
    """P2 item 2: walked-clean sites tag trace_end, fallbacks tag raw;
    a net whose port structures overlap raises the actionable error
    (LNA915 Net-(C1-Pad1): 0.94 mm separation, two 0.5 mm ports)."""
    from pyff.board_sim import clip_geometry, ports_from_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board

    net = "Net-(C1-Pad1)"
    with headless_board(LNA) as (kicad, b):
        g, _rep = extract_geometry(b, [net, "GND"], board_path=str(LNA))
    kinds = {p.site_kind for p in g.ports if p.net == net}
    assert kinds == {"raw"}, kinds       # every endpoint is a fallback
    g = clip_geometry(g, [net], margin_mm=3.0)
    with pytest.raises(ValueError, match="too short to port"):
        ports_from_geometry(g, ref_layer=None, nets=[net],
                            max_ports_per_net=2)


@needs_kicad
@pytest.mark.kicad
@pytest.mark.skipif(not MARZ.exists(), reason="test-boards not fetched")
def test_raw_only_net_keeps_ports():
    """Raw-only nets with adequate separation keep their ports -
    marzipan converges with sane S despite failed walks; walk failure
    alone must not disqualify a net."""
    from pyff.board_sim import clip_geometry, ports_from_geometry
    from pyff.extract import extract_geometry
    from pyff.kicad_session import headless_board

    net = "Net-(C102-Pad1)"
    with headless_board(MARZ) as (kicad, b):
        g, _rep = extract_geometry(b, [net, "GND"], board_path=str(MARZ))
    g = clip_geometry(g, [net], margin_mm=3.0)
    ports = ports_from_geometry(g, ref_layer=None, nets=[net],
                                max_ports_per_net=2)
    assert len(ports) == 2
    # the net runs along y and ends in a 36 um jog onto its pad; the
    # port there used to point along the jog (+x)
    assert {p.direction for p in ports} == {"+y", "-y"}
