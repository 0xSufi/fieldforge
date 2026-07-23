# SPDX-License-Identifier: Apache-2.0
"""KiCad->shielded-MoM bridge gates (M3.2 bridge, item 1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))

from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa
                        LayerRole, Polygon, Stackup, StackupLayer)
from mom.board import BridgeError, board_to_mom  # noqa
from mom.ports import s_from_y, two_port_y       # noqa
from mom.rooftop import RooftopZ                 # noqa
from mom.shielded import Stack                   # noqa

NM = 1_000_000


def rect(xa, ya, xb, yb):
    return Polygon(outline=(
        (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
        (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))


def coupon_geometry(t_cu_nm=0):
    """The p31 coupled-stripline coupon as a BoardGeometry: 24x24 mm,
    two 1.2 mm strips on In1.Cu between full planes, er 2.2."""
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, t_cu_nm,
                     kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("In1.Cu", LayerRole.COPPER, t_cu_nm,
                     kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("B.Cu", LayerRole.COPPER, t_cu_nm,
                     kicad_layer=34),
    ))
    return BoardGeometry(
        source="synthetic://bridge-coupon", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu", (rect(0, 0, 24, 24),),
                                net="GND"),
            CopperLayerGeometry("In1.Cu",
                                (rect(0.0, 10.2, 15.0, 11.4),
                                 rect(9.0, 12.0, 24.0, 13.2)),
                                net="SIG"),
            CopperLayerGeometry("B.Cu", (rect(0, 0, 24, 24),),
                                net="GND"),
        ), nets=("SIG", "GND"))


def test_gate_mask_stack_ports_roundtrip():
    """Gate (a): mask bit-exact vs hand-built; stack exact; ports."""
    m = board_to_mom(coupon_geometry(), dx_mm=0.3)
    ref = np.zeros((80, 80), bool)
    ref[0:50, 34:38] = True
    ref[30:80, 40:44] = True
    assert m.rz.nx == m.rz.ny == 80
    assert np.array_equal(m.rz.mask, ref)
    st = m.rz.stack
    assert st.iface == 1
    assert st.layers[0] == (2.2, pytest.approx(1.0e-3, rel=1e-12))
    assert st.layers[1] == (2.2, pytest.approx(1.0e-3, rel=1e-12))
    assert [p[0] for p in m.ports] == ["x0", "xa"]
    assert m.meta["floor"] == "B.Cu"
    assert m.meta["cover"] == "F.Cu"


def test_gate_end_to_end_identity():
    """Gate (b): coupon through the bridge -> S21 identical to the
    direct-mask construction of p31 (same grid, same stack)."""
    m = board_to_mom(coupon_geometry(), dx_mm=0.3)
    mask = np.zeros((80, 80), bool)
    mask[0:50, 34:38] = True
    mask[30:80, 40:44] = True
    rz_direct = RooftopZ(24e-3, 24e-3, 80, 80, mask,
                         Stack(((2.2, 1.0e-3), (2.2, 1.0e-3)), 1),
                         km=8)
    f = 3.0e9
    s_b = s_from_y(two_port_y(m.rz, f))
    s_d = s_from_y(two_port_y(rz_direct, f))
    assert np.max(np.abs(s_b - s_d)) < 1e-12


def test_gate_microstrip_eps_eff_via_bridge():
    """Gate (c): microstrip line through the bridge (no cover plane
    -> synthetic air cover) within 2% of the direct-stack number."""
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, 600_000,
                     epsilon_r=4.3),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34),
    ))
    lc = 22 * 0.5                   # 11 mm stub, 0.5 mm cells
    g = BoardGeometry(
        source="synthetic://bridge-msl", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (rect(0.0, 9.1, lc, 10.9),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu", (rect(0, 0, 20, 20),),
                                net="GND"),
        ), nets=("SIG", "GND"))
    m = board_to_mom(g, dx_mm=0.15)
    # bridge model: quarter-wave stub resonance from the x0 wall gap
    sys.path.insert(0, str(ROOT / "tests"))
    from test_mom_m32 import _stub_resonance
    from mom.shielded import C0
    f_g = C0 / (4 * 11e-3 * np.sqrt(3.39))
    fr_b = _stub_resonance(m.rz, 0.75 * f_g, 1.15 * f_g)
    # direct-stack twin (identical grid/mask, hand-built stack)
    st_d = Stack(((4.3, 0.6e-3), (1.0, 8 * 0.6e-3)), 1)
    rz_d = RooftopZ(m.rz.a, m.rz.b, m.rz.nx, m.rz.ny, m.rz.mask,
                    st_d, km=8)
    fr_d = _stub_resonance(rz_d, 0.75 * f_g, 1.15 * f_g)
    ee_b = (C0 / (4 * 11e-3 * fr_b)) ** 2
    ee_d = (C0 / (4 * 11e-3 * fr_d)) ** 2
    assert abs(ee_b / ee_d - 1) < 0.02, (ee_b, ee_d)


def test_bridge_errors():
    """Multi-level metal, vias and y-edge feeds raise clear errors."""
    g = coupon_geometry()
    from pyff.model import Via
    g2 = BoardGeometry(source=g.source, stackup=g.stackup,
                       copper=g.copper,
                       vias=(Via(5 * NM, 5 * NM, 200_000, 400_000,
                                 "F.Cu", "B.Cu"),),
                       nets=g.nets)
    with pytest.raises(BridgeError, match="M3.3"):
        board_to_mom(g2, dx_mm=0.3)
    # second routed layer (notch the F.Cu plane -> not a full plane)
    cop = (CopperLayerGeometry("F.Cu", (rect(0, 0, 24, 20),),
                               net="GND"),) + g.copper[1:]
    g3 = BoardGeometry(source=g.source, stackup=g.stackup,
                       copper=cop, nets=g.nets)
    with pytest.raises(BridgeError, match="routed layer"):
        board_to_mom(g3, dx_mm=0.3)
    # y-edge feed
    cop = (g.copper[0],
           CopperLayerGeometry("In1.Cu", (rect(10, 0, 11.2, 15),),
                               net="SIG"), g.copper[2])
    g4 = BoardGeometry(source=g.source, stackup=g.stackup,
                       copper=cop, nets=g.nets)
    with pytest.raises(BridgeError, match="y edge"):
        board_to_mom(g4, dx_mm=0.3)
