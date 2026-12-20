# SPDX-License-Identifier: Apache-2.0
"""KiCad->shielded-MoM bridge gates (M3.2 bridge, item 1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa
                        LayerRole, Polygon, Stackup, StackupLayer)
from mom.board import BridgeError, board_to_mom  # noqa
from mom.ports import s_from_y, two_port_y       # noqa
from mom.rooftop import RooftopZ                 # noqa
from mom.shielded import Stack                   # noqa

pytestmark = pytest.mark.mom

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
    from test_mom_shielded import _stub_resonance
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


# ------------------------------------------------- item 2: loss --

from mom.ports import gamma_from_l2l  # noqa: E402

ETA0 = 376.730313668


def _thru(a_mm, nx, wc, dy_mm, margin, stack, sigma=None):
    ny = wc + 2 * margin
    mask = np.zeros((nx, ny), bool)
    mask[:, margin:margin + wc] = True
    return RooftopZ(a_mm * 1e-3, ny * dy_mm * 1e-3, nx, ny, mask,
                    stack, km=8, sigma=sigma)


def _alpha_l2l(stack, sigma, f, wc=12, w_mm=1.2):
    dy = w_mm / wc
    margin = int(round(4.0 / dy))
    rz1 = _thru(18.0, 48, wc, dy, margin, stack, sigma)
    rz2 = _thru(36.0, 96, wc, dy, margin, stack, sigma)
    g = gamma_from_l2l(s_from_y(two_port_y(rz1, f)),
                       s_from_y(two_port_y(rz2, f)), 18e-3)
    return g.real                            # Np/m


def test_gate_loss_pec_regression():
    """Gate (2a): sigma=None bit-identical; sigma=1e13 within 1e-3
    of the PEC S-params."""
    er, c = 2.2, 2e-3
    st = Stack(((er, c / 2), (er, c / 2)), 1)
    dy = 1.2 / 12
    margin = int(round(4.0 / dy))
    rz_pec = _thru(18.0, 48, 12, dy, margin, st, None)
    rz_hi = _thru(18.0, 48, 12, dy, margin, st, 1e13)
    f = 2.5e9
    s_pec = s_from_y(two_port_y(rz_pec, f))
    s_hi = s_from_y(two_port_y(rz_hi, f))
    assert np.max(np.abs(s_pec - s_hi)) < 1e-3
    # and sigma=None is EXACTLY the old path
    z1 = rz_pec.assemble(f)
    rz_pec2 = _thru(18.0, 48, 12, dy, margin, st)
    assert np.array_equal(z1, rz_pec2.assemble(f))


def test_gate_loss_stripline_alpha():
    """Gate (2c): WIDE-strip stripline alpha_c vs the exact
    parallel-plate closed form alpha = 2 Rs sqrt(er) / (eta0 b)
    (strip two faces at J/2 each + both planes; fringing at w/b = 4
    is inside the [0.80, 1.20] window). The w-2d/b+2d incremental
    form is NOT used: with a zero-thickness Z0 formula it has no
    strip-face term and undercounts by ~2x."""
    er, b_gs = 2.2, 0.3e-3
    st = Stack(((er, b_gs / 2), (er, b_gs / 2)), 1)
    sigma = 5.8e7
    for f in (2.0e9, 4.0e9):
        a_sim = _alpha_l2l(st, sigma, f, wc=12, w_mm=1.2)
        rs = np.sqrt(np.pi * f * 4e-7 * np.pi / sigma)
        a_ref = 2.0 * rs * np.sqrt(er) / (ETA0 * b_gs)
        ratio = a_sim / a_ref
        assert 0.80 <= ratio <= 1.20, (f, a_sim, a_ref, ratio)


def test_gate_loss_microstrip_alpha():
    """Gate (2b): canonical microstrip cross-section (w 1.2 mm,
    h 0.6 mm, er 4.3, sigma 5.8e7) alpha_c vs wheeler_alpha_c,
    ratio in [0.80, 1.20] at 2 freqs (f capped so beta*dL < pi,
    the L/2L branch validity limit - 6 GHz flips the branch and
    reads a negative alpha)."""
    from pyff.msl_sibc import wheeler_alpha_c
    st = Stack(((4.3, 0.6e-3), (1.0, 4.8e-3)), 1)
    sigma = 5.8e7
    for f in (2.0e9, 3.5e9):
        a_sim = _alpha_l2l(st, sigma, f, wc=12, w_mm=1.2)
        a_ref = float(wheeler_alpha_c(np.array([f]))[0]) * 1000.0
        ratio = a_sim / a_ref                   # both Np/m
        assert 0.80 <= ratio <= 1.20, (f, a_sim, a_ref, ratio)


# ---- layer and port choice on a via-dropped net (bridge3090 NV12, HackRF
# LNA915): what the phantom pads of the old extraction had hidden

def _six_layer(copper, vias=(), ports=(), nets=("S", "GND")):
    names = ["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"]
    layers = []
    for q, n in enumerate(names):
        if q:
            layers.append(StackupLayer(
                f"d{q}", LayerRole.DIELECTRIC_CORE, 200_000, epsilon_r=4.0))
        layers.append(StackupLayer(n, LayerRole.COPPER, 0, kicad_layer=q))
    plane = rect(0, 0, 24, 8)
    planes = tuple(CopperLayerGeometry(n, (plane,), net="GND")
                   for n in ("In1.Cu", "In3.Cu"))
    return BoardGeometry(source="t", stackup=Stackup(layers=tuple(layers)),
                         copper=tuple(copper) + planes, vias=tuple(vias),
                         ports=tuple(ports), nets=nets)


def _buried_route(*ports):
    """In2 trace from a via at x=4 to a via at x=20, pads on F.Cu."""
    from pyff.model import Via
    vias = [Via(x_nm=x * NM, y_nm=4 * NM, drill_nm=200_000,
                diameter_nm=400_000, from_layer="F.Cu", to_layer="B.Cu",
                net="S") for x in (4, 20)]
    return _six_layer(
        [CopperLayerGeometry("In2.Cu", (rect(3.8, 3.9, 20.2, 4.1),),
                             net="S"),
         CopperLayerGeometry("F.Cu", (rect(2, 3.8, 4.2, 4.2),
                                      rect(19.8, 3.8, 22, 4.2)), net="S")],
        vias, ports)


def _site(x, direction, layer):
    from pyff.model import PortSpec
    return PortSpec("P", int(x * NM), 4 * NM, layer, "S",
                    direction=direction, width_nm=200_000,
                    site_kind="trace_end")


def _port_x_mm(m):
    return sorted(round((p[1] + .5) * 24 / m.meta["nx"])
                  for p in m.meta["iports"])


def test_via_end_gets_one_port():
    """A site set back from the via, or on a layer that is not modeled,
    is the same trace end the via port already feeds."""
    from mom.board import board_to_mom_ml
    for site in (_site(4.4, "+x", "In2.Cu"), _site(4.2, "+x", "F.Cu")):
        m = board_to_mom_ml(_buried_route(site), cells_per_w=2)
        assert m.meta["levels"] == ["In2.Cu"]
        assert not m.meta["auto_end_ports"]
        assert _port_x_mm(m) == [4, 20], site


def test_site_away_from_the_vias_is_kept():
    from mom.board import board_to_mom_ml
    for site in (_site(12, "+x", "In2.Cu"),      # a tap in the middle
                 _site(4.4, "-x", "In2.Cu")):    # faces the via: not its end
        m = board_to_mom_ml(_buried_route(site), cells_per_w=2)
        assert len(m.meta["iports"]) == 3, site


def test_layer_without_the_net_is_never_picked():
    """LNA915: the net is on F.Cu only; In2 holds scraps of ground."""
    from mom.board import board_to_mom_ml
    g = _six_layer(
        [CopperLayerGeometry("F.Cu", (rect(6, 3.9, 18, 4.1),), net="S"),
         CopperLayerGeometry("In2.Cu", (rect(6, 1, 8, 2),), net="GND")])
    m = board_to_mom_ml(g, cells_per_w=2)
    assert m.meta["levels"] == ["F.Cu"] and m.meta["floor"] == "In1.Cu"
