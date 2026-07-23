# SPDX-License-Identifier: Apache-2.0
"""M3.4 gates: pours as modeled metal (bridge v3), outer routing,
cross-layer via mutuals + solver scale."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyff"))

from pyff.model import (BoardGeometry, CopperLayerGeometry,  # noqa
                        LayerRole, PortSpec, Polygon, Stackup,
                        StackupLayer)
from mom.board import (BridgeError, board_to_mom_ml,  # noqa
                       solve_iports)
from mom.ports import gamma_from_l2l, s_from_y, two_port_y  # noqa
from mom.rooftop import MultiRooftopZ                # noqa
from mom.shielded import Stack                       # noqa

NM = 1_000_000
C0 = 299792458.0


def rect(xa, ya, xb, yb):
    return Polygon(outline=(
        (int(xa * NM), int(ya * NM)), (int(xb * NM), int(ya * NM)),
        (int(xb * NM), int(yb * NM)), (int(xa * NM), int(yb * NM))))


def _microstrip_geometry(a_mm=16.0, b_mm=8.4, w=(3.6, 4.8),
                         pour_gap=None, ports=()):
    """B.Cu plane + In1.Cu strip microstrip. pour_gap=(y0, y1)
    adds coplanar In1.Cu GND pours outside that band."""
    st = Stackup(layers=(
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34),
    ))
    copper = [
        CopperLayerGeometry("In1.Cu",
                            (rect(0, w[0], a_mm, w[1]),),
                            net="SIG"),
        CopperLayerGeometry("B.Cu", (rect(0, 0, a_mm, b_mm),),
                            net="GND"),
    ]
    if pour_gap is not None:
        copper.append(CopperLayerGeometry(
            "In1.Cu", (rect(0, 0, a_mm, pour_gap[0]),
                       rect(0, pour_gap[1], a_mm, b_mm)),
            net="GND"))
    return BoardGeometry(
        source="synthetic://m34", stackup=st,
        outline=rect(0, 0, a_mm, b_mm),
        copper=tuple(copper), nets=("SIG", "GND"), ports=ports)


# ---------------- M3.4a: pours as modeled metal ----------------

def test_gate_a_pour_in_mask_identity():
    """Gate (a): coplanar-pour coupon through the bridge is
    bit-identical to the direct hand-built masks + same solve."""
    ports = (PortSpec("p1", int(1.35 * NM), int(4.35 * NM),
                      "In1.Cu", "SIG"),
             PortSpec("p2", int(14.55 * NM), int(4.35 * NM),
                      "In1.Cu", "SIG"))
    g = _microstrip_geometry(pour_gap=(2.4, 6.0), ports=ports)
    m = board_to_mom_ml(g, dx_mm=0.3)
    assert m.meta["mode"] == "sandwich"
    assert m.meta["pours_in_mask"] == ["In1.Cu"]
    assert m.meta["floor"] == "B.Cu"
    # direct construction: strip cells + pour cells on one level
    nx, ny = 53, 28
    assert (m.meta["nx"], m.meta["ny"]) == (nx, ny)
    ref = np.zeros((nx, ny), bool)
    ref[:, 12:16] = True                  # strip y 3.6..4.8
    ref[:, 0:8] = True                    # pour y 0..2.4
    ref[:, 20:28] = True                  # pour y 6.0..8.4
    assert np.array_equal(m.rz.rz[0].mask, ref)
    st = Stack(tuple(m.meta["stack"]), 1)
    ml = MultiRooftopZ(m.rz.a, m.rz.b, nx, ny, [(1, ref)], st, km=8)
    from mom.board import MomBoardModel
    direct = MomBoardModel(rz=ml, ports=m.meta["iports"],
                           meta=dict(m.meta))
    f = 2.0e9
    s_b, _ = solve_iports(m, f)
    s_d, _ = solve_iports(direct, f)
    assert np.max(np.abs(s_b - s_d)) < 1e-12
    # ports are the real pad sites, not the auto fallback
    assert not m.meta["auto_end_ports"]
    assert [p[3] for p in m.meta["iports"]] == ["ground", "ground"]


def test_gate_a2_pour_drop_regression():
    """pour_mode='drop' reproduces the M3.3 signal-only mask."""
    g = _microstrip_geometry(pour_gap=(2.4, 6.0))
    m = board_to_mom_ml(g, dx_mm=0.3, pour_mode="drop")
    assert m.meta["pours_dropped"] == ["In1.Cu"]
    ref = np.zeros((53, 28), bool)
    ref[:, 12:16] = True
    assert np.array_equal(m.rz.rz[0].mask, ref)


def _z0_fit_ml(ml, freqs, a_m, beta, lvl):
    yim = []
    for f in freqs:
        z = ml.assemble(f)
        v, sel = ml.wall_port_rhs('x0', lvl)
        i_sol = np.linalg.solve(z, v)
        iin = np.sum(i_sol[sel]) * (ml.b / ml.ny)
        yim.append((iin / 1.0).imag)
    m = np.stack([-1.0 / np.tan(beta), 2 * np.pi * freqs], axis=1)
    sol, *_ = np.linalg.lstsq(m, np.array(yim), rcond=None)
    return 1.0 / sol[0]


def _eps_z0(geometry_fn, plane_cover, lvl, f0=2.0e9):
    """eps_eff (L/2L eigen-gamma, port-model-free) + Z0 (M3.2
    admittance fit) of a bridged microstrip twin."""
    g1 = geometry_fn(16.0)
    g2 = geometry_fn(32.0)
    m1 = board_to_mom_ml(g1, dx_mm=0.3, plane_cover=plane_cover)
    m2 = board_to_mom_ml(g2, dx_mm=0.3, plane_cover=plane_cover)
    ports = (('x0', lvl), ('xa', lvl))
    s1 = s_from_y(two_port_y(m1.rz, f0, ports=ports))
    s2 = s_from_y(two_port_y(m2.rz, f0, ports=ports))
    gam = gamma_from_l2l(s1, s2, 16.0e-3)
    eps = (gam.imag * C0 / (2 * np.pi * f0)) ** 2
    freqs = np.array([1.4e9, 2.0e9, 2.6e9])
    beta = 2 * np.pi * freqs / C0 * np.sqrt(eps) * 16.0e-3
    z0 = _z0_fit_ml(m1.rz, freqs, 16.0e-3, beta, lvl)
    return eps, z0


# ---------------- M3.4b: outer routing / mirrored sandwich -------

def _mirrored_geometry(a_mm=16.0, b_mm=8.4):
    """Plane on TOP (In1.Cu), signal strip on the BOTTOM (B.Cu):
    the outer-routing case that must be z-mirrored."""
    st = Stackup(layers=(
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34),
    ))
    return BoardGeometry(
        source="synthetic://m34-flip", stackup=st,
        outline=rect(0, 0, a_mm, b_mm),
        copper=(
            CopperLayerGeometry("In1.Cu",
                                (rect(0, 0, a_mm, b_mm),),
                                net="GND"),
            CopperLayerGeometry("B.Cu",
                                (rect(0, 3.6, a_mm, 4.8),),
                                net="SIG"),
        ), nets=("SIG", "GND"))


def test_gate_flip_identity_and_hammerstad():
    """Gate (2a+2b): the mirrored fixture maps flipped and is
    BIT-IDENTICAL to its upright twin; its eps_eff sits within 2%
    of Hammerstad (boxed-microstrip tolerance, M3.2 anchor)."""
    mf = board_to_mom_ml(_mirrored_geometry(), dx_mm=0.3)
    mu = board_to_mom_ml(_microstrip_geometry(), dx_mm=0.3)
    assert mf.meta["flipped"] and not mu.meta["flipped"]
    assert mf.meta["mode"] == "sandwich"
    assert mf.meta["floor"] == "In1.Cu"
    assert mf.meta["stack"] == mu.meta["stack"]
    assert np.array_equal(mf.rz.rz[0].mask, mu.rz.rz[0].mask)
    f = 2.0e9
    sf = s_from_y(two_port_y(mf.rz, f, ports=(('x0', 0),
                                              ('xa', 0))))
    su = s_from_y(two_port_y(mu.rz, f, ports=(('x0', 0),
                                              ('xa', 0))))
    assert np.max(np.abs(sf - su)) == 0.0
    # eps_eff of the flipped bridge vs Hammerstad (open microstrip;
    # the box perturbs it slightly - 2% gate per M3.2)
    from pyff.analytic import microstrip_eps_eff
    def geo(a_mm):
        return _mirrored_geometry(a_mm=a_mm)
    eps_f, _ = _eps_z0(geo, 0.80, 0)
    eps_ref = microstrip_eps_eff(1.2 / 1.0, 2.2)
    assert abs(eps_f / eps_ref - 1) < 0.02, (eps_f, eps_ref)


def test_gate_b_pour_metal_vs_idealized_floor():
    """Gate (b): the SAME dense pour modeled as a metal level
    (wall-attach grounded, air standoff below) vs idealized as the
    box floor: eps_eff and Z0 within 1%."""
    def geo(a_mm):
        return _microstrip_geometry(a_mm=a_mm)
    eps_i, z0_i = _eps_z0(geo, 0.80, 0)      # sandwich: pour=floor
    eps_p, z0_p = _eps_z0(geo, 1.01, 1)      # pour-as-metal level
    assert abs(eps_p / eps_i - 1) < 0.01, (eps_i, eps_p)
    assert abs(z0_p / z0_i - 1) < 0.01, (z0_i, z0_p)
    # sanity: the idealized twin sits where boxed microstrip should
    assert 1.5 < eps_i < 2.2
    assert 30.0 < z0_i < 120.0
