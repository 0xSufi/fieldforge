# SPDX-License-Identifier: Apache-2.0
"""M3.4 gates: pours as modeled metal (bridge v3), outer routing,
cross-layer via mutuals + solver scale."""
import sys
from pathlib import Path

import numpy as np

trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x rename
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

pytestmark = pytest.mark.mom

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


# ---------------- M3.4c: cross-layer via mutuals -----------------

ST3 = Stack(((2.2, 0.4e-3), (4.3, 0.3e-3), (1.0, 0.5e-3)), 1)


def _kr2():
    return (2 * np.pi * np.array([80.0, 220.0, 600.0]) / 0.024) ** 2


def test_gate_c_bvp_cross_layer_reference():
    """Source algebra BEFORE the matrix (the M3.3 rule): the
    chained cross-layer current integral X vs the stacked dense FD
    reference tl_stack_bvp, per mode, layers above AND below."""
    from mom.via import (cross_layer_x, tl_stack_bvp,
                         via_tm_tables)
    f = 3.0e9
    kr2 = _kr2()
    k = via_tm_tables(f, kr2, ST3, 1)
    for lj in (0, 2):
        x = cross_layer_x(k, 1, 'span', lj)
        for q in range(len(kr2)):
            sections = [(k["lay"][i][0][q], k["lay"][i][1][q],
                         k["lay"][i][3]) for i in range(3)]
            z, v, i, bounds = tl_stack_bvp(sections, 1, 0.0, 0.0)
            sel = (z >= bounds[lj]) & (z <= bounds[lj + 1])
            x_ref = trapz(i[sel], z[sel])
            assert abs(x[q] / x_ref - 1) < 1e-6, (lj, q, x[q],
                                                  x_ref)
    # and the same-layer dbl against the stacked reference too:
    # ladder terminations == explicit cascade
    for q in range(len(kr2)):
        sections = [(k["lay"][i][0][q], k["lay"][i][1][q],
                     k["lay"][i][3]) for i in range(3)]
        z, v, i, bounds = tl_stack_bvp(sections, 1, 0.0, 0.0)
        sel = (z >= bounds[1]) & (z <= bounds[2])
        dbl_ref = trapz(i[sel], z[sel])
        assert abs(k["dbl"][q] / dbl_ref - 1) < 1e-6


def test_gate_c2_split_layer_via_identity():
    """Gate (3a): a via DOF split into two stacked sub-DOFs (same
    eps, d/2 + d/2) with the cross mutual included must reproduce
    the unsplit via kernel EXACTLY in series:
    Zaa + Zbb + 2 Zab = Z_unsplit, per mode, <1e-12."""
    from mom.via import EPS0, cross_layer_x, via_tm_tables
    f = 3.0e9
    kr2 = _kr2()
    w = 2 * np.pi * f
    st_u = Stack(((2.2, 0.4e-3), (4.3, 0.4e-3), (1.0, 0.5e-3)), 1)
    st_s = Stack(((2.2, 0.4e-3), (4.3, 0.2e-3), (4.3, 0.2e-3),
                  (1.0, 0.5e-3)), 1)
    ku = via_tm_tables(f, kr2, st_u, 1)
    g_u = np.sqrt(kr2) / (1j * w * EPS0 * 4.3)
    z_u = -g_u * g_u * ku["dbl"] + ku["d"] / (1j * w * EPS0 * 4.3)
    ka = via_tm_tables(f, kr2, st_s, 1)
    kb = via_tm_tables(f, kr2, st_s, 2)
    x_ab = cross_layer_x(ka, 1, 'span', 2)
    x_ba = cross_layer_x(kb, 2, 'span', 1)
    z_a = -g_u * g_u * ka["dbl"] + ka["d"] / (1j * w * EPS0 * 4.3)
    z_b = -g_u * g_u * kb["dbl"] + kb["d"] / (1j * w * EPS0 * 4.3)
    z_ab = -g_u * g_u * x_ab
    z_s = z_a + z_b + 2 * z_ab
    assert np.max(np.abs(z_s / z_u - 1)) < 1e-12
    # gate (3b) reciprocity of the cross kernel itself
    assert np.max(np.abs(x_ab / x_ba - 1)) < 1e-12


def test_gate_c3_cross_reciprocity_mixed():
    """Gate (3b): reciprocity across DIFFERENT eps layers and for
    ground-via sources. G_I(z, z') is symmetric, so the chained
    current integral itself is reciprocal: X(i->j) == X(j->i)
    <1e-12 (the matrix kernel -g_i g_j X is then symmetric by
    construction)."""
    from mom.via import (cross_layer_x, ground_via_tm_tables,
                         via_tm_tables)
    f = 3.0e9
    kr2 = _kr2()
    k1 = via_tm_tables(f, kr2, ST3, 1)
    x12 = cross_layer_x(k1, 1, 'span', 2)
    k2 = via_tm_tables(f, kr2, ST3, 2)
    x21 = cross_layer_x(k2, 2, 'span', 1)
    assert np.max(np.abs(x12 / x21 - 1)) < 1e-12
    kg = ground_via_tm_tables(f, kr2, ST3)
    xg2 = cross_layer_x(kg, 0, 'ground', 2)
    # ground-via source, far (two-interface) cross check vs the
    # stacked dense reference. Only modes the BVP can RESOLVE: the
    # reference carries (h kappa)^2/12 trapz error and a float64
    # solve floor - at kappa (d0+d1) ~ 110 the true coupling
    # (e^-110) sits far below that floor and the 'reference' is
    # noise, while the analytic chain (all decaying factors, no
    # cancellation) stays exact. Modes 0-1 (kappa d <= 40) at 1e-3:
    # the reference's own h^2 floor is ~3e-4 at mode 1 (the 1e-6
    # grade validation is the span-source near-layer gate above).
    from mom.via import tl_stack_bvp
    for q in (0, 1):
        sections = [(kg["lay"][i][0][q], kg["lay"][i][1][q],
                     kg["lay"][i][3]) for i in range(3)]
        z, v, i, bounds = tl_stack_bvp(sections, 0, 0.0, 0.0)
        sel = (z >= bounds[2]) & (z <= bounds[3])
        assert abs(xg2[q] / trapz(i[sel], z[sel]) - 1) < 1e-3
