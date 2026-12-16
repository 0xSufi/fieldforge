# SPDX-License-Identifier: Apache-2.0
"""M3.9 product-loop gates: CLI end-to-end on a synthetic board
(CPU, coarse), Touchstone round-trip, thick-metal bridge
plumbing invariants."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))

import gen_p38_thick_board as tb  # noqa: E402
from mom.board import board_to_mom_ml, solve_iports  # noqa: E402
from mom.cli import main as cli_main  # noqa: E402
from pyff.geomcache import save_geometry_cache  # noqa: E402
from mom.touchstone import (read_touchstone,  # noqa: E402
                            write_touchstone)

pytestmark = pytest.mark.mom


def test_touchstone_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    freqs = np.array([1e9, 2e9, 3e9])
    s = [(rng.standard_normal((3, 3))
          + 1j * rng.standard_normal((3, 3))) * 0.1
         for _ in freqs]
    p = tmp_path / "t.s3p"
    write_touchstone(p, freqs, s, comments=["test"])
    f2, s2 = read_touchstone(p, 3)
    assert np.allclose(f2, freqs)
    assert np.max(np.abs(np.asarray(s) - s2)) < 1e-8


def test_cli_synthetic_board(tmp_path):
    """The REAL user path on a tiny synthetic stripline: geometry
    cache in, .s2p + report out, parsed output passive and
    reciprocal."""
    g = tb.thru_geom(12.0)
    pkl = tmp_path / "tiny.ffgeo.json"
    save_geometry_cache(pkl, {"tiny": g})
    rc = cli_main([str(pkl), "--name", "tiny", "--band", "2:2",
                   "--gpu", "off", "--cells-per-w", "4",
                   "--out", str(tmp_path)])
    assert rc == 0
    _f, s = read_touchstone(tmp_path / "tiny.s2p", 2)
    sv = np.linalg.svd(s[0], compute_uv=False)[0]
    assert sv <= 1 + 1e-8
    assert abs(s[0][0, 1] - s[0][1, 0]) <= 1e-8
    rep = json.loads((tmp_path / "tiny.report.json").read_text())
    assert rep["n_ports"] == 2 and rep["n_dofs"] > 100
    # M3.10 wideband-honesty report surface
    assert rep["band_mode"] == "single"
    assert rep["validity"]["dx_ok"] is True
    assert isinstance(
        rep["validity"]["box_modes_in_band_ghz"], list)


def test_thick_bridge_invariants():
    """thickness_um=None is bit-identical to the kwarg being
    absent; thickness_um=35 changes S and grows the level count
    to 4 (faces + 2 mid-edge sheets) with port barrel ties."""
    g = tb.thru_geom(12.0)
    m_none = board_to_mom_ml(g, cells_per_w=4,
                             thickness_um=None)
    m_abs = board_to_mom_ml(g, cells_per_w=4)
    s_none, _ = solve_iports(m_none, 2e9)
    s_abs, _ = solve_iports(m_abs, 2e9)
    assert np.array_equal(s_none, s_abs)
    m_th = board_to_mom_ml(g, cells_per_w=4, thickness_um=35.0)
    assert len(m_th.rz.rz) == 4
    assert m_th.meta["thickness_um"] == 35.0
    nv = len(m_th.meta["vias"])
    assert nv >= 6 and nv % 3 == 0   # port barrels + stitch grid
    s_th, _ = solve_iports(m_th, 2e9)
    assert np.max(np.abs(s_th - s_none)) > 1e-4
    sv = np.linalg.svd(s_th, compute_uv=False)[0]
    assert sv <= 1 + 1e-8


def test_thick_stackup_pull():
    """thickness_um='stackup' reads the routed layer's copper
    thickness (35 um in the fixture stackup)."""
    g = tb.thru_geom(12.0)
    m = board_to_mom_ml(g, cells_per_w=4,
                        thickness_um="stackup")
    assert m.meta["thickness_um"] == 35.0


def test_level_pick_area():
    """Pad-stack trap (TC1): signal pad crumbs projected onto a
    deep layer shadow the real outer route under the default
    'deepest' pick; level_pick='area' recovers the route."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Stackup, StackupLayer)
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE,
                     int(1.0 * 1_000_000), epsilon_r=4.0),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0,
                     kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int(1.0 * 1_000_000), epsilon_r=4.0),
        StackupLayer("In2.Cu", LayerRole.COPPER, 0,
                     kicad_layer=2),
        StackupLayer("core3", LayerRole.DIELECTRIC_CORE,
                     int(1.0 * 1_000_000), epsilon_r=4.0),
        StackupLayer("B.Cu", LayerRole.COPPER, 0,
                     kicad_layer=34)))
    gnd = tb.rect(0, 0, 30.0, 24.0)
    g = BoardGeometry(
        source="synthetic://padstack-trap", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu",
                                (tb.rect(6, 11, 24, 13),),
                                net="SIG"),      # the real route
            CopperLayerGeometry("In1.Cu", (gnd,), net="GND"),
            CopperLayerGeometry("In2.Cu",
                                (tb.rect(6, 11.5, 7, 12.5),),
                                net="SIG"),      # phantom pad
            CopperLayerGeometry("B.Cu", (gnd,), net="GND")),
        nets=("SIG", "GND"))
    m_deep = board_to_mom_ml(g, cells_per_w=4)
    m_area = board_to_mom_ml(g, cells_per_w=4,
                             level_pick="area")
    assert m_deep.meta["levels"] == ["In2.Cu"]   # the trap
    assert m_area.meta["levels"] == ["F.Cu"]     # the route
    s, _ = solve_iports(m_area, 2e9)
    assert np.max(np.abs(s)) < 1.0 + 1e-6
    assert abs(s[0, 0]) < 0.999                  # not an open


def test_mixedmode_cli(tmp_path):
    """M3.10 item 1: coupled-pair CLI --diff end-to-end on a tiny
    fixture; MM transform properties; single-net path untouched."""
    pytest.importorskip("scipy")     # gen_p39_diff needs it
    import gen_p39_diff as gd
    from mom.mixedmode import s_renorm
    g = gd.coupled_geom(10.0)
    save_geometry_cache(tmp_path / "c.ffgeo.json", {"pair": g})
    rc = cli_main([str(tmp_path / "c.ffgeo.json"), "--name", "pair",
                   "--band", "2:2", "--gpu", "off",
                   "--cells-per-w", "4", "--diff", "SIGP,SIGN",
                   "--out", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "pair.report.json").read_text())
    assert rep["diff"]["mm_labels"] == ["d1", "d2", "c1", "c2"]
    assert rep["diff"]["mm_recip"] < 1e-8
    assert rep["diff"]["mm_passivity_sv"] <= 1 + 1e-8
    f, smm = read_touchstone(tmp_path / "pair_mm.s4p", 4)
    # transform preserves energy; renorm round-trips
    f2, sse = read_touchstone(tmp_path / "pair.s4p", 4)
    assert np.isclose(np.linalg.norm(smm[0]),
                      np.linalg.norm(sse[0]))
    rt = s_renorm(s_renorm(sse[0], 50, 100), 100, 50)
    assert np.max(np.abs(rt - sse[0])) < 1e-10
    # single-net models: every port tagged with the one net, and
    # the solve path never reads the tags (bit-identical gate)
    m = board_to_mom_ml(tb.thru_geom(12.0), cells_per_w=4)
    assert set(m.meta["iport_nets"]) == {"SIG"}
    s1, _ = solve_iports(m, 2e9)
    del m.meta["iport_nets"]
    s2, _ = solve_iports(m, 2e9)
    assert np.array_equal(s1, s2)


def test_plot_smith(tmp_path):
    """Smith renderer: synthetic passive 2-port -> png; two
    files -> one overlay png. Skips where matplotlib is absent
    (rig ff-venv)."""
    pytest.importorskip("matplotlib")
    from mom.plot import plot_touchstone
    f = np.linspace(0.5e9, 4e9, 25)
    ph = np.exp(-2j * np.pi * f / 2e9)
    g = 0.35 * ph
    t = np.sqrt(1 - 0.35 ** 2) * ph ** 2
    s = [np.array([[gi, ti], [ti, gi]])
         for gi, ti in zip(g, t)]
    a = tmp_path / "a.s2p"
    write_touchstone(a, f, s, comments=["plot test"])
    png = plot_touchstone([a])
    assert png == tmp_path / "a.png"
    assert png.stat().st_size > 5000
    b = tmp_path / "b.s2p"
    write_touchstone(b, f, [0.8 * si for si in s],
                     comments=["plot test"])
    cmp_png = plot_touchstone([a, b], labels=["a", "b"])
    assert cmp_png == tmp_path / "a_cmp.png"
    assert cmp_png.stat().st_size > 5000
    from mom.plot import plot_touchstone_sphere
    sph = plot_touchstone_sphere([a])
    assert sph == tmp_path / "a_sphere.png"
    assert sph.stat().st_size > 5000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
