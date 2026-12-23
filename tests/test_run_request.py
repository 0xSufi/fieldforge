# SPDX-License-Identifier: Apache-2.0
"""pyff.run_request: one API, three backends (quality plan, phase 2).

The end-to-end tests are the product claim in executable form - board
geometry -> RunRequest -> Touchstone + report - once per backend, each in
the tier whose hardware it needs (mom: CPU; ffdtd: CUDA; openems:
openEMS). No KiCad anywhere: the panel hands run() the same BoardGeometry
these tests build by hand."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                        Polygon, PortSpec, Stackup, StackupLayer)
from pyff.run_request import (BACKENDS, RunRequest, available_backends,
                              mom_argv, run, s_quality)

ROOT = Path(__file__).resolve().parent.parent
NM = 1_000_000


def _rect(x0, y0, x1, y1):
    return Polygon(outline=tuple(
        (int(x * NM), int(y * NM))
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))))


def microstrip_board(length=20.0, w=3.0, h=1.6, er=4.3):
    """Lossless ~50 ohm microstrip with a port site at each end - the
    smallest board both FDTD backends can port and solve."""
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=er, loss_tangent=0.0),
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34)))
    return BoardGeometry(
        source="synthetic://msl", stackup=st,
        copper=(CopperLayerGeometry(
                    "F.Cu", (_rect(0, -w / 2, length, w / 2),), net="SIG"),
                CopperLayerGeometry(
                    "B.Cu", (_rect(-6, -9, length + 6, 9),), net="GND")),
        ports=(PortSpec("P1", 0, 0, "F.Cu", "SIG", direction="+x",
                        width_nm=int(w * NM)),
               PortSpec("P2", int(length * NM), 0, "F.Cu", "SIG",
                        direction="-x", width_nm=int(w * NM))),
        nets=("SIG", "GND"))


def _at(result, f_hz):
    return result.s[int(np.argmin(np.abs(result.freq_hz - f_hz)))]


def _check_artifacts(result, n_ports):
    """What every backend owes the caller, whatever it solved with."""
    assert result.touchstone.exists()
    assert result.touchstone.suffix == f".s{n_ports}p"
    assert result.s.shape[1:] == (n_ports, n_ports)
    assert len(result.freq_hz) == result.s.shape[0]
    rep = json.loads(result.report_path.read_text())
    assert rep["backend"] == result.backend
    assert rep["request"]["nets"] and rep["touchstone"]
    for key in ("passivity_sv", "recip", "passive", "reciprocal",
                "band_mode"):
        assert key in rep["quality"], key
    assert rep["warnings"] == result.warnings
    # the warning list must tell the truth about the quality flags
    assert any(w.startswith("not passive:") for w in result.warnings) \
        == (not result.quality["passive"])
    assert any(w.startswith("not reciprocal:") for w in result.warnings) \
        == (not result.quality["reciprocal"])
    return rep


# ---------------------------------------------------------------- unit

def test_request_validation():
    with pytest.raises(ValueError, match="backend"):
        RunRequest(backend="hfss", nets=("A",), f_max_hz=1e9)
    with pytest.raises(ValueError, match="net"):
        RunRequest(backend="mom", nets=(), f_max_hz=1e9)
    with pytest.raises(ValueError, match="f_min_hz"):
        RunRequest(backend="mom", nets=("A",), f_min_hz=2e9, f_max_hz=1e9)
    with pytest.raises(ValueError, match="diff_pair"):
        RunRequest(backend="mom", nets=("A",), f_max_hz=1e9,
                   diff_pair=("A",))
    r = RunRequest(backend="mom", nets=["A", "B"], f_max_hz=1e9,
                   diff_pair=["A", "B"])
    assert r.nets == ("A", "B") and r.diff_pair == ("A", "B")


def test_mom_argv_matches_the_cli_parser(tmp_path):
    """A request maps onto real `python -m mom` flags - parsed by the
    CLI's own parser, so a renamed flag breaks here, not in the field."""
    from mom.cli import build_parser
    req = RunRequest(backend="mom", nets=("P", "N"), f_min_hz=0.5e9,
                     f_max_hz=4e9, name="pair", points=7, gpu="off",
                     diff_pair=("P", "N"),
                     options={"cells_per_w": 4, "thick": True,
                              "loss": "off", "debye": False})
    args = build_parser().parse_args(mom_argv(req, tmp_path))
    assert args.band == "0.5:4" and args.points == 7
    assert args.diff == "P,N" and args.gpu == "off"
    assert args.cells_per_w == 4 and args.thick is True
    assert args.loss == "off" and args.debye is False
    assert args.out == tmp_path and args.name == "pair"
    # no band start -> single point at f_max
    one = RunRequest(backend="mom", nets=("P",), f_max_hz=2e9)
    assert build_parser().parse_args(mom_argv(one, tmp_path)).band == "2:2"


def test_available_backends_reports_all_three():
    av = available_backends()
    assert set(av) == set(BACKENDS)
    assert av["mom"][0] is True
    for ok, reason in av.values():
        assert isinstance(ok, bool) and reason


def test_s_quality_flags():
    thru = np.array([[[0, 1], [1, 0]]], complex)
    q = s_quality(thru)
    assert q["passive"] and q["reciprocal"]
    assert abs(q["passivity_sv"] - 1) < 1e-12 and q["recip"] == 0
    gain = np.array([[[0, 1.2], [1.2, 0]]], complex)
    assert not s_quality(gain)["passive"]
    isolator = np.array([[[0, 0], [0.9, 0]]], complex)
    assert not s_quality(isolator)["reciprocal"]


def test_gpu_probe_reports_a_reason_and_is_cached(monkeypatch):
    """`import cupy` working is not the same as the GPU working (cupy
    built for an older CUDA dies at the first kernel launch). The probe
    returns (ok, reason) either way and never raises."""
    import mom.gpu as mg
    ok, why = mg.gpu_usable()
    assert isinstance(ok, bool) and why
    assert mg.gpu_usable() is mg._USABLE          # cached
    monkeypatch.setattr(mg, "_USABLE", (False, "probe says no"))
    assert available_backends()["mom"] == (
        True, "CPU solve (GPU not usable: probe says no)")


# ---------------------------------------------------------------- mom

@pytest.mark.mom
def test_mom_gpu_auto_falls_back_to_cpu_when_probe_fails(
        tmp_path, monkeypatch, capsys):
    """--gpu auto on a box whose GPU stack is broken must solve on the
    CPU and say why - it used to crash inside the first cupy kernel."""
    sys.path.insert(0, str(ROOT / "validation"))
    import gen_p38_thick_board as tb
    import mom.gpu as mg
    monkeypatch.setattr(mg, "_USABLE", (False, "CUDA_ERROR_TEST"))
    res = run(RunRequest(backend="mom", nets=("SIG",), f_max_hz=2e9,
                         name="cpu", out_dir=tmp_path, gpu="auto",
                         options={"cells_per_w": 4, "grid": 11}),
              tb.thru_geom(12.0), progress=lambda m: None)
    assert res.report["gpu"] is False and res.quality["passive"]
    assert "GPU not usable (CUDA_ERROR_TEST); solving on CPU" \
        in capsys.readouterr().out


@pytest.mark.mom
def test_mom_backend_end_to_end(tmp_path):
    sys.path.insert(0, str(ROOT / "validation"))
    import gen_p38_thick_board as tb
    msgs = []
    res = run(RunRequest(backend="mom", nets=("SIG",), f_min_hz=1e9,
                         f_max_hz=3e9, name="tiny", out_dir=tmp_path,
                         points=4, gpu="off",
                         options={"cells_per_w": 4, "grid": 11}),
              tb.thru_geom(12.0), progress=msgs.append)
    rep = _check_artifacts(res, 2)
    assert res.quality["passive"] and res.quality["reciprocal"]
    assert rep["n_dofs"] > 100
    # the wideband-honesty fields reach the caller
    assert res.quality["band_mode"] in ("fit", "points_fallback")
    assert res.quality["validity"]["dx_ok"] is True
    if res.quality["band_mode"] == "points_fallback":
        assert any("not trusted" in w for w in res.warnings)
        assert len(res.freq_hz) == 4
    else:
        assert len(res.freq_hz) == 11
    assert abs(_at(res, 2e9)[1, 0]) > 0.9       # a matched thru line


@pytest.mark.mom
def test_mom_backend_mixed_mode_and_box_mode_warning(tmp_path):
    pytest.importorskip("scipy")
    sys.path.insert(0, str(ROOT / "validation"))
    import gen_p39_diff as gd
    res = run(RunRequest(backend="mom", nets=("SIGP", "SIGN"),
                         f_max_hz=2e9, name="pair", out_dir=tmp_path,
                         gpu="off", diff_pair=("SIGP", "SIGN"),
                         options={"cells_per_w": 4}),
              gd.coupled_geom(10.0), progress=lambda m: None)
    _check_artifacts(res, 4)
    assert res.quality["band_mode"] == "single"
    mm = res.mixed_mode
    assert mm["labels"] == ["d1", "d2", "c1", "c2"]
    assert mm["touchstone"].name == "pair_mm.s4p"
    assert mm["s"].shape == (1, 4, 4)
    assert res.quality["mm_passivity_sv"] <= 1 + 1e-8
    # a band wide enough to contain the box's own resonances says so
    wide = run(RunRequest(backend="mom", nets=("SIGP", "SIGN"),
                          f_min_hz=1e9, f_max_hz=12e9, name="wide",
                          out_dir=tmp_path / "wide", gpu="off", points=2,
                          options={"cells_per_w": 4, "sweep": "linear"}),
               gd.coupled_geom(10.0), progress=lambda m: None)
    modes = wide.quality["validity"]["box_modes_in_band_ghz"]
    assert modes, "expected shielded-box modes below 12 GHz"
    assert any("box resonances" in w for w in wide.warnings)


# ---------------------------------------------------------------- ffdtd

@pytest.mark.gpu
def test_ffdtd_backend_end_to_end(tmp_path):
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                         name="msl", out_dir=tmp_path),
              microstrip_board(), progress=lambda m: None)
    rep = _check_artifacts(res, 2)
    assert res.touchstone.name == "msl-ffdtd.s2p"
    assert rep["engine"] == "ffdtd" and rep["cells"] > 50_000
    lo, hi = res.quality["valid_band_hz"]
    assert 1.1e9 < lo < 1.3e9 and hi == 6e9
    s = _at(res, 2e9)
    assert abs(s[1, 0]) > 0.93 and abs(s[0, 0]) < 0.12   # ~50 ohm thru
    assert abs(abs(s[1, 0]) - abs(s[0, 1])) < 0.02
    # passive since the absorber absorbs (1.031-1.048 before, 1.0003
    # now - validation/reports/p42_fdtd_open.json)
    assert res.quality["passive"], res.quality["passivity_sv"]
    assert res.quality["ring_down"]["rung_down"]
    assert not any("still ringing" in w for w in res.warnings)
    # measured clear of the feed and referred back: reciprocal (0.013
    # at the old plane - validation/reports/p43_port_planes.json)
    assert res.quality["reciprocal"], res.quality["recip"]
    assert all(p["moved"] for p in res.quality["port_planes"].values())
    assert res.warnings == []
    # the line the two planes of each port see, against Hammerstad-Jensen
    # at the eps_eff they fit (the band is 1.2-6 GHz: 3.44 against a
    # static 3.26). Read against the static Z0 it was 1 % high until the
    # strip edges got their own lines: the edge bias, 4 % low, had hidden
    # the dispersion
    from pyff.analytic import microstrip_z0_dispersed
    for p in res.quality["port_planes"].values():
        assert p["line_z0_ohm"] == pytest.approx(microstrip_z0_dispersed(
            3.0 / 1.6, 4.3, p["line_eps_eff"]), rel=0.02)


def _quarter_turn(g):
    """The board turned 90 degrees: (x, y) -> (-y, x)."""
    from dataclasses import replace

    from pyff.model import Polygon
    turn = {"+x": "+y", "-x": "-y", "+y": "-x", "-y": "+x"}
    return replace(
        g,
        copper=tuple(replace(c, polygons=tuple(
            Polygon(outline=tuple((-y, x) for x, y in q.outline))
            for q in c.polygons)) for c in g.copper),
        ports=tuple(replace(p, x_nm=-p.y_nm, y_nm=p.x_nm,
                            direction=turn[p.direction]) for p in g.ports))


@pytest.mark.gpu
def test_ffdtd_line_along_y_equals_line_along_x(tmp_path):
    """Ports along y had the wrong mesh lines pinned: the same line gave
    S 0.004 off when turned. 3e-5 now."""
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    s = []
    for tag, g in (("x", microstrip_board()),
                   ("y", _quarter_turn(microstrip_board()))):
        res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                             name=tag, out_dir=tmp_path / tag),
                  g, progress=lambda m: None)
        assert res.warnings == []
        s.append(np.asarray(res.s)[np.asarray(res.freq_hz) > 1.2e9])
    assert np.max(np.abs(s[0] - s[1])) < 5e-4


@pytest.mark.gpu
def test_ffdtd_port_on_a_pad_wider_than_its_track(tmp_path):
    """The current loop was as wide as the track; on a pad it missed the
    edges, where the current is: |S21| 0.80 against |S12| 1.20 here,
    0.89 / 1.10 on HackRF marzipan. It spans the conductor now. What is
    left is the feed's near field, and that is warned about."""
    from dataclasses import replace
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    g = microstrip_board()
    pad = CopperLayerGeometry("F.Cu", (_rect(16.0, -1.8, 20.0, 2.6),),
                              net="SIG")
    res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                         name="pad", out_dir=tmp_path),
              replace(g, copper=g.copper + (pad,)), progress=lambda m: None)
    s = _at(res, 2e9)
    assert abs(abs(s[1, 0]) - abs(s[0, 1])) < 0.03
    assert abs(s[1, 0]) > 0.97
    assert any(w.startswith("port(s) 2: no straight line long")
               for w in res.warnings)


@pytest.mark.gpu
def test_ffdtd_says_so_when_a_port_has_no_room(tmp_path):
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                         name="msl", out_dir=tmp_path),
              microstrip_board(length=3.0), progress=lambda m: None)
    assert any(w.startswith("port(s) 1, 2: no straight line long")
               for w in res.warnings)


@pytest.mark.gpu
def test_ffdtd_says_so_when_cut_off_mid_ring(tmp_path):
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    # the whole board, a 32 x 18 mm ground plane: still ringing at 24000
    res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                         name="msl", out_dir=tmp_path, nsteps=24000,
                         margin_mm=None),
              microstrip_board(), progress=lambda m: None)
    rd = res.quality["ring_down"]
    assert rd["source_done"] and not rd["rung_down"]
    assert rd["steps"] == [24000, 24000]
    assert any("still ringing" in w for w in res.warnings)
    # cut out of a larger board, the plane goes on past the cutout and
    # the same run is over by then (bridge3090 pair: strips of plane
    # 3 mm either side of the nets rang for good)
    res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                         name="msl", out_dir=tmp_path, nsteps=24000),
              microstrip_board(), progress=lambda m: None)
    assert res.quality["ring_down"]["rung_down"]
    assert not any("still ringing" in w for w in res.warnings)
    # the pulse itself takes ~22500 steps here
    res = run(RunRequest(backend="ffdtd", nets=("SIG",), f_max_hz=6e9,
                         name="msl", out_dir=tmp_path, nsteps=15000),
              microstrip_board(), progress=lambda m: None)
    assert not res.quality["ring_down"]["source_done"]
    assert any("meaningless" in w for w in res.warnings)


# ---------------------------------------------------------------- openems

@pytest.mark.solver
def test_openems_backend_end_to_end(tmp_path):
    ok, reason = available_backends()["openems"]
    if not ok:
        pytest.skip(reason)
    res = run(RunRequest(backend="openems", nets=("SIG",), f_max_hz=6e9,
                         name="msl", out_dir=tmp_path, quick=True),
              microstrip_board(), progress=lambda m: None)
    rep = _check_artifacts(res, 2)
    assert res.touchstone.name == "msl.s2p"
    assert rep["engine"] == "openems" and len(rep["runs"]) == 2
    z0 = res.quality["port_z0_ohm"]
    assert all(40.0 < z < 62.0 for z in z0.values()), z0
    s = _at(res, 2e9)
    assert abs(s[1, 0]) > 0.93 and abs(s[0, 0]) < 0.12
    assert res.quality["passivity_sv"] < 1.35


def stripline_board(length=20.0, w=0.2, h=0.185714, er=4.5):
    """A stripline on thin layers, as in an 8-layer board: 35 um copper,
    planes h above and below, cut out of a larger board."""
    layers = []
    for q, (name, kl) in enumerate((("In1.Cu", 4), ("In2.Cu", 6),
                                    ("In3.Cu", 8))):
        if q:
            layers.append(StackupLayer(
                f"d{q}", LayerRole.DIELECTRIC_CORE, int(h * NM),
                epsilon_r=er, loss_tangent=0.0))
        layers.append(StackupLayer(name, LayerRole.COPPER, 35_000,
                                   kicad_layer=kl))
    box = (-3.0, -3.5, length + 3.0, 3.5)
    return BoardGeometry(
        source="synthetic://stripline", stackup=Stackup(layers=tuple(layers)),
        copper=(CopperLayerGeometry("In1.Cu", (_rect(*box),), net="GND"),
                CopperLayerGeometry("In3.Cu", (_rect(*box),), net="GND"),
                CopperLayerGeometry(
                    "In2.Cu", (_rect(0, -w / 2, length, w / 2),), net="SIG")),
        ports=tuple(PortSpec(n, int(x * NM), 0, "In2.Cu", "SIG",
                             direction=d, width_nm=int(w * NM),
                             ref_layer="In1.Cu", site_kind="trace_end")
                    for n, x, d in (("P1", 0.0, "+x"), ("P2", length, "-x"))),
        nets=("SIG", "GND"),
        cutout=tuple(int(v * NM) for v in box))


@pytest.mark.gpu
def test_ffdtd_stripline_on_thin_layers(tmp_path):
    """Between two planes in one dielectric a wave travels at
    c / sqrt(er), whatever the mesh - if the copper is the same conductor
    to the electric field as to the magnetic one. As PEC cells it was a
    cell thicker to E: this line read eps_eff 5.1 and 12 % low in
    impedance (validation/reports/p47_sheets.json)."""
    from scipy.special import ellipk

    from pyff.run_board_ffdtd import solve_geometry_ffdtd
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    delay, z0 = {}, []
    for length in (20.0, 30.0):
        out = solve_geometry_ffdtd(stripline_board(length), ["SIG"],
                                   tmp_path, 6e9, "strip",
                                   progress=lambda m: None)
        f, s = out["freq"], out["s"]
        band = (f > 1e9) & (f < 6e9)
        delay[length] = -np.polyfit(
            2 * np.pi * f[band], np.unwrap(np.angle(s[:, 1, 0]))[band], 1)[0]
        z0 += [p["line_z0_ohm"] for p in out["meta"]["port_planes"].values()]
        assert out["meta"]["ring_down"]["rung_down"]
        # each port is fed against both of its planes
        assert sorted(out["meta"]["plane_ties"]) == ["1", "2"]
    eps_eff = ((delay[30.0] - delay[20.0]) * 299.792458e9 / 10.0) ** 2
    assert eps_eff == pytest.approx(4.5, rel=0.02)
    # Cohn, zero thickness, planes b apart sheet to sheet
    b = 2 * 0.185714 + 0.035
    k = 1.0 / np.cosh(np.pi * 0.2 / (2 * b))
    cohn = 30 * np.pi / np.sqrt(4.5) * ellipk(k * k) / ellipk(1 - k * k)
    assert cohn == pytest.approx(47.79, abs=0.05)
    # 46.4 (-3 %) while a line sat on each edge of the strip, which acts a
    # third of a cell wider; 47.9 (+0.3 %) with the edges between lines
    assert all(z == pytest.approx(cohn, rel=0.02) for z in z0), z0


@pytest.mark.gpu
def test_ffdtd_line_probes_read_the_line_the_ports_read(tmp_path):
    """Two passive planes in the middle of a line give its Z0 and
    eps_eff without a port there: for a line whose ports sit past vias,
    as the bridge3090 pair's do on F.Cu."""
    from pyff.run_board_ffdtd import line_probe, solve_geometry_ffdtd
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    g = stripline_board(20.0)
    probe = line_probe(g, 101, 10.0, 0.0, "In2.Cu", "In1.Cu", "+x", 0.2)
    out = solve_geometry_ffdtd(g, ["SIG"], tmp_path, 6e9, "strip",
                               progress=lambda m: None,
                               line_probes=[probe])
    at = out["meta"]["line_probes"]["101"]
    ports = [p["line_z0_ohm"] for p in out["meta"]["port_planes"].values()]
    assert at["line_eps_eff"] == pytest.approx(4.5, rel=0.02)
    # mid-line the cells are 0.5-0.6 mm, by the ports 0.1-0.2
    assert at["line_z0_ohm"] == pytest.approx(np.mean(ports), rel=0.02)
    assert at["line_z0_ohm"] == pytest.approx(47.79, rel=0.03)   # Cohn
    assert "pair_zdiff_ohm" not in at


@pytest.mark.gpu
def test_ffdtd_dielectric_loss_with_and_without_dispersion():
    """A 20 mm stripline in tan(delta) 0.02 loses pi f sqrt(er) tand / c
    per metre whichever way the loss is modeled: a conductivity (exact
    at one frequency) or Debye poles. Until 2026-12-23 the Debye path
    put its poles on top of the static eps and loss, and nothing ran it.
    """
    from dataclasses import replace

    from pyff.board_sim import build_board_simspec, ports_from_geometry
    from pyff.ffdtd_solver import FfdtdBoardSolver, s_matrix
    from pyff.run_board_ffdtd import gpu_ports_from_spec, open_grid
    ok, reason = available_backends()["ffdtd"]
    if not ok:
        pytest.skip(reason)
    g0 = stripline_board(20.0)
    g = replace(g0, stackup=replace(g0.stackup, layers=tuple(
        replace(lay, loss_tangent=0.02) if lay.epsilon_r else lay
        for lay in g0.stackup.layers)))
    bp = ports_from_geometry(g0, nets=["SIG"])
    spec = build_board_simspec(g0, bp, excite_port=1, fmax_hz=6e9,
                               name="loss", refine_nets=["SIG"],
                               pin_edges=False)
    grid, gp = open_grid(spec), gpu_ports_from_spec(spec)
    sv0 = FfdtdBoardSolver(g0, *grid, gp, fmax_hz=6e9)
    ref = [sv0.solve(p.number, 1_000_000, end_db=-60) for p in bp]
    n = max(r["steps"] for r in ref)
    f, s0 = s_matrix(ref)
    band = (f > 2e9) & (f < 5e9)
    want = np.pi * f[band] * np.sqrt(4.5) * 0.02 / 299_792_458 * 0.020
    sv = FfdtdBoardSolver(g, *grid, gp, fmax_hz=6e9)   # conductivity at 3 GHz
    for disp in (False, True):
        f, s = s_matrix([sv.solve(p.number, n, dispersion=disp)
                         for p in bp])
        got = np.log(np.abs(s0[band, 1, 0]) / np.abs(s[band, 1, 0]))
        assert np.mean(got) == pytest.approx(np.mean(want), rel=0.25), \
            (disp, np.mean(got), np.mean(want))
        # wave speed: the poles keep eps near 4.5 in the band
        dphi = np.angle(s[band, 1, 0] / s0[band, 1, 0])
        assert np.max(np.abs(dphi)) < 0.1, (disp, np.max(np.abs(dphi)))
