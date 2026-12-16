# SPDX-License-Identifier: Apache-2.0
"""mom.correlate - measured-vs-predicted S-parameter comparison.

Every case uses SYNTHETIC data with a known answer (an analytic
lossy line, perturbed on purpose). No measurement exists yet; these
pin the arithmetic so that the first real VNA file is an overlay,
not a debugging session."""
import json

import numpy as np
import pytest

from mom import correlate as mc
from mom.touchstone import read_touchstone, write_touchstone


def line_s(f, z0=52.0, er=3.0, length_mm=30.0, loss=0.02):
    """S (nf, 2, 2), 50 ohm, of a lossy line: alpha ~ sqrt(f)."""
    out = np.empty((len(f), 2, 2), complex)
    for q, fq in enumerate(f):
        beta = 2 * np.pi * fq * np.sqrt(er) / 299792458.0
        gl = (loss * np.sqrt(fq / 1e9) + 1j * beta) * length_mm * 1e-3
        a, b = np.cosh(gl), z0 * np.sinh(gl)
        c, d = np.sinh(gl) / z0, np.cosh(gl)
        den = a + b / 50.0 + c * 50.0 + d
        out[q] = [[(a + b / 50.0 - c * 50.0 - d) / den, 2 / den],
                  [2 / den, (-a + b / 50.0 - c * 50.0 + d) / den]]
    return out


def write(path, f, s):
    write_touchstone(path, f, list(s))
    return path


def write_vna_style(path, f, s, z0=50.0):
    """GHz / MA / wrapped lines, as an instrument would export."""
    lines = ["! synthetic VNA export", f"# GHz S MA R {z0:g}"]
    for fq, m in zip(f, s):
        o = (m[0, 0], m[1, 0], m[0, 1], m[1, 1])
        vals = [f"{abs(v):.10f} {np.degrees(np.angle(v)):.8f}"
                for v in o]
        lines.append(f"{fq / 1e9:.9f} {vals[0]} {vals[1]}")
        lines.append(f"    {vals[2]} {vals[3]}")
    path.write_text("\n".join(lines) + "\n")
    return path


F = np.linspace(0.5e9, 10e9, 191)


def test_identical_files_agree_exactly(tmp_path):
    m = write(tmp_path / "m.s2p", F, line_s(F))
    p = write(tmp_path / "p.s2p", F, line_s(F))
    rep, arr = mc.correlate(m, p)
    assert rep["ds"]["max"] < 1e-12
    assert rep["n_compared"] == len(F)
    assert rep["measured"]["passive"] and rep["predicted"]["passive"]
    assert rep["measured"]["reciprocal"]
    assert rep["warnings"] == []
    assert rep["delay_offset_ps"] == {"S12": 0.0, "S21": 0.0}


def test_known_offset_is_reported_per_entry(tmp_path):
    sp = line_s(F)
    sm = sp.copy()
    sm[:, 1, 0] += 0.03 * np.exp(0.7j)      # S21 only
    rep, _ = mc.correlate(write(tmp_path / "m.s2p", F, sm),
                          write(tmp_path / "p.s2p", F, sp))
    per = rep["per_entry"]
    assert per["S21"]["p95"] == pytest.approx(0.03, abs=1e-8)
    assert per["S21"]["max"] == pytest.approx(0.03, abs=1e-8)
    assert per["S11"]["max"] < 1e-8 and per["S12"]["max"] < 1e-8
    assert rep["ds"]["max"] == pytest.approx(0.03, abs=1e-8)
    assert rep["ds"]["entry_at_max"] == "S21"
    # 1 of 4 entries is off: the overall p95 sits on that entry
    assert rep["ds"]["p95"] == pytest.approx(0.03, abs=1e-8)
    assert rep["ds"]["p50"] < 1e-8


def test_db_error_and_floor(tmp_path):
    sp = line_s(F)
    sm = sp.copy()
    sm[:, 1, 0] *= 10 ** (-0.5 / 20)        # S21 0.5 dB low
    sm[:, 0, 0] = 1e-4                      # S11 at -80 dB
    rep, _ = mc.correlate(write(tmp_path / "m.s2p", F, sm),
                          write(tmp_path / "p.s2p", F, sp))
    assert rep["per_entry"]["S21"]["db_p95"] == pytest.approx(
        0.5, abs=1e-6)
    assert rep["per_entry"]["S11"]["db_p95"] is None


def test_units_format_and_grid_differences(tmp_path):
    """Measured: GHz / MA / wrapped, 381 points. Predicted: Hz / RI,
    41 points over a wider band. Same network -> small |dS|."""
    fm = np.linspace(1e9, 9e9, 381)
    fp = np.linspace(0.5e9, 10e9, 41)
    m = write_vna_style(tmp_path / "meas.s2p", fm, line_s(fm))
    p = write(tmp_path / "pred.s2p", fp, line_s(fp))
    rep, arr = mc.correlate(m, p)
    assert rep["band_ghz"] == [1.0, 9.0]
    assert rep["n_compared"] == 381
    assert rep["ds"]["p95"] < 2e-3          # interpolation only
    assert rep["warnings"] == []
    # magnitude/phase interpolation beats real/imag on the same grid
    chord = np.empty_like(arr["sm"])
    sp = line_s(fp)
    for i in range(2):
        for j in range(2):
            chord[:, i, j] = (np.interp(fm, fp, sp[:, i, j].real)
                              + 1j * np.interp(fm, fp, sp[:, i, j].imag))
    assert np.percentile(np.abs(arr["sm"] - chord), 95) \
        > 3 * rep["ds"]["p95"]


def test_reference_impedance_is_renormalized(tmp_path):
    from mom.mixedmode import s_renorm
    s50 = line_s(F)
    s75 = np.array([s_renorm(m, 50.0, 75.0) for m in s50])
    m = write_vna_style(tmp_path / "meas.s2p", F, s75, z0=75.0)
    p = write(tmp_path / "pred.s2p", F, s50)
    rep, _ = mc.correlate(m, p)
    assert rep["measured"]["z0"] == 75.0
    assert rep["ds"]["max"] < 1e-7


def test_delay_offset_of_a_longer_line(tmp_path):
    """2% more electrical length = 2% of the 173 ps delay."""
    m = write(tmp_path / "m.s2p", F, line_s(F, z0=50.0,
                                             length_mm=30.6))
    p = write(tmp_path / "p.s2p", F, line_s(F, z0=50.0))
    rep, _ = mc.correlate(m, p)
    expect = 0.6e-3 * np.sqrt(3.0) / 299792458.0 * 1e12   # 3.47 ps
    assert rep["delay_offset_ps"]["S21"] == pytest.approx(
        expect, rel=0.02)
    assert rep["delay_offset_ps"]["S12"] == pytest.approx(
        expect, rel=0.02)


def test_band_restriction_and_no_overlap(tmp_path):
    m = write(tmp_path / "m.s2p", F, line_s(F))
    p = write(tmp_path / "p.s2p", F, line_s(F))
    rep, _ = mc.correlate(m, p, band_ghz=(2.0, 4.0))
    assert rep["band_ghz"][0] >= 2.0 and rep["band_ghz"][1] <= 4.0
    assert 0 < rep["n_compared"] < len(F)
    hi = np.linspace(20e9, 30e9, 11)
    q = write(tmp_path / "q.s2p", hi, line_s(hi))
    with pytest.raises(mc.CorrelateError, match="no common band"):
        mc.correlate(m, q)
    with pytest.raises(mc.CorrelateError, match="no common band"):
        mc.correlate(m, p, band_ghz=(40.0, 50.0))


def test_port_count_mismatch(tmp_path):
    m = write(tmp_path / "m.s2p", F, line_s(F))
    s1 = line_s(F)[:, :1, :1]
    p = write(tmp_path / "p.s1p", F, s1)
    with pytest.raises(mc.CorrelateError, match="port counts differ"):
        mc.correlate(m, p)


def asym_s(f):
    """A line with a different impedance step at each end, so the
    two ports are distinguishable."""
    s = line_s(f, z0=65.0)
    s[:, 0, 0] *= 0.5
    return s


def test_swapped_ports_hint_and_map(tmp_path):
    sp = asym_s(F)
    sm = sp[:, ::-1, ::-1]
    m = write(tmp_path / "m.s2p", F, sm)
    p = write(tmp_path / "p.s2p", F, sp)
    rep, _ = mc.correlate(m, p)
    assert rep["ds"]["p95"] > 0.05
    assert any("--map 2,1" in w for w in rep["warnings"])
    rep2, _ = mc.correlate(m, p, port_map=[2, 1])
    assert rep2["ds"]["max"] < 1e-8
    assert rep2["port_map"] == [2, 1]
    with pytest.raises(mc.CorrelateError, match="permutation"):
        mc.correlate(m, p, port_map=[1, 1])


def test_passivity_is_checked_on_both_files(tmp_path):
    sp = line_s(F)
    m = write(tmp_path / "m.s2p", F, 1.06 * sp)
    p = write(tmp_path / "p.s2p", F, sp)
    rep, _ = mc.correlate(m, p)
    assert not rep["measured"]["passive"]
    assert rep["predicted"]["passive"]
    assert any(w.startswith("measured data is not passive")
               for w in rep["warnings"])
    rep, _ = mc.correlate(p, m)
    assert not rep["predicted"]["passive"]
    assert any(w.startswith("predicted data is not passive")
               for w in rep["warnings"])


def test_non_reciprocal_data_is_flagged(tmp_path):
    sp = line_s(F)
    sm = sp.copy()
    sm[:, 0, 1] *= 0.9
    rep, _ = mc.correlate(write(tmp_path / "m.s2p", F, sm),
                          write(tmp_path / "p.s2p", F, sp))
    assert not rep["measured"]["reciprocal"]
    assert any("not reciprocal" in w for w in rep["warnings"])


def test_sparse_prediction_is_called_out(tmp_path):
    """30 mm line to 10 GHz is 590 degrees of S21. Three points put
    300 degrees between samples: the phase aliases and |dS| is large
    for a network that is IDENTICAL - the tool must say the sweep is
    the problem. (An aliased sweep looks smooth from the inside, so
    the turn is read off the dense measured data.) Five points, 150
    degrees apart, still interpolate but are past the 90-degree line
    and are warned about too."""
    m = write(tmp_path / "m.s2p", F, line_s(F))
    fp = np.linspace(0.5e9, 10e9, 3)
    rep, _ = mc.correlate(m, write(tmp_path / "p3.s2p", fp,
                                   line_s(fp)))
    assert any("too sparse" in w for w in rep["warnings"])
    assert rep["ds"]["p95"] > 0.5
    fp = np.linspace(0.5e9, 10e9, 5)
    rep, _ = mc.correlate(m, write(tmp_path / "p5.s2p", fp,
                                   line_s(fp)))
    assert any("too sparse" in w for w in rep["warnings"])
    fp = np.linspace(0.5e9, 10e9, 21)
    rep, _ = mc.correlate(m, write(tmp_path / "p21.s2p", fp,
                                   line_s(fp)))
    assert rep["warnings"] == [] and rep["ds"]["p95"] < 0.01


def test_cli_writes_report_and_gates(tmp_path, capsys):
    sp = line_s(F)
    sm = sp + 0.02
    m = write(tmp_path / "coupon.s2p", F, sm)
    p = write(tmp_path / "pred.s2p", F, sp)
    out = tmp_path / "o"
    assert mc.main([str(m), str(p), "--out", str(out), "--no-plot",
                    "--p95-max", "0.05"]) == 0
    rep = json.loads((out / "coupon.correlate.json").read_text())
    assert rep["gate"] == {"p95_max": 0.05, "pass": True}
    assert rep["ds"]["p95"] == pytest.approx(0.02, abs=1e-8)
    assert "plot" not in rep
    text = capsys.readouterr().out
    assert "gate: p95 0.0200 <= 0.05 -> PASS" in text
    assert mc.main([str(m), str(p), "--out", str(out), "--no-plot",
                    "--p95-max", "0.01", "--name", "tight"]) == 1
    assert json.loads((out / "tight.correlate.json").read_text())[
        "gate"]["pass"] is False
    assert "FAIL" in capsys.readouterr().out


def test_cli_exit_2_when_not_comparable(tmp_path, capsys):
    m = write(tmp_path / "m.s2p", F, line_s(F))
    p = write(tmp_path / "p.s1p", F, line_s(F)[:, :1, :1])
    assert mc.main([str(m), str(p), "--no-plot"]) == 2
    assert "port counts differ" in capsys.readouterr().out
    assert mc.main([str(m), str(tmp_path / "missing.s2p"),
                    "--no-plot"]) == 2
    assert mc.main([str(m), str(m), "--map", "a,b", "--no-plot"]) == 2
    assert not list(tmp_path.glob("*.correlate.json"))


def test_overlay_plot_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    sp = line_s(F)
    m = write(tmp_path / "coupon.s2p", F, sp + 0.01)
    p = write(tmp_path / "pred.s2p", F, sp)
    assert mc.main([str(m), str(p)]) == 0
    png = tmp_path / "coupon_overlay.png"
    assert png.stat().st_size > 20_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    rep = json.loads((tmp_path / "coupon.correlate.json").read_text())
    assert rep["plot"] == str(png)


def test_four_port_data(tmp_path):
    """Two uncoupled lines as a 4-port (ports 1-2 and 3-4)."""
    pytest.importorskip("matplotlib")
    s2 = line_s(F)
    s4 = np.zeros((len(F), 4, 4), complex)
    s4[:, :2, :2] = s2
    s4[:, 2:, 2:] = line_s(F, z0=45.0)
    sm = s4.copy()
    sm[:, 3, 2] += 0.04
    m = write(tmp_path / "m.s4p", F, sm)
    p = write(tmp_path / "p.s4p", F, s4)
    assert mc.main([str(m), str(p)]) == 0
    rep = json.loads((tmp_path / "m.correlate.json").read_text())
    assert rep["n_ports"] == 4 and len(rep["per_entry"]) == 16
    assert rep["ds"]["entry_at_max"] == "S43"
    assert rep["per_entry"]["S43"]["max"] == pytest.approx(0.04,
                                                           abs=1e-8)
    assert sorted(rep["delay_offset_ps"]) == ["S12", "S21", "S34",
                                              "S43"]
    f, s = read_touchstone(p)
    assert s.shape == (len(F), 4, 4)
