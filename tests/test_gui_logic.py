# SPDX-License-Identifier: Apache-2.0
"""The panel's Qt-free logic: what a click turns into (request.py) and
what the user is told about the result (quality.py)."""
from types import SimpleNamespace

import numpy as np
import pytest

from fieldforge_gui.quality import (quality_html, quality_lines,
                                    trust_verdict)
from fieldforge_gui.request import build_request


def _result(backend="mom", n=2, nf=12, warnings=(), **quality):
    q = {"passivity_sv": 0.997, "recip": 1e-11, "passive": True,
         "reciprocal": True, "band_mode": "fit"}
    q.update(quality)
    return SimpleNamespace(
        backend=backend, quality=q, warnings=list(warnings),
        freq_hz=np.linspace(1e9, 3e9, nf),
        s=np.zeros((nf, n, n), complex), mixed_mode=None)


def test_build_request_per_backend():
    r = build_request("mom", ["P", "N"], 0.5, 4.0, "auto (nearest plane)",
                      diff=True)
    assert r.backend == "mom" and r.diff_pair == ("P", "N")
    assert r.f_min_hz == 0.5e9 and r.f_max_hz == 4e9
    assert r.ref_layer is None
    # FDTD backends are broadband: no band start, no mixed-mode
    for be in ("openems", "ffdtd"):
        r = build_request(be, ["P", "N"], 0.5, 4.0, "In2.Cu", diff=True)
        assert r.f_min_hz == 0.0 and r.diff_pair is None
        assert r.ref_layer == "In2.Cu"
    # diff needs exactly two nets
    assert build_request("mom", ["P"], 1, 2, "auto", diff=True) \
        .diff_pair is None
    assert build_request("mom", ["A", "B", "C"], 1, 2, "auto", diff=True) \
        .diff_pair is None
    # interactive openEMS is quick unless strict
    assert build_request("openems", ["P"], 0, 6, "auto", False).quick
    assert not build_request("openems", ["P"], 0, 6, "auto", False,
                             strict=True).quick
    with pytest.raises(ValueError):
        build_request("mom", [], 1, 2, "auto", False)
    with pytest.raises(ValueError):
        build_request("mom", ["P"], 5, 2, "auto", False)


def test_clean_result_reads_clean():
    res = _result()
    assert trust_verdict(res) == "clean"
    sev = {t.split(":")[0]: s for s, t in quality_lines(res)}
    assert sev["passivity"] == "ok" and sev["reciprocity"] == "ok"
    assert "rational fit" in quality_html(res)


def test_untrusted_fit_and_box_modes_are_loud():
    res = _result(
        band_mode="points_fallback",
        validity={"dx_ok": False, "dx_mm": 0.4, "lambda20_mm": 0.3,
                  "box_modes_in_band_ghz": [1.821]},
        warnings=["shielded-box resonances in band (GHz): 1.821 - real "
                  "for this model, not for an open board"])
    assert trust_verdict(res) == "check warnings"
    lines = quality_lines(res)
    assert ("warn", "band: direct point solves - band fit NOT trusted") \
        in lines
    assert any(s == "warn" and t.startswith("grid:") for s, t in lines)
    assert any("box resonances" in t for _s, t in lines)
    html = quality_html(res)
    assert "NOT trusted" in html and "1.821" in html


def test_fdtd_nonpassive_is_flagged_with_its_band():
    res = _result(backend="ffdtd", nf=401, passive=False,
                  passivity_sv=1.0587, reciprocal=False, recip=0.0267,
                  band_mode="broadband", valid_band_hz=[1.2e9, 6e9],
                  warnings=["not passive: largest singular value "
                            "1.0587 > 1"])
    assert trust_verdict(res) == "check warnings"
    text = [t for s, t in quality_lines(res) if s == "warn"]
    assert any("1.0587" in t and "1.20-6.00 GHz" in t for t in text)
    assert any(t.startswith("reciprocity") for t in text)


def test_one_port_has_no_reciprocity_line_and_html_is_escaped():
    res = _result(n=1, warnings=["a < b & c"])
    assert not any(t.startswith("reciprocity")
                   for _s, t in quality_lines(res))
    assert "a &lt; b &amp; c" in quality_html(res)


def test_quality_shows_trace_resolution_when_it_is_fine():
    val = {"dx_mm": 0.11, "lambda20_mm": 1.2, "dx_ok": True,
           "cells_across_w": 4.0, "z0_bias_pct_est": 2.2}
    lines = quality_lines(_result(validity=val))
    assert ("ok", "trace width: 4 cells across the narrowest trace "
                  "(Z0 about +2.2% high)") in lines
    # coarse or fractional widths arrive as run_request warnings, so
    # the readout must not also print a green line for them
    for bad in ({"cells_across_w": 2.2, "z0_bias_pct_est": 3.9,
                 "raster_w_mm": [0.1, 0.15], "w_min_mm": 0.11},
                {"cells_across_w": 2.0, "z0_bias_pct_est": 4.3}):
        lines = quality_lines(_result(validity={**val, **bad}))
        assert not [t for _s, t in lines if t.startswith("trace width")]
    # results cached before the field existed
    lines = quality_lines(_result(validity={"dx_mm": 0.1, "dx_ok": True,
                                            "lambda20_mm": 1.2}))
    assert not [t for _s, t in lines if t.startswith("trace width")]
