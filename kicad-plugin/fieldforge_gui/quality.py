# SPDX-License-Identifier: GPL-3.0-or-later
"""Text for the panel's quality readout - no Qt here, so the wording
that tells a user whether to trust a result is unit-testable.

Input is a pyff.run_request.RunResult (duck-typed: .backend, .quality,
.warnings, .freq_hz, .s, .mixed_mode)."""
from __future__ import annotations

from html import escape

BAND_MODE_TEXT = {
    "fit": "rational fit (converged, passive)",
    "points_fallback": "direct point solves - band fit NOT trusted",
    "linear": "direct point solves (linear sweep)",
    "single": "single frequency",
    "broadband": "broadband time-domain run",
}


def quality_lines(result) -> list:
    """[(severity, text)] with severity in 'ok' | 'warn' | 'info'."""
    q = result.quality
    n = int(result.s.shape[1])
    lines = [("info", f"{result.backend}: {n}-port, "
                      f"{len(result.freq_hz)} frequency points")]
    mode = q.get("band_mode")
    if mode:
        sev = "warn" if mode == "points_fallback" else "info"
        lines.append((sev, "band: " + BAND_MODE_TEXT.get(mode, mode)))
    band = q.get("valid_band_hz")
    scope = (f" ({band[0] / 1e9:.2f}-{band[1] / 1e9:.2f} GHz)"
             if band else "")
    lines.append(("ok" if q["passive"] else "warn",
                  f"passivity: max singular value "
                  f"{q['passivity_sv']:.4f}{scope}"))
    if n > 1:
        lines.append(("ok" if q["reciprocal"] else "warn",
                      f"reciprocity: max |S - S^T| {q['recip']:.2e}"
                      f"{scope}"))
    if q.get("mm_passivity_sv") is not None:
        lines.append(("ok" if q["mm_passivity_sv"] <= 1.005 else "warn",
                      f"mixed-mode passivity: "
                      f"{q['mm_passivity_sv']:.4f}"))
    val = q.get("validity") or {}
    if "dx_ok" in val:
        lines.append(("ok" if val["dx_ok"] else "warn",
                      f"grid: dx {val['dx_mm']} mm vs lambda/20 "
                      f"{val['lambda20_mm']} mm"))
    ncw = val.get("cells_across_w")
    if ncw and ncw >= 3.5 and not val.get("raster_w_mm"):
        # the coarse and the fractional cases arrive as warnings
        lines.append(("ok", f"trace width: {ncw:g} cells across the "
                            "narrowest trace (Z0 about "
                            f"+{val['z0_bias_pct_est']:g}% high)"))
    for w in result.warnings:
        lines.append(("warn", w))
    return lines


_COLOR = {"ok": "#1a7f37", "warn": "#b35900", "info": "#444444"}
_MARK = {"ok": "&#10003;", "warn": "&#9888;", "info": "&#8226;"}


def quality_html(result) -> str:
    seen, rows = set(), []
    for sev, text in quality_lines(result):
        if (sev, text) in seen:
            continue
        seen.add((sev, text))
        rows.append(f'<div style="color:{_COLOR[sev]}">{_MARK[sev]} '
                    f"{escape(text)}</div>")
    return "".join(rows)


def trust_verdict(result) -> str:
    """One word for the status line: 'clean' or 'check warnings'."""
    return "check warnings" if any(
        sev == "warn" for sev, _t in quality_lines(result)) else "clean"
