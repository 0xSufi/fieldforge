# SPDX-License-Identifier: Apache-2.0
"""The product claim, end to end through the REAL panel: a KiCad board
opened headless -> net picked -> backend picked -> Touchstone + report
with a quality block. One run per backend (quality plan, phase 2).

Runs the panel as a subprocess under Qt's offscreen platform with the
`--demo ... --quit-when-done` driver, exactly as a CI box would."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "validation" / "boards" / "coupon_se" / "coupon_se.kicad_pcb"

pytestmark = [
    pytest.mark.kicad,
    pytest.mark.skipif(
        shutil.which("pcbnew") is None or shutil.which("xvfb-run") is None,
        reason="requires KiCad 9.x and Xvfb"),
]


def _run_panel(tmp_path, backend, *extra):
    pytest.importorskip("PyQt6")
    from pyff.run_request import available_backends
    ok, reason = available_backends()[backend]
    if not ok:
        pytest.skip(f"{backend}: {reason}")
    # KiCad drops lock / project-state files next to the board it opens
    board = tmp_path / BOARD.name
    shutil.copy(BOARD, board)
    out = tmp_path / "out"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    cmd = [sys.executable, "-m", "fieldforge_gui.app", "--board", str(board),
           "--demo", "SE", "--backend", backend, "--out", str(out),
           "--quit-when-done", *extra]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                          timeout=900, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    return out, proc.stdout


def _check(out, log, backend):
    ts = list(out.glob("*.s2p"))
    assert len(ts) == 1, sorted(p.name for p in out.iterdir())
    rep = json.loads((out / "fieldforge.report.json").read_text())
    assert rep["backend"] == backend
    q = rep["quality"]
    for key in ("passivity_sv", "recip", "band_mode", "passive"):
        assert key in q
    assert f"starting: backend={backend}" in log
    assert "done: 2-port network" in log
    # the panel states a verdict, and never calls a flagged run clean
    assert "quality: " in log
    if rep["warnings"]:
        assert "quality: check warnings" in log
        for w in rep["warnings"]:
            assert f"WARNING: {w}" in log
    return rep


def test_panel_mom_backend(tmp_path):
    out, log = _run_panel(tmp_path, "mom", "--demo-fmin", "2",
                          "--demo-fmax", "2")
    rep = _check(out, log, "mom")
    assert rep["quality"]["band_mode"] == "single"
    assert rep["quality"]["passive"] and rep["n_dofs"] > 500


def test_panel_ffdtd_backend(tmp_path):
    out, log = _run_panel(tmp_path, "ffdtd", "--demo-fmax", "6")
    rep = _check(out, log, "ffdtd")
    assert rep["engine"] == "ffdtd"
    assert rep["quality"]["passivity_sv"] < 1.2


def test_panel_openems_backend(tmp_path):
    """Recorded finding, not a pass/fail on physics: on this coupon the
    auto-synthesized openEMS ports are NOT calibrated (the original
    run_board reports power-sum 7.2 and a 30 ohm port here too). What is
    gated is that the panel SAYS so instead of plotting it silently."""
    out, log = _run_panel(tmp_path, "openems", "--demo-fmax", "6")
    rep = _check(out, log, "openems")
    assert rep["engine"] == "openems" and len(rep["runs"]) == 2
    if not rep["quality"]["passive"]:
        assert any(w.startswith("not passive:") for w in rep["warnings"])


def test_panel_refuses_unavailable_backend(tmp_path):
    """--backend naming a solver this machine lacks exits 2 with a
    message, it does not silently fall back to another solver."""
    pytest.importorskip("PyQt6")
    board = tmp_path / BOARD.name
    shutil.copy(BOARD, board)
    # hide the GPU: libffdtd loads, finds no CUDA device, reports itself
    # unavailable - the same state as a laptop without an NVIDIA card
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen",
               CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [sys.executable, "-m", "fieldforge_gui.app", "--board", str(board),
         "--demo", "SE", "--backend", "ffdtd", "--quit-when-done"],
        env=env, capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert proc.returncode == 2, proc.stdout[-1500:]
    assert "not available here" in proc.stdout
