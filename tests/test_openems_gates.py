# SPDX-License-Identifier: Apache-2.0
"""P0.4 V0 gates: openEMS-simulated Z0 within 2% of analytic for microstrip
AND stripline (ROADMAP P0 acceptance criteria). Marked `solver`: needs the
openEMS build at ~/opt/openEMS (each case runs in seconds)."""
import shutil
from pathlib import Path

import pytest

from pyff.openems import DEFAULT_OPENEMS_LIB

needs_openems = pytest.mark.skipif(
    not (DEFAULT_OPENEMS_LIB / "libopenEMS.so").exists()
    and shutil.which("openEMS") is None,
    reason="openEMS not installed",
)

GATE_REL_TOL = 0.02
FBAND = (1e9, 3e9)


@needs_openems
@pytest.mark.solver
class TestZ0Gates:
    def test_microstrip_z0_within_2pct(self, tmp_path):
        from pyff.analytic import microstrip_z0
        from pyff.canonical import LineSpec, microstrip_spec
        from pyff.openems import line_z0, run_openems

        spec = microstrip_spec(LineSpec(
            w_mm=3.0, h_mm=1.6, eps_r=4.3, length_mm=40, fmax_hz=6e9,
            metal_cells_per_w=8, lambda_cells=25))
        res = run_openems(spec, tmp_path / "ms", threads=4)
        z0 = line_z0(res, *FBAND)
        ref = microstrip_z0(3.0 / 1.6, 4.3)
        assert z0 == pytest.approx(ref, rel=GATE_REL_TOL), \
            f"microstrip Z0 {z0:.2f} vs analytic {ref:.2f}"

    def test_stripline_z0_within_2pct(self, tmp_path):
        from pyff.analytic import stripline_z0
        from pyff.canonical import LineSpec, stripline_spec
        from pyff.openems import line_z0, run_openems

        spec = stripline_spec(LineSpec(
            w_mm=1.0, h_mm=0.6, eps_r=4.3, length_mm=40, fmax_hz=6e9,
            metal_cells_per_w=8, lambda_cells=25))
        res = run_openems(spec, tmp_path / "sl", threads=4)
        z0 = line_z0(res, *FBAND)
        ref = stripline_z0(1.0 / 1.2, 4.3)
        assert z0 == pytest.approx(ref, rel=GATE_REL_TOL), \
            f"stripline Z0 {z0:.2f} vs analytic {ref:.2f}"

    def test_microstrip_touchstone_out(self, tmp_path):
        """One-port Touchstone written and reloadable; line into PML is
        well matched mid-band (|S11| < -10 dB)."""
        import numpy as np
        import skrf

        from pyff.canonical import LineSpec, microstrip_spec
        from pyff.openems import run_openems
        from pyff.touchstone import write_touchstone

        spec = microstrip_spec(LineSpec(
            w_mm=3.0, h_mm=1.6, eps_r=4.3, length_mm=40, fmax_hz=6e9))
        res = run_openems(spec, tmp_path / "ts", threads=4)
        out = write_touchstone([res], tmp_path / "msl.s1p", name="msl-gate")
        assert out.exists()
        net = skrf.Network(str(out))
        assert net.nports == 1
        f = net.f
        band = (f >= 1e9) & (f <= 3e9)
        s11_db = 20 * np.log10(np.abs(net.s[band, 0, 0]) + 1e-12)
        assert float(np.max(s11_db)) < -10.0
