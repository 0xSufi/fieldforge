# SPDX-License-Identifier: Apache-2.0
"""P1.2 GPU ports + DFT gates (ff-p12-ports lane).

END-FED topology: the trace terminates AT the port columns, the real-board
pattern. Mid-line-fed ports in open (CPML) domains launch a strip+ground
common mode and are NOT used (root-caused in COORDINATION.md; so were the
feed-column contact gap and the primal-vs-dual Ampere leg weights).

Gates, solved entirely by ffdtd on the GPU:
  microstrip + stripline -> S-matrix -> line Z0 via the uniform-line
  inversion  Z0^2 = R^2 ((1+S11)^2 - S21^2) / ((1-S11)^2 - S21^2)
  within 2% of the analytic references (Hammerstad-Jensen / Cohn), plus
  passivity (lossless power sum ~ 1), reciprocity, and passive-port
  incident-wave consistency.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

CORE = Path(__file__).parent.parent / "core"
BUILD = CORE / "build"
NM = 1_000_000

_prebuilt = (CORE / "build" / "libffdtd.so").exists()
needs_cuda = pytest.mark.skipif(
    (shutil.which("nvcc") is None or shutil.which("cmake") is None)
    and not _prebuilt,
    reason="needs nvcc + cmake (or a prebuilt libffdtd.so)",
)


@pytest.fixture(scope="module")
def built():
    if shutil.which("cmake") is None:
        return True                     # prebuilt (guard checked)
    subprocess.run(["cmake", "--build", str(CORE / "build"), "-j"],
                   check=True, capture_output=True, text=True)
    return True


def _rect(x0, y0, x1, y1):
    from pyff.model import Polygon
    return Polygon(outline=(
        (int(x0 * NM), int(y0 * NM)), (int(x1 * NM), int(y0 * NM)),
        (int(x1 * NM), int(y1 * NM)), (int(x0 * NM), int(y1 * NM))))


def endfed_microstrip(w=3.0, h=1.6, er=4.3, L=14.0, fmax_hz=6e9, tand=0.0):
    """w/h=1.875 microstrip, trace ends at the ports; 7 mm CPML margin."""
    from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort
    from pyff.mesh import GridBuilder, GridSpec, smooth_mesh_lines
    from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                            Stackup, StackupLayer)

    t_cu, W = 0.035, L / 2 + 7
    stack = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, int(h * NM),
                     epsilon_r=er, loss_tangent=tand, material="gate"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(t_cu * NM),
                     kicad_layer=34)))
    g = BoardGeometry(
        source="gate://msl-endfed", stackup=stack,
        copper=(CopperLayerGeometry("F.Cu",
                                    (_rect(-L / 2, -w / 2, L / 2, w / 2),),
                                    net="SIG"),
                CopperLayerGeometry("B.Cu", (_rect(-W, -10, W, 10),),
                                    net="GND")),
        nets=("SIG", "GND"))
    z_s, z_g = t_cu, t_cu + h
    gb = GridBuilder(GridSpec(metal_res=w / 10, max_res=1.0))
    gb.add_polygon([(-L / 2, -w / 2), (L / 2, -w / 2),
                    (L / 2, w / 2), (-L / 2, w / 2)])
    gb.add_fixed(0, -W, W)
    gb.add_fixed(1, -10, 10)
    for z in (z_s, z_s + 0.1, z_g, z_s - 5.0, z_g + 5.0):
        gb.add_fixed(2, z)
    lx = list(gb.bake_axis(0))
    ly = list(gb.bake_axis(1))
    zl = smooth_mesh_lines([z_s, z_s + 0.1, z_g], max_res=h / 12)
    lz = list(smooth_mesh_lines(list(zl) + [z_s - 5.0, z_g + 5.0],
                                max_res=1.0))
    ports = [GpuPort(1, -L / 2, 0.0, z_s, z_g, direction="+x", width_mm=w),
             GpuPort(2, L / 2, 0.0, z_s, z_g, direction="-x", width_mm=w)]
    return FfdtdBoardSolver(g, lx, ly, lz, ports, fmax_hz=fmax_hz)


def endfed_stripline(w=0.6, gap=0.6, er=4.3, L=20.0, fmax_hz=6e9):
    """Symmetric stripline, 5 um strip so Cohn's t=0 solution applies.

    The sheets are node planes at t, gap + t and 2 gap + t: gap on both
    sides of the strip. (Written when a copper cell was PEC through its
    height, hence the 5 um layers; it holds either way.) Returns
    (solver, w_over_b, t_over_b).

    The port drives the strip against ONE plane, so the planes are tied
    by a via fence (else it also launches a wave between them, which
    leaves through the open sides), and the absorber sits outside the
    mesh. Neither mattered while the absorber reflected everything
    (fixed 2026-12, validation/reports/p42_fdtd_open.json).
    """
    from pyff.ffdtd_solver import FfdtdBoardSolver, GpuPort
    from pyff.mesh import (GridBuilder, GridSpec, open_boundary_lines,
                           smooth_mesh_lines)
    from pyff.model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                            Stackup, StackupLayer, Via)

    t = 0.005
    W = L / 2 + 6
    stack = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(t * NM), kicad_layer=0),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, int(gap * NM),
                     epsilon_r=er, loss_tangent=0.0, material="c1"),
        StackupLayer("In1.Cu", LayerRole.COPPER, int(t * NM), kicad_layer=1),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE,
                     int((gap - t) * NM), epsilon_r=er, loss_tangent=0.0,
                     material="c2"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(t * NM), kicad_layer=34)))
    g = BoardGeometry(
        source="gate://stripline-endfed", stackup=stack,
        copper=(CopperLayerGeometry("F.Cu", (_rect(-W, -4, W, 4),),
                                    net="GND"),
                CopperLayerGeometry("In1.Cu",
                                    (_rect(-L / 2, -w / 2, L / 2, w / 2),),
                                    net="SIG"),
                CopperLayerGeometry("B.Cu", (_rect(-W, -4, W, 4),),
                                    net="GND")),
        vias=tuple(Via(int(x * NM), int(y * NM), int(0.5 * NM),
                       int(0.8 * NM), "F.Cu", "B.Cu", net="GND")
                   for y in (-3.0, 3.0)
                   for x in np.arange(-W + 1.0, W - 0.5, 1.0)),
        nets=("SIG", "GND"))
    # sheet z's (probed convention: core-facing face, cell extends +z)
    z_plane_lo = stack.copper_sheet_z_nm("F.Cu") / NM       # t
    z_strip = stack.copper_sheet_z_nm("In1.Cu") / NM        # gap + t
    z_plane_hi = stack.copper_sheet_z_nm("B.Cu") / NM       # 2 gap + t
    b = z_plane_hi - (z_plane_lo + t)   # clear span between painted faces
    gb = GridBuilder(GridSpec(metal_res=w / 10, max_res=0.5))
    gb.add_polygon([(-L / 2, -w / 2), (L / 2, -w / 2),
                    (L / 2, w / 2), (-L / 2, w / 2)])
    gb.add_fixed(0, -W, W)
    gb.add_fixed(1, -4, 4)
    zl = smooth_mesh_lines(
        [z_plane_lo, z_plane_lo + t, z_strip, z_strip + t,
         z_plane_hi, z_plane_hi + t], max_res=gap / 8)
    lz = list(smooth_mesh_lines(list(zl) + [z_plane_lo - 0.4,
                                            z_plane_hi + t + 0.4],
                                max_res=0.2))
    ports = [GpuPort(1, -L / 2, 0.0, z_strip, z_plane_hi, direction="+x",
                     width_mm=w),
             GpuPort(2, L / 2, 0.0, z_strip, z_plane_hi, direction="-x",
                     width_mm=w)]
    lines = [open_boundary_lines(a, 0.0, 10)
             for a in (gb.bake_axis(0), gb.bake_axis(1), lz)]
    solver = FfdtdBoardSolver(g, *lines, ports, fmax_hz=fmax_hz)
    return solver, w / b, t / b


def _z0_from_s(freq, s, r=50.0, f_lo=1e9, f_hi=3e9):
    band = (freq >= f_lo) & (freq <= f_hi)
    s11, s21 = s[band, 0, 0], s[band, 1, 0]
    z0sq = r * r * ((1 + s11) ** 2 - s21 ** 2) / ((1 - s11) ** 2 - s21 ** 2)
    z0 = np.sqrt(z0sq)
    z0 = np.where(z0.real < 0, -z0, z0)
    return float(np.median(z0.real))


@pytest.fixture(scope="class")
def msl(built):
    from pyff.ffdtd_solver import s_matrix

    solver = endfed_microstrip()
    results = [solver.solve(excite=1, nsteps=40000),
               solver.solve(excite=2, nsteps=40000)]
    freq, s = s_matrix(results)
    return results, freq, s


@pytest.fixture(scope="class")
def spl(built):
    from pyff.ffdtd_solver import s_matrix

    solver, w_over_b, t_over_b = endfed_stripline()
    # 5 um min cell -> small dt; size the window in physical time
    nsteps = int(3e-9 / solver.t.dt_seconds)
    results = [solver.solve(excite=1, nsteps=nsteps),
               solver.solve(excite=2, nsteps=nsteps)]
    freq, s = s_matrix(results)
    return w_over_b, t_over_b, freq, s


@needs_cuda
class TestGpuPorts:
    def test_passive_port_incident_is_small(self, msl):
        results, freq, _ = msl
        band = (freq >= 1e9) & (freq <= 3e9)
        r = results[0]
        a1 = np.abs(r["ports"][1]["a"][band])
        a2 = np.abs(r["ports"][2]["a"][band])
        assert np.median(a2) < 0.1 * np.median(a1), \
            "passive port sees large incident wave - a/b decomposition broken"

    def test_reciprocity(self, msl):
        _, freq, s = msl
        band = (freq >= 1e9) & (freq <= 3e9)
        d = np.abs(s[band, 1, 0] - s[band, 0, 1])
        assert float(np.median(d)) < 0.05

    def test_power_sum_lossless(self, msl):
        _, freq, s = msl
        band = (freq >= 1e9) & (freq <= 3e9)
        p = np.abs(s[band, 0, 0]) ** 2 + np.abs(s[band, 1, 0]) ** 2
        assert 0.97 < float(np.median(p)) < 1.03, \
            "lossless 2-port power sum off unity - instrument not trustworthy"

    def test_microstrip_z0_at_the_near_planes(self, msl):
        """Within 4 % two cells from the feed: 52.9 ohm for 51.1.

        This read within 2 % while a copper cell was PEC. The first
        0.1 mm of dielectric under the trace then had no vertical field
        (-3.5 % on a 1.6 mm board), which hid what these planes read of
        the feed's near field. Measured clear of the feed the same line
        is 51.65 ohm (test_ffdtd_backend_end_to_end), and its eps_eff
        from two lengths went from 3.57 to 3.34 for a static 3.26
        (validation/reports/p43_port_planes.json)."""
        from pyff.analytic import microstrip_z0

        _, freq, s = msl
        z0_med = _z0_from_s(freq, s)
        ref = microstrip_z0(3.0 / 1.6, 4.3)
        assert z0_med == pytest.approx(ref, rel=0.04), \
            f"GPU microstrip Z0 {z0_med:.2f} vs analytic {ref:.2f}"
        assert z0_med > ref

    def test_transmission_is_sane(self, msl):
        _, freq, s = msl
        band = (freq >= 1e9) & (freq <= 3e9)
        s21_db = 20 * np.log10(np.abs(s[band, 1, 0]) + 1e-15)
        assert float(np.median(s21_db)) > -1.0
        assert float(np.max(s21_db)) < 0.5

    def test_stripline_z0_within_2pct_on_gpu(self, spl):
        from pyff.analytic import stripline_z0_thick

        w_over_b, t_over_b, freq, s = spl
        z0_med = _z0_from_s(freq, s)
        ref = stripline_z0_thick(w_over_b, t_over_b, 4.3)
        assert z0_med == pytest.approx(ref, rel=0.02), \
            f"GPU stripline Z0 {z0_med:.2f} vs Wheeler(t) {ref:.2f} " \
            f"(w/b={w_over_b:.3f}, t/b={t_over_b:.4f})"

    def test_stripline_power_sum_lossless(self, spl):
        _, _, freq, s = spl
        band = (freq >= 1e9) & (freq <= 3e9)
        p = np.abs(s[band, 0, 0]) ** 2 + np.abs(s[band, 1, 0]) ** 2
        assert 0.97 < float(np.median(p)) < 1.03


def _plane_sep_mm(solver, L):
    """Measurement-plane x separation, mirroring the solver's port logic."""
    lx = np.asarray(solver.lx)
    i1 = int(np.argmin(np.abs(lx - (-L / 2))))
    i2 = int(np.argmin(np.abs(lx - (L / 2)))) - 1   # -x port cell shift
    return float(lx[i2 - 2] - lx[i1 + 2])


@pytest.fixture(scope="class")
def loss_pair(built):
    out = []
    for L in (14.0, 40.0):
        solver = endfed_microstrip(L=L, tand=TestDielectricLoss.TAND)
        r = solver.solve(excite=1, nsteps=40000)
        p1, p2 = r["ports"][1], r["ports"][2]
        s21 = p2["b"] / p1["a"]
        out.append((r["freq_hz"], s21, _plane_sep_mm(solver, L),
                    solver.loss_f0_hz))
    return out


@needs_cuda
class TestDielectricLoss:
    """P1.2 item 5, dielectric half: tan(delta) -> kappa -> attenuation.

    Two-length method: alpha = -d|S21|dB / dL cancels port and mismatch
    errors; eps_eff from the same runs' S21 phase difference. Reference is
    the constant-sigma dielectric BOTH engines model (kappa exact at
    f0 = fmax/2, so tand_eff = tand*f0/f and alpha(f) is ~flat), evaluated
    at the measured eps_eff so the gate tests loss physics, not grid
    dispersion. Gate: within 15%.
    """

    TAND = 0.1
    ER = 4.3

    def test_attenuation_within_15pct(self, loss_pair):
        (f, s21_a, sep_a, f0), (_, s21_b, sep_b, _) = loss_pair
        band = (f >= 1e9) & (f <= 3e9)
        dL = sep_b - sep_a
        db_a = 20 * np.log10(np.abs(s21_a[band]))
        db_b = 20 * np.log10(np.abs(s21_b[band]))
        alpha_meas = (db_a - db_b) / dL              # dB/mm, > 0
        dphi = (np.unwrap(np.angle(s21_b)) - np.unwrap(np.angle(s21_a)))[band]
        c0_mm = 2.99792458e11
        beta = -dphi / dL                            # rad/mm
        eps_eff = (beta * c0_mm / (2 * np.pi * f[band])) ** 2
        # constant-sigma reference: alpha = k0(f0)/2 * er(ee-1)/(sqrt(ee)(er-1))
        #   * tand, in dB/mm (freq-flat; ee mildly dispersive)
        k0_f0 = 2 * np.pi * f0 / c0_mm
        er = self.ER
        alpha_ref = 8.686 * (k0_f0 / 2) * er * (eps_eff - 1) \
            / (np.sqrt(eps_eff) * (er - 1)) * self.TAND
        ratio = float(np.median(alpha_meas / alpha_ref))
        assert eps_eff[0] < er, "unphysical eps_eff - phase extraction broken"
        assert ratio == pytest.approx(1.0, abs=0.15), \
            f"alpha_meas/alpha_ref = {ratio:.3f} " \
            f"(median alpha {np.median(alpha_meas):.4f} dB/mm)"
