# SPDX-License-Identifier: Apache-2.0
"""P1.1 3D Yee kernel gates.

- float32 agreement vs a NumPy reference implementing the identical update
  ranges (PEC walls on the outer E-node planes)
- pulse time-of-flight at light speed (2% - peak picking on a dispersive
  wavefront; the precise gate is the eigenfrequency one)
- PEC cavity resonances within 0.5% of analytic
- energy conservation in a lossless sealed cavity
- dielectric-filled cavity scales modes by 1/sqrt(eps_r) (materials v0)
"""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cuda

CORE = Path(__file__).parent.parent / "core"
BUILD = CORE / "build"

_prebuilt = (CORE / "build" / "libffdtd.so").exists()
needs_cuda = pytest.mark.skipif(
    (shutil.which("nvcc") is None or shutil.which("cmake") is None)
    and not _prebuilt,
    reason="needs nvcc + cmake (or a prebuilt libffdtd.so)",
)


def _build() -> Path:
    if shutil.which("cmake") is None:
        return BUILD / "libffdtd.so"    # prebuilt (guard checked)
    subprocess.run(["cmake", "-S", str(CORE), "-B", str(BUILD),
                    "-DCMAKE_BUILD_TYPE=Release"], check=True,
                   capture_output=True, text=True)
    subprocess.run(["cmake", "--build", str(BUILD), "-j"], check=True,
                   capture_output=True, text=True)
    return BUILD / "libffdtd.so"


class FF3D:
    """Thin ctypes wrapper over the ff_yee3d C ABI."""

    EX, EY, EZ, HX, HY, HZ = range(6)

    def __init__(self, lib, nx, ny, nz, courant=0.98, periodic=(0, 0, 0)):
        self.lib = lib
        self.nx, self.ny, self.nz = nx, ny, nz
        self.n = nx * ny * nz
        self._dt = courant / np.sqrt(3)
        self.ctx = ctypes.c_void_p()
        rc = lib.ff_yee3d_create(ctypes.byref(self.ctx), nx, ny, nz,
                                 ctypes.c_float(courant), *map(int, periodic))
        assert rc == 0, f"create rc={rc}"

    def set_cpml(self, depths=(12, 12, 12, 12, 12, 12), **kw):
        """Enable CPML on all six faces (depths: xlo,xhi,ylo,yhi,zlo,zhi)."""
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "pyff"))
        from pyff.ffdtd_driver import cpml_tables

        dt = float(self._dt)
        ax = cpml_tables(self.nx, depths[0], depths[1], dt, **kw)
        ay = cpml_tables(self.ny, depths[2], depths[3], dt, **kw)
        az = cpml_tables(self.nz, depths[4], depths[5], dt, **kw)

        def p(a):
            a = np.ascontiguousarray(a, dtype=np.float32)
            self._keep.append(a)
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        self._keep = []
        rc = self.lib.ff_yee3d_set_cpml(
            self.ctx, *map(int, depths),
            p(ax.be), p(ax.ce), p(ax.bh), p(ax.ch),
            p(ay.be), p(ay.ce), p(ay.bh), p(ay.ch),
            p(az.be), p(az.ce), p(az.bh), p(az.ch))
        assert rc == 0, f"set_cpml rc={rc}"

    def set_materials(self, mat, eps_r, kappa=None):
        mat = np.ascontiguousarray(mat, dtype=np.uint8)
        eps = np.ascontiguousarray(eps_r, dtype=np.float32)
        kap = (np.ascontiguousarray(kappa, dtype=np.float32)
               if kappa is not None else None)
        rc = self.lib.ff_yee3d_set_materials(
            self.ctx, mat.ctypes.data_as(ctypes.c_char_p),
            eps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kap.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if kap is not None else None,
            len(eps))
        assert rc == 0

    def step(self, nsteps, src=None):
        if src is None:
            rc = self.lib.ff_yee3d_step(self.ctx, nsteps, -1, -1, -1, -1, None)
        else:
            comp, i, j, k, wave = src
            wave = np.ascontiguousarray(wave, dtype=np.float32)
            assert len(wave) >= nsteps
            rc = self.lib.ff_yee3d_step(
                self.ctx, nsteps, comp, i, j, k,
                wave.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert rc == 0

    def run_probe(self, nsteps, src, probe):
        comp, i, j, k, wave = src
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        pcomp, pi, pj, pk = probe
        out = np.zeros(nsteps, dtype=np.float32)
        rc = self.lib.ff_yee3d_run_probe(
            self.ctx, nsteps, comp, i, j, k,
            wave.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pcomp, pi, pj, pk,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert rc == 0
        return out

    def read(self, comp):
        out = np.zeros(self.n, dtype=np.float32)
        rc = self.lib.ff_yee3d_read(
            self.ctx, comp, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        assert rc == 0
        return out.reshape(self.nz, self.ny, self.nx).transpose(2, 1, 0)

    def energy(self):
        return sum(float(np.sum(self.read(c).astype(np.float64) ** 2))
                   for c in range(6))

    def close(self):
        self.lib.ff_yee3d_destroy(self.ctx)


@pytest.fixture(scope="module")
def lib():
    lib = ctypes.CDLL(str(_build()))
    lib.ff_yee3d_create.restype = ctypes.c_int
    lib.ff_yee3d_step.restype = ctypes.c_int
    lib.ff_yee3d_run_probe.restype = ctypes.c_int
    lib.ff_yee3d_read.restype = ctypes.c_int
    lib.ff_yee3d_set_materials.restype = ctypes.c_int
    lib.ff_yee3d_bench.restype = ctypes.c_double
    lib.ff_cuda_device_count.restype = ctypes.c_int
    if lib.ff_cuda_device_count() < 1:
        pytest.skip("no CUDA device")
    return lib


def numpy_yee(ex, ey, ez, hx, hy, hz, dt, steps):
    """Reference with the kernel's exact update ranges (float32, PEC box)."""
    f32 = np.float32
    dt = f32(dt)
    for _ in range(steps):
        hx[:, :-1, :-1] += dt * ((ey[:, :-1, 1:] - ey[:, :-1, :-1])
                                 - (ez[:, 1:, :-1] - ez[:, :-1, :-1]))
        hy[:-1, :, :-1] += dt * ((ez[1:, :, :-1] - ez[:-1, :, :-1])
                                 - (ex[:-1, :, 1:] - ex[:-1, :, :-1]))
        hz[:-1, :-1, :] += dt * ((ex[:-1, 1:, :] - ex[:-1, :-1, :])
                                 - (ey[1:, :-1, :] - ey[:-1, :-1, :]))
        ex[:-1, 1:-1, 1:-1] += dt * (
            (hz[:-1, 1:-1, 1:-1] - hz[:-1, :-2, 1:-1])
            - (hy[:-1, 1:-1, 1:-1] - hy[:-1, 1:-1, :-2]))
        ey[1:-1, :-1, 1:-1] += dt * (
            (hx[1:-1, :-1, 1:-1] - hx[1:-1, :-1, :-2])
            - (hz[1:-1, :-1, 1:-1] - hz[:-2, :-1, 1:-1]))
        ez[1:-1, 1:-1, :-1] += dt * (
            (hy[1:-1, 1:-1, :-1] - hy[:-2, 1:-1, :-1])
            - (hx[1:-1, 1:-1, :-1] - hx[1:-1, :-2, :-1]))
    return ex, ey, ez, hx, hy, hz


def cavity_modes(a, b, d, kmax=6):
    """Analytic resonances (normalized c=1) of an a x b x d PEC cavity."""
    modes = set()
    for m in range(0, kmax):
        for n in range(0, kmax):
            for p in range(0, kmax):
                if (m > 0) + (n > 0) + (p > 0) >= 2:
                    modes.add(0.5 * np.sqrt((m / a) ** 2 + (n / b) ** 2
                                            + (p / d) ** 2))
    return np.array(sorted(modes))


def gaussian_derivative(steps, t0, sigma):
    t = np.arange(steps)
    return (-(t - t0) / sigma * np.exp(-((t - t0) / sigma) ** 2 / 2)).astype(np.float32)


def spectrum_peaks(sig, dt, fmax):
    n = len(sig)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(n, d=dt)
    mask = freqs <= fmax
    spec, freqs = spec[mask], freqs[mask]
    floor = np.max(spec) * 0.05
    peaks = []
    for i in range(2, len(spec) - 2):
        if spec[i] > floor and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1] \
                and spec[i] > spec[i - 2] and spec[i] > spec[i + 2]:
            # parabolic interpolation for sub-bin accuracy
            y0, y1, y2 = np.log(spec[i - 1: i + 2])
            delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
            peaks.append(freqs[i] + delta * (freqs[1] - freqs[0]))
    return np.array(peaks)


@needs_cuda
class TestYee3D:
    def test_matches_numpy_reference(self, lib):
        nx, ny, nz, steps = 14, 11, 9, 23
        rng = np.random.default_rng(7)
        sim = FF3D(lib, nx, ny, nz, courant=0.9)
        wave = np.zeros(steps, dtype=np.float32)
        wave[0] = 0.0
        # seed the GPU state via a short source burst, mirror on CPU
        src_wave = gaussian_derivative(steps, 8, 3)
        out = sim.run_probe(steps, (FF3D.EZ, nx // 2, ny // 2, nz // 2, src_wave),
                            (FF3D.EZ, nx // 2, ny // 2, nz // 2))
        gpu = {c: sim.read(c) for c in range(6)}
        sim.close()

        dt = 0.9 / np.sqrt(3)
        f = np.float32
        ex, ey, ez = (np.zeros((nx, ny, nz), f) for _ in range(3))
        hx, hy, hz = (np.zeros((nx, ny, nz), f) for _ in range(3))
        for t in range(steps):
            numpy_yee(ex, ey, ez, hx, hy, hz, dt, 1)
            ez[nx // 2, ny // 2, nz // 2] += src_wave[t]
        for name, ref, got in (("ex", ex, gpu[0]), ("ey", ey, gpu[1]),
                               ("ez", ez, gpu[2]), ("hx", hx, gpu[3]),
                               ("hy", hy, gpu[4]), ("hz", hz, gpu[5])):
            assert np.allclose(ref, got, atol=5e-6), \
                f"{name} max diff {np.max(np.abs(ref - got))}"

    def test_pulse_time_of_flight(self, lib):
        n, steps = 121, 130
        sim = FF3D(lib, n, n, n, courant=0.98)
        src = gaussian_derivative(steps, 30, 8)
        c0 = n // 2
        dist = 40
        out = sim.run_probe(steps, (FF3D.EZ, c0, c0, c0, src),
                            (FF3D.EZ, c0 + dist, c0, c0))
        sim.close()
        dt = 0.98 / np.sqrt(3)
        t_peak = int(np.argmax(np.abs(out)))
        v = dist / ((t_peak - 30) * dt)
        assert v == pytest.approx(1.0, rel=0.02), f"speed {v:.4f}c"

    def test_cavity_resonances_within_half_percent(self, lib):
        nx, ny, nz = 41, 35, 29
        a, b, d = nx - 1, ny - 1, nz - 1
        steps = 24000
        sim = FF3D(lib, nx, ny, nz, courant=0.98)
        dt = 0.98 / np.sqrt(3)
        src = gaussian_derivative(steps, 200, 30)
        out = sim.run_probe(steps, (FF3D.EZ, 7, 9, 11, src),
                            (FF3D.EZ, nx - 9, ny - 7, nz - 6))
        sim.close()
        analytic = cavity_modes(a, b, d)
        fmax = 1.2 * analytic[3]
        peaks = spectrum_peaks(out[400:], dt, fmax)
        assert len(peaks) >= 3, f"only {len(peaks)} peaks found"
        for pk in peaks:
            err = np.min(np.abs(analytic - pk)) / pk
            assert err < 0.005, f"peak {pk:.5f} off by {100 * err:.2f}%"

    def test_energy_conservation(self, lib):
        n, steps = 41, 4000
        sim = FF3D(lib, n, n, n, courant=0.98)
        src = gaussian_derivative(600, 200, 40)
        sim.step(600, (FF3D.EZ, n // 2, n // 2, n // 2, src))
        e1 = sim.energy()
        sim.step(steps)
        e2 = sim.energy()
        sim.close()
        # E and H energies are time-staggered, so the instantaneous sum
        # carries a small ripple; the envelope must be flat (no loss/growth)
        assert e2 == pytest.approx(e1, rel=0.02), f"{e1} -> {e2}"

    def test_dielectric_cavity_scaling(self, lib):
        """Uniform eps_r=4 fill halves every resonance (materials v0)."""
        nx = ny = nz = 35
        steps = 24000
        sim = FF3D(lib, nx, ny, nz, courant=0.98)
        mat = np.zeros(nx * ny * nz, dtype=np.uint8)
        sim.set_materials(mat, np.array([4.0], dtype=np.float32))
        dt = 0.98 / np.sqrt(3)
        src = gaussian_derivative(steps, 300, 60)
        out = sim.run_probe(steps, (FF3D.EZ, 6, 8, 9, src),
                            (FF3D.EZ, nx - 8, ny - 6, nz - 7))
        sim.close()
        analytic = cavity_modes(nx - 1, ny - 1, nz - 1) / 2.0  # 1/sqrt(4)
        peaks = spectrum_peaks(out[600:], dt, 1.2 * analytic[3])
        assert len(peaks) >= 2
        for pk in peaks:
            err = np.min(np.abs(analytic - pk)) / pk
            assert err < 0.005, f"peak {pk:.5f} off by {100 * err:.2f}%"

    def test_bench_smoke(self, lib):
        mcps = lib.ff_yee3d_bench(128, 128, 128, 50)
        assert mcps > 50, f"bench returned {mcps} MC/s"
        print(f"\n  [bench smoke] 128^3: {mcps:.0f} MC/s")


def _graded_sim(lib, lx, ly, lz, courant=0.9):
    """Create a graded-grid sim from mesh lines via the pyff driver tables."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent.parent / "pyff"))
    from pyff.ffdtd_driver import grid_tables_from_lines

    t = grid_tables_from_lines(lx, ly, lz, courant=courant)
    sim = FF3D(lib, len(lx), len(ly), len(lz), courant=courant)
    assert lib.ff_yee3d_set_dt(sim.ctx, ctypes.c_float(t.dt_norm)) == 0

    def arr(a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    rc = lib.ff_yee3d_set_graded(
        sim.ctx, arr(t.x.dual), arr(t.y.dual), arr(t.z.dual),
        arr(t.x.primal), arr(t.y.primal), arr(t.z.primal))
    assert rc == 0
    return sim, t


@needs_cuda
class TestCpml:
    """P1.2 CPML gates: boundary reflection vs a 2x-domain reference, and
    total absorption of a sealed pulse."""

    def _probe_run(self, lib, n, depths, steps, src_off, prb_off):
        sim = FF3D(lib, n, n, n, courant=0.9)
        sim.set_cpml(depths)
        c = n // 2
        src = gaussian_derivative(steps, 90, 16)
        out = sim.run_probe(steps, (FF3D.EZ, c + src_off, c, c, src),
                            (FF3D.EZ, c + prb_off, c, c))
        sim.close()
        return np.asarray(out, float)

    def test_reflection_below_minus_60db(self, lib):
        """Probe trace in an 81^3 CPML box vs a 161^3 reference (identical
        source/probe offsets): any difference is boundary reflection."""
        steps = 700
        d = 12
        small = self._probe_run(lib, 81, (d,) * 6, steps, -6, 6)
        big = self._probe_run(lib, 161, (d,) * 6, steps, -6, 6)
        peak = float(np.max(np.abs(big)))
        # direct pulse identical; differences appear once the wave reaches
        # the small box's boundary and returns (~ (40-6)*2 cells / c)
        delta = np.abs(small - big)
        refl = float(np.max(delta)) / peak
        assert refl < 1e-3, f"boundary reflection {20*np.log10(refl):.1f} dB"

    def test_pulse_fully_absorbed(self, lib):
        n, steps = 61, 2500
        sim = FF3D(lib, n, n, n, courant=0.9)
        sim.set_cpml((10,) * 6)
        c = n // 2
        src = gaussian_derivative(140, 70, 12)
        # energy peaks while the pulse is still in flight, right after the
        # source window (before the wavefront reaches the CPML)
        sim.step(140, (FF3D.EZ, c, c, c, src))
        e_peak = sim.energy()
        sim.step(steps)
        e_end = sim.energy()
        sim.close()
        assert e_end < e_peak * 1e-8, \
            f"residual energy {10*np.log10(e_end/e_peak):.1f} dB"

    def test_p11_gates_unaffected(self, lib):
        """A sealed (no-CPML) cavity still conserves energy - the CPML wiring
        must not perturb the plain path."""
        n = 41
        sim = FF3D(lib, n, n, n, courant=0.98)
        src = gaussian_derivative(600, 200, 40)
        sim.step(600, (FF3D.EZ, n // 2, n // 2, n // 2, src))
        e1 = sim.energy()
        sim.step(3000)
        e2 = sim.energy()
        sim.close()
        assert e2 == pytest.approx(e1, rel=0.02)


@needs_cuda
class TestGraded:
    def test_graded_cavity_resonances(self, lib):
        """Cavity meshed with pyff.mesh graded lines (smoothness<=1.5):
        eigenfrequencies must match the PHYSICAL box within 0.5%."""
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "pyff"))
        from pyff.mesh import smooth_mesh_lines

        lx = smooth_mesh_lines([0.0, 0.37, 13.2, 20.0], max_res=1.0)
        ly = smooth_mesh_lines([0.0, 5.05, 16.0], max_res=0.9)
        lz = smooth_mesh_lines([0.0, 1.3, 12.0], max_res=1.1)
        sim, t = _graded_sim(lib, lx, ly, lz)
        a = (lx[-1] - lx[0]) / t.scale_mm
        b = (ly[-1] - ly[0]) / t.scale_mm
        d = (lz[-1] - lz[0]) / t.scale_mm

        steps = 30000
        src = gaussian_derivative(steps, 300, 25)
        out = sim.run_probe(steps, (FF3D.EZ, 3, 4, 5, src),
                            (FF3D.EZ, sim.nx // 2 + 2, sim.ny - 4, sim.nz // 2 + 1))
        sim.close()
        analytic = cavity_modes(a, b, d)
        peaks = spectrum_peaks(out[600:], t.dt_norm, 1.1 * analytic[5])
        assert len(peaks) >= 3, f"only {len(peaks)} peaks"
        for pk in peaks:
            err = np.min(np.abs(analytic - pk)) / pk
            assert err < 0.005, f"peak {pk:.5f} off by {100 * err:.2f}%"

    def test_simspec_grid_verbatim(self, lib):
        """The P0 SE-coupon SimSpec grid (a real FieldForge auto-mesh) runs
        unmodified as a PEC cavity; modes match its physical extents."""
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent / "pyff"))
        from pyff.ffdtd_driver import grid_tables_from_simspec
        from pyff.simspec import SimSpec

        spec_path = (Path(__file__).parent.parent / "validation" / "reports"
                     / "coupon_se_lossless_work" / "exc1" / "simspec.json")
        if not spec_path.exists():
            pytest.skip("coupon simspec not present")
        spec = SimSpec.from_json(spec_path)
        t = grid_tables_from_simspec(spec)
        lx, ly, lz = (np.asarray(a) for a in (spec.grid_x, spec.grid_y,
                                              spec.grid_z))
        sim, t = _graded_sim(lib, lx, ly, lz)
        a = (lx[-1] - lx[0]) / t.scale_mm
        b = (ly[-1] - ly[0]) / t.scale_mm
        d = (lz[-1] - lz[0]) / t.scale_mm

        steps = 30000
        src = gaussian_derivative(steps, 400, 60)
        out = sim.run_probe(steps, (FF3D.EZ, 11, 13, 9, src),
                            (FF3D.EZ, sim.nx - 13, sim.ny - 11, sim.nz - 8))
        sim.close()
        analytic = cavity_modes(a, b, d, kmax=4)
        peaks = spectrum_peaks(out[800:], t.dt_norm, 1.1 * analytic[2])
        assert len(peaks) >= 2, f"only {len(peaks)} peaks"
        for pk in peaks:
            err = np.min(np.abs(analytic - pk)) / pk
            assert err < 0.005, f"peak {pk:.5f} off by {100 * err:.2f}%"
