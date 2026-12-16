# SPDX-License-Identifier: Apache-2.0
"""P0.9 CUDA skeleton gates: 1D Yee propagation vs analytic.

Builds core/ with CMake (cached), loads libffdtd.so via ctypes. Skipped
when nvcc or a CUDA device is missing (CI matrix runs it on sm_61 here
and sm_86 on the server runner).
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


def _build() -> Path:
    lib = BUILD / "libffdtd.so"
    if shutil.which("cmake") is None:
        return lib                      # prebuilt (guard checked)
    subprocess.run(["cmake", "-S", str(CORE), "-B", str(BUILD),
                    "-DCMAKE_BUILD_TYPE=Release"], check=True,
                   capture_output=True, text=True)
    subprocess.run(["cmake", "--build", str(BUILD), "-j"], check=True,
                   capture_output=True, text=True)
    return lib


_prebuilt = (CORE / "build" / "libffdtd.so").exists()
needs_cuda = pytest.mark.skipif(
    (shutil.which("nvcc") is None or shutil.which("cmake") is None)
    and not _prebuilt,
    reason="needs nvcc + cmake (or a prebuilt libffdtd.so)",
)


@pytest.fixture(scope="module")
def ffdtd():
    lib = ctypes.CDLL(str(_build()))
    lib.ff_yee1d_run.restype = ctypes.c_int
    lib.ff_yee1d_run.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float)]
    if lib.ff_cuda_device_count() < 1:
        pytest.skip("no CUDA device")
    return lib


def run_sim(lib, n, steps, courant, src_idx, src):
    e = np.zeros(n, dtype=np.float32)
    h = np.zeros(n, dtype=np.float32)
    src_arr = np.ascontiguousarray(src, dtype=np.float32)
    rc = lib.ff_yee1d_run(
        n, steps, ctypes.c_float(courant), src_idx,
        src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    assert rc == 0, f"ff_yee1d_run rc={rc}"
    return e, h


def gaussian(steps, t0=60.0, sigma=12.0):
    t = np.arange(steps)
    return np.exp(-((t - t0) / sigma) ** 2).astype(np.float32)


@needs_cuda
class TestYee1D:
    N = 4000
    STEPS = 900
    SRC = 1000

    def test_reports_device(self, ffdtd):
        cc = ffdtd.ff_cuda_compute_capability(0)
        assert cc >= 50, f"unexpected compute capability {cc}"

    def test_pulse_advects_at_light_speed(self, ffdtd):
        """Courant=1: pulse peak must sit exactly (steps - t0) cells from
        the source after `steps` steps, both directions."""
        src = gaussian(self.STEPS)
        e, _ = run_sim(ffdtd, self.N, self.STEPS, 1.0, self.SRC, src)
        t0 = int(np.argmax(src))
        # the source is injected after the E update of its step, so the
        # peak launched at step t0 propagates during steps t0+1 .. steps-1
        dist = self.STEPS - 1 - t0
        left = self.SRC - np.argmax(e[:self.SRC])
        right = np.argmax(e[self.SRC:])
        assert right == dist
        assert left == dist

    def test_split_pulse_symmetry_and_amplitude(self, ffdtd):
        src = gaussian(self.STEPS)
        e, _ = run_sim(ffdtd, self.N, self.STEPS, 1.0, self.SRC, src)
        lpk = float(np.max(e[:self.SRC]))
        rpk = float(np.max(e[self.SRC:]))
        # soft source splits evenly; peaks match each other and half the drive
        assert lpk == pytest.approx(rpk, rel=1e-4)
        assert rpk == pytest.approx(0.5 * float(np.max(src)), rel=1e-3)

    def test_matches_numpy_reference(self, ffdtd):
        """Bit-level scheme check vs a NumPy implementation of the same
        update order (float32 both sides)."""
        n, steps, s = 600, 350, np.float32(0.9)
        src = gaussian(steps, t0=40, sigma=8)
        e_gpu, h_gpu = run_sim(ffdtd, n, steps, float(s), n // 2, src)

        e = np.zeros(n, dtype=np.float32)
        h = np.zeros(n, dtype=np.float32)
        for t in range(steps):
            h[:-1] += s * (e[1:] - e[:-1])
            e[1:-1] += s * (h[1:-1] - h[:-2])
            e[n // 2] += src[t]
        assert np.allclose(e, e_gpu, atol=2e-5)
        assert np.allclose(h, h_gpu, atol=2e-5)

    def test_subluminal_courant_stays_behind_light_cone(self, ffdtd):
        src = gaussian(self.STEPS)
        e, _ = run_sim(ffdtd, self.N, self.STEPS, 0.7, self.SRC, src)
        t0 = int(np.argmax(src))
        light = self.STEPS - t0
        peak = int(np.argmax(e[self.SRC:]))
        assert peak < light           # numerical group velocity < c
        assert peak > int(0.6 * light)  # but not absurdly slow
