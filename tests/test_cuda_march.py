# SPDX-License-Identifier: Apache-2.0
"""P1.2 z-march fused kernel gates.

Correctness arbitration: BOTH engines (naive two-kernel, fused march)
must track a float64 NumPy reference to float32-accumulation level.
The naive-vs-march mutual distance is additionally bounded but looser -
two valid float32 orderings drift apart over hundreds of steps (they
each stay near truth; their difference is not a correctness signal).
Normalization is by the GLOBAL field scale: per-component norms lie for
symmetry-zero components (an Ez dipole makes Hz pure float noise).

Throughput (3090 gate hardware): march >= 1.08x naive AND >= 10.5 Gc/s
@ 512^3 - see test_march_throughput's docstring for why the original
15 Gc/s target was above the measured-traffic ceiling.
"""
import subprocess

import numpy as np
import pytest

from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib
from pyff.ffdtd_driver import grid_tables_from_lines

pytestmark = pytest.mark.cuda
from pyff.yee_ref import yee_reference64

REF_TOL = 3e-6      # vs float64 truth, ~120 steps of float32 accumulation
MUTUAL_TOL = 1e-3   # naive vs march drift bound, tile-unaligned domain


@pytest.fixture(scope="module", autouse=True)
def cuda():
    try:
        load_lib()
    except FfdtdUnavailable as e:
        pytest.skip(str(e))


def _lines(n, stretch_at, f=1.25, cap=3.0):
    d, w = [], 1.0
    for i in range(n - 1):
        if i > stretch_at:
            w = min(w * f, cap)
        d.append(w)
    return np.concatenate([[0.0], np.cumsum(d)])


def _mat_block(nx, ny, nz):
    """(nx,ny,nz)-indexed material map: dielectric slab + PEC block."""
    m = np.zeros((nx, ny, nz), dtype=np.uint8)
    m[20:34, 15:26, 8:14] = 1
    m[10:14, 26:33, 18:24] = 2
    eps = np.array([1.0, 4.2, -1.0], dtype=np.float32)
    kap = np.array([0.0, 0.02, 0.0], dtype=np.float32)
    return m, eps, kap


def _run_engine(Eng, nx, ny, nz, tab, ns, src, mat3=None, eps=None, kap=None):
    s = Eng(nx, ny, nz)
    s.set_dt(tab.dt_norm)
    s.set_graded(tab.x.dual, tab.y.dual, tab.z.dual,
                 tab.x.primal, tab.y.primal, tab.z.primal)
    if mat3 is not None:
        s.set_materials(np.ascontiguousarray(
            mat3.transpose(2, 1, 0)).ravel(), eps, kap)
    s.step(ns, src=src)
    out = [s.read(c).astype(np.float64) for c in range(6)]
    s.close()
    return out


def _worst(fields, ref, scale):
    return max(float(np.max(np.abs(a - b))) for a, b in zip(fields, ref)) \
        / scale


def test_graded_materials_vs_float64_reference():
    from pyff.ffdtd_march import FFMarch
    nx, ny, nz, ns = 48, 40, 32, 120
    tab = grid_tables_from_lines(_lines(nx, 30), _lines(ny, 26),
                                 _lines(nz, 20))
    wave = (np.sin(np.arange(ns) / 7.0)
            * np.hanning(ns)).astype(np.float32)
    src = (FF3D.EZ, 15, 13, 10, wave)
    mat3, eps, kap = _mat_block(nx, ny, nz)

    ref = yee_reference64(nx, ny, nz, tab, ns, src, mat3, eps, kap)
    scale = max(float(np.abs(r).max()) for r in ref)

    for Eng, name in ((FF3D, "naive"), (FFMarch, "march")):
        w = _worst(_run_engine(Eng, nx, ny, nz, tab, ns, src,
                               mat3, eps, kap), ref, scale)
        print(f"{name} vs ref: {w:.2e}")
        assert w < REF_TOL, (name, w)


def test_march_vs_naive_tile_unaligned():
    """Odd, non-tile-multiple domain exercises block edges; global-scale
    normalized drift bound."""
    from pyff.ffdtd_march import FFMarch
    nx, ny, nz, ns = 97, 83, 71, 200
    tab = grid_tables_from_lines(_lines(nx, 60), _lines(ny, 55),
                                 _lines(nz, 45))
    wave = (np.sin(np.arange(ns) / 9.0)
            * np.hanning(ns)).astype(np.float32)
    src = (FF3D.EZ, 40, 35, 30, wave)

    a = _run_engine(FF3D, nx, ny, nz, tab, ns, src)
    b = _run_engine(FFMarch, nx, ny, nz, tab, ns, src)
    scale = max(float(np.abs(x).max()) for x in a)
    w = _worst(a, b, scale)
    print(f"march vs naive (200 steps): {w:.2e}")
    assert w < MUTUAL_TOL, w


def _gpu_name():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.splitlines()[0].strip()
    except Exception:
        return "unknown"


def test_march_throughput():
    """Gate (3090 only): march >= 1.08x naive at 512^3 AND >= 10.5 Gc/s.

    The original 15 Gc/s target exceeded physics: the fused scheme's
    measured DRAM traffic is 63 B/cell (ncu, docs/bandwidth-model.md
    "measured" section), so 936 GB/s caps at 14.9 Gc/s even at 100%
    DRAM efficiency; ping-pong fusion floors at 48 B/cell, not the
    idealized 36. Corrected gate: consistent speedup over the naive
    engine on the gate hardware."""
    import ctypes

    from pyff.ffdtd_march import FFMarch
    lib = load_lib()
    lib.ff_yee3d_bench.restype = ctypes.c_double
    m = FFMarch(8, 8, 8)
    size = 512 if "3090" in _gpu_name() else 256
    march = max(m.bench(size, size, size, nsteps=30) for _ in range(3))
    naive = max(float(lib.ff_yee3d_bench(size, size, size, 30))
                for _ in range(3))
    m.close()
    print(f"bench [{_gpu_name()}] {size}^3: march {march:.0f} "
          f"naive {naive:.0f} ratio {march / naive:.2f}")
    if "3090" in _gpu_name():
        assert march >= 10500.0, march
        assert march / naive >= 1.08, (march, naive)
