# SPDX-License-Identifier: Apache-2.0
"""M3.5 gates: single-source GPU fill + mixed-precision GPU solve.

CPU tests pin the M3.5 refactor (on-the-fly gather lattices, the
lattice-gather via column) against independent direct sums; the GPU
tests run only where cupy + a device exist (the rig) and pin
GPU fill == CPU fill and the mixed-LU S-parameters."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mom.board import MomBoardModel, solve_iports  # noqa: E402
from mom.rooftop import MultiRooftopZ, RooftopZ  # noqa: E402
from mom.shielded import Stack  # noqa: E402
from mom.via import extend_with_vias  # noqa: E402

pytestmark = pytest.mark.mom

try:
    import cupy
    cupy.arange(2).sum()
    HAVE_GPU = True
except Exception:                                # noqa: BLE001
    cupy = None
    HAVE_GPU = False

gpu_only = pytest.mark.skipif(
    not HAVE_GPU, reason="cupy + CUDA device required (rig tier)")

ST3 = Stack(((2.2, 0.5e-3), (2.2, 1.0e-3), (2.2, 0.5e-3)), 1)


def _ml_two_level(nx=28, ny=28):
    m1 = np.zeros((nx, ny), bool)
    m1[2:20, 8:12] = True
    m1[14:20, 8:20] = True
    m2 = np.zeros((nx, ny), bool)
    m2[6:28, 14:18] = True
    return MultiRooftopZ(8e-3, 8e-3, nx, ny, [(1, m1), (2, m2)],
                         ST3, km=6)


def _stub_model(nx=48, ny=24):
    """Wall-to-wall strip fed by two ground-via interior ports -
    the m33 stub fixture as a MomBoardModel for solve_iports."""
    mask = np.zeros((nx, ny), bool)
    mask[:, 10:14] = True
    ml = MultiRooftopZ(24e-3, 12e-3, nx, ny, [(1, mask)], ST3, km=6)
    iports = [(0, 6, 11, 'ground'), (0, 41, 12, 'ground')]
    return MomBoardModel(rz=ml, ports=iports,
                         meta={"vias": [], "iports": iports})


def test_via_column_lattice_gather_vs_direct():
    """The M3.5 lattice-gather via column == the direct modal sum
    at the DOF positions (the M3.4 einsum, independently rebuilt)."""
    from mom.via import _via_h_column
    nx, ny = 20, 16
    mask = np.zeros((nx, ny), bool)
    mask[3:17, 6:10] = True
    r = RooftopZ(10e-3, 8e-3, nx, ny, mask, ST3, km=6)
    t = r._tables()
    kx, ky = t["kx"], t["ky"]
    krho = np.sqrt(t["krho2"])
    # smooth deterministic pseudo-source over the mode grid
    wmode = np.exp(-t["krho2"] * 1e-8) * (0.7 - 0.3j)
    col = _via_h_column(r, wmode, krho, kx, ky, t)
    dx, dy = r.a / nx, r.b / ny
    fx = dx * np.sinc(kx * dx / 2 / np.pi) ** 2
    fy = dy * np.sinc(ky * dy / 2 / np.pi)
    gx = dx * np.sinc(kx * dx / 2 / np.pi)
    gy = dy * np.sinc(ky * dy / 2 / np.pi) ** 2
    wx = -wmode * (kx[:, None] / krho) * fx[:, None] * fy[None, :]
    wy = -wmode * (ky[None, :] / krho) * gx[:, None] * gy[None, :]
    ref = np.empty(r.n, complex)
    cosx = np.cos(np.outer(kx, r.ix * dx))
    siny = np.sin(np.outer(ky, (r.jx + 0.5) * dy))
    ref[:r.nux] = np.einsum('mn,md,nd->d', wx, cosx, siny,
                            optimize=True) * r.wx_half
    sinx = np.sin(np.outer(kx, (r.iy + 0.5) * dx))
    cosy = np.cos(np.outer(ky, r.jy * dy))
    ref[r.nux:] = np.einsum('mn,md,nd->d', wy, sinx, cosy,
                            optimize=True) * r.wy_half
    err = np.max(np.abs(col - ref)) / np.max(np.abs(ref))
    assert err < 1e-12, err


def test_assemble_deterministic_and_symmetric():
    """Cache-warm reassembly is bit-identical; two-level Z stays
    reciprocal after the on-the-fly gather refactor."""
    ml = _ml_two_level()
    z1 = ml.assemble(5e9)
    z2 = ml.assemble(5e9)
    assert np.array_equal(z1, z2)
    asym = np.linalg.norm(z1 - z1.T) / np.linalg.norm(z1)
    assert asym < 1e-10, asym


def test_solve_iports_cpu_default(monkeypatch):
    """Env flag unset -> pure numpy path, passive reciprocal S."""
    monkeypatch.delenv("FF_MOM_GPU", raising=False)
    s, _ = solve_iports(_stub_model(), 3e9)
    sv = np.linalg.svd(s, compute_uv=False)[0]
    assert sv <= 1 + 1e-9
    assert np.max(np.abs(s - s.T)) < 1e-9


def test_spectral_matvec_matches_dense():
    """The M3.5c matrix-free apply == dense Z @ v (same modal sums
    reordered) on a two-level model with cross blocks."""
    from mom.spectral import SpectralZ
    ml = _ml_two_level()
    f = 5e9
    z = ml.assemble(f)
    op = SpectralZ(ml, f)
    rng = np.random.default_rng(3)
    v = rng.standard_normal(ml.n) + 1j * rng.standard_normal(ml.n)
    ref = z @ v
    got = op.matvec(v)
    rel = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
    assert rel < 1e-11, rel


def test_spectral_solve_matches_dense():
    """Bordered GMRES S == dense LU S on the stub fixture."""
    from mom.spectral import solve_iports_spectral
    m = _stub_model()
    s_dense, _ = solve_iports(m, 3e9)
    s_spec, _, info = solve_iports_spectral(m, 3e9, tol=1e-10)
    assert max(info["relres"]) < 1e-8
    assert np.max(np.abs(s_spec - s_dense)) < 1e-6, \
        (np.abs(s_spec - s_dense).max(), info)


def test_spectral_lossy_matches_dense():
    """p40 K3: sigma + roughness + lossy dielectric on the spectral
    path == dense (Leontovich walls in the weights + sparse strip
    Gram in the matvec)."""
    from mom.materials import hammerstad
    from mom.spectral import solve_iports_spectral
    nx, ny = 48, 24
    mask = np.zeros((nx, ny), bool)
    mask[:, 10:14] = True
    st = Stack(((2.2 * (1 - 0.02j), 0.5e-3),
                (2.2 * (1 - 0.02j), 1.0e-3),
                (2.2 * (1 - 0.02j), 0.5e-3)), 1)
    ml = MultiRooftopZ(24e-3, 12e-3, nx, ny, [(1, mask)], st,
                       km=6, sigma=5.8e7)
    ml.set_rough(hammerstad(0.5))
    iports = [(0, 6, 11, 'ground'), (0, 41, 12, 'ground')]
    m = MomBoardModel(rz=ml, ports=iports,
                      meta={"vias": [], "iports": iports})
    s_dense, _ = solve_iports(m, 30e9)
    s_spec, _, info = solve_iports_spectral(m, 30e9, tol=1e-10)
    assert max(info["relres"]) < 1e-8
    assert np.max(np.abs(s_spec - s_dense)) < 1e-6, \
        (np.abs(s_spec - s_dense).max(), info)
    sv = np.linalg.svd(s_spec, compute_uv=False)[0]
    assert sv < 1.0        # strictly passive with loss on


def test_spectral_tile_prec_matches_dense():
    """The exact near-field tile preconditioner path (M3.6,
    off-by-default) still converges to the dense S."""
    from mom.spectral import solve_iports_spectral
    m = _stub_model()
    s_dense, _ = solve_iports(m, 3e9)
    s_spec, _, info = solve_iports_spectral(m, 3e9, tol=1e-10,
                                            tile_prec=True)
    assert max(info["relres"]) < 1e-8
    assert np.max(np.abs(s_spec - s_dense)) < 1e-6


@gpu_only
def test_gpu_fill_matches_cpu():
    """assemble + extend_with_vias on cupy == numpy, < 1e-10 rel
    (the item-1 accuracy gate; the >=20x wall-clock gate is banked
    from .m35_work/bench_gpu.py at 24.5k DOFs in p34_gpu.json)."""
    ml = _ml_two_level()
    vias = [(1, 8, 10, 'span'), (0, 20, 15, 'ground')]
    f = 5e9
    zc = extend_with_vias(ml, f, ml.assemble(f), vias)
    zg = extend_with_vias(ml, f, ml.assemble(f, xp=cupy), vias,
                          xp=cupy)
    rel = float(np.max(np.abs(cupy.asnumpy(zg) - zc))
                / np.max(np.abs(zc)))
    assert rel < 1e-10, rel


@gpu_only
def test_gpu_solve_iports_matches_cpu(monkeypatch):
    """FF_MOM_GPU=1 end-to-end S within 1e-6 of the CPU path (the
    item-2 accuracy gate, small fixture)."""
    monkeypatch.delenv("FF_MOM_GPU", raising=False)
    s_cpu, _ = solve_iports(_stub_model(), 3e9)
    monkeypatch.setenv("FF_MOM_GPU", "1")
    s_gpu, _ = solve_iports(_stub_model(), 3e9)
    assert np.max(np.abs(s_gpu - s_cpu)) < 1e-6


@gpu_only
def test_solve_mixed_refinement():
    """Mixed-precision LU + refinement reaches float64-level
    solution accuracy on a well-conditioned complex system."""
    from mom.gpu import solve_mixed
    rng = np.random.default_rng(7)
    n = 400
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal(
        (n, n)) + 4 * n ** 0.5 * np.eye(n)
    b = rng.standard_normal((n, 3)) + 0j
    x_ref = np.linalg.solve(a, b)
    x, relres, iters = solve_mixed(cupy.asarray(a), cupy.asarray(b),
                                   cupy)
    assert relres < 1e-9
    assert iters >= 1
    rel = np.max(np.abs(cupy.asnumpy(x) - x_ref)) \
        / np.max(np.abs(x_ref))
    assert rel < 1e-8, rel
