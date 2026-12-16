# SPDX-License-Identifier: Apache-2.0
"""P1.3 dual-GPU gates (need 2 GPUs + P2P - run on the NVLink rig)."""
import ctypes

import numpy as np
import pytest

from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib


def _two_p2p_gpus():
    try:
        lib = load_lib()
    except FfdtdUnavailable:
        return False
    rt = ctypes.CDLL("libcudart.so")
    n = ctypes.c_int()
    rt.cudaGetDeviceCount(ctypes.byref(n))
    if n.value < 2:
        return False
    can = ctypes.c_int()
    rt.cudaDeviceCanAccessPeer(ctypes.byref(can), 0, 1)
    return bool(can.value)


pytestmark = [pytest.mark.multigpu,
              pytest.mark.skipif(not _two_p2p_gpus(),
                                reason="needs 2 P2P GPUs (NVLink rig)")]


def test_dual_matches_single_bitexact():
    from pyff.multi_gpu import DualSim
    nx, ny, nz = 96, 80, 64
    wave = (np.sin(np.arange(300) / 9.0)
            * np.hanning(300)).astype(np.float32)
    mat = np.zeros((nx, ny, nz), dtype=np.uint8)
    mat[30:60, 20:50, 20:40] = 1
    eps = np.array([1.0, 4.2], dtype=np.float32)

    rt = ctypes.CDLL("libcudart.so")
    rt.cudaSetDevice(0)
    ref = FF3D(nx, ny, nz)
    ref.set_dt(0.5)
    ref.set_materials(np.ascontiguousarray(
        mat.transpose(2, 1, 0)).ravel(), eps)
    ref.step(300, src=(FF3D.EZ, 48, 40, 30, wave))
    ref_f = [ref.read(c) for c in range(6)]
    ref.close()

    dual = DualSim(nx, ny, nz)
    dual.set_dt(0.5)
    dual.set_materials_global(mat, eps)
    dual.step(300, src=(FF3D.EZ, 48, 40, 30, wave))
    worst = 0.0
    for c in range(6):
        g = dual.read_global(c)
        assert g.shape == ref_f[c].shape
        d = np.abs(g - ref_f[c])
        worst = max(worst, float(d.max()))
    dual.close()
    assert worst == 0.0, f"seam not bit-exact: {worst}"


def test_dual_cpml_matches_single():
    """All-face CPML box, source, 400 steps: dual vs single."""
    import numpy as np

    from pyff.cpml import apply_cpml
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.multi_gpu import DualSimCpml
    nx, ny, nz = 72, 64, 96
    lines = [np.arange(n, dtype=float) * 0.25 for n in (nx, ny, nz)]
    wave = (np.sin(np.arange(400) / 8.0)
            * np.hanning(400)).astype(np.float32)

    import ctypes
    ctypes.CDLL("libcudart.so").cudaSetDevice(0)
    tab = grid_tables_from_lines(*lines)
    ref = FF3D(nx, ny, nz)
    ref.set_dt(tab.dt_norm)
    apply_cpml(ref, tab, depths=(10, 10, 10, 10, 12, 12))
    ref.step(400, src=(FF3D.EZ, 36, 32, 48, wave))
    ref_f = [ref.read(c) for c in range(6)]
    ref.close()

    d = DualSimCpml(nx, ny, nz)
    d.apply_cpml_global(lines, (10, 10, 10, 10, 12, 12))
    d.step(400, src=(FF3D.EZ, 36, 32, 48, wave))
    worst = 0.0
    scale = max(float(np.abs(r).max()) for r in ref_f) or 1.0
    for c in range(6):
        g = d.read_global(c)
        worst = max(worst, float(np.max(np.abs(g - ref_f[c]))) / scale)
    d.close()
    print(f"dual-CPML vs single worst rel: {worst:.2e}")
    assert worst < 1e-6, worst


def test_dual_cpml_z_reflection():
    """Quasi-1D wave along z through the SEAM into both z-PMLs:
    reflection <= -60 dB vs oversized single-GPU reference."""
    import numpy as np

    from pyff.cpml import apply_cpml
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.multi_gpu import DualSimCpml
    nz, ns = 600, 1600
    wave = (-(np.arange(ns) - 80) / 20
            * np.exp(-(((np.arange(ns) - 80) / 20) ** 2))).astype(
                np.float32)
    lines = [np.arange(4.0), np.arange(4.0),
             np.arange(nz, dtype=float)]

    d = DualSimCpml(4, 4, nz, devices=(0, 1))
    # periodic x/y quasi-1D: DualSim has no periodic support in ctor -
    # use PEC transverse walls with an Ez... use Ey wave along z:
    d.close()
    d = None
    import ctypes
    rt = ctypes.CDLL("libcudart.so")

    # dual run: Ex source mid-domain, wave travels +-z into both PMLs
    dd = DualSimCpml(24, 24, nz)
    g = dd.apply_cpml_global([np.arange(24.0), np.arange(24.0),
                              lines[2]], (0, 0, 0, 0, 12, 12))
    dd.step(ns, src=(FF3D.EX, 12, 12, nz // 2, wave))
    probe_d = dd.read_global(0)[12, 12, nz // 2 + 40]
    trace = None  # single-value check insufficient; compare full line
    line_d = dd.read_global(0)[12, 12, :]
    dd.close()

    rt.cudaSetDevice(0)
    tabr = grid_tables_from_lines(np.arange(24.0), np.arange(24.0),
                                  np.arange(4000.0))
    ref = FF3D(24, 24, 4000)
    ref.set_dt(g.dt_norm)
    ref.step(ns, src=(FF3D.EX, 12, 12, 2000, wave))
    line_r = ref.read(0)[12, 12, :]
    ref.close()
    # compare a window around the (dead) center after the pulse left:
    # residual in the dual domain = PML reflection; reference window is
    # reflection-free
    res_d = float(np.max(np.abs(line_d[nz // 2 - 150:nz // 2 + 150])))
    res_r = float(np.max(np.abs(line_r[2000 - 150:2000 + 150])))
    peak = float(np.max(np.abs(line_r)))
    refl_db = 20 * np.log10(max(res_d - res_r, 1e-12) / peak + 1e-15)
    print(f"dual z-PML residual: {refl_db:.1f} dB (gate -60)")
    assert refl_db <= -60.0, refl_db


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_dual_axis_bitexact_full_physics(axis):
    """Axis-agnostic split: graded + materials + CPML, dual fields must
    equal single-GPU exactly (the config that caught the set_graded
    dt-bake bug - uniform-only gates hid it)."""
    import sys
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.cpml import apply_cpml
    from pyff.multi_gpu import DualSimCpml, _dev

    nx, ny, nz = 72, 64, 56
    rng = np.random.default_rng(7)
    # mildly graded lines on every axis (geometric ramp mid-axis)
    def lines(n):
        d = np.ones(n - 1)
        d[n // 3:n // 2] = np.linspace(1.0, 0.55, n // 2 - n // 3)
        return np.concatenate([[0.0], np.cumsum(d)])
    lx, ly, lz = lines(nx), lines(ny), lines(nz)
    t = grid_tables_from_lines(lx, ly, lz)
    mat = np.zeros((nx, ny, nz), np.uint8)
    mat[20:52, 18:46, 18:38] = 1          # dielectric block
    mat[30:42, 26:38, 26] = 2             # PEC sheet
    mat[35, 31, 27:30] = 3                # lossy column
    eps = np.array([1.0, 3.8, -1.0, 1.0], np.float32)
    kap = np.array([0.0, 0.0, 0.0, 0.04], np.float32)
    wave = (np.sin(np.arange(400) / 7.0)
            * np.hanning(400)).astype(np.float32)
    fi, fj, fk = 36, 32, 42
    depths = (8, 8, 8, 8, 8, 8)

    _dev(0)
    sim = FF3D(nx, ny, nz)
    sim.set_dt(t.dt_norm)
    sim.set_graded(t.x.dual, t.y.dual, t.z.dual,
                   t.x.primal, t.y.primal, t.z.primal)
    sim.set_materials(
        np.ascontiguousarray(mat.transpose(2, 1, 0)).ravel(), eps, kap)
    apply_cpml(sim, t, depths=depths)
    sim.step(400, src=(FF3D.EZ, fi, fj, fk, wave))
    ref = [sim.read(c) for c in range(6)]
    sim.close()

    dual = DualSimCpml(nx, ny, nz, axis=axis)
    dual.set_graded_global([lx, ly, lz])
    dual.set_materials_global(mat, eps, kap)
    dual.apply_cpml_global([lx, ly, lz], depths)
    dual.step(400, src=(FF3D.EZ, fi, fj, fk, wave))
    got = [dual.read_global(c) for c in range(6)]
    dual.close()

    for c in range(6):
        assert np.array_equal(ref[c], got[c]), \
            f"axis {axis} comp {c}: max err " \
            f"{np.abs(ref[c] - got[c]).max():.3e}"
