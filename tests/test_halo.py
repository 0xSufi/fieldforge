# SPDX-License-Identifier: Apache-2.0
"""P1.3 prep: halo plane pack/unpack roundtrip (single-GPU)."""
import ctypes

import numpy as np
import pytest

from pyff.ffdtd import FF3D, FfdtdUnavailable, load_lib

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module", autouse=True)
def cuda():
    try:
        load_lib()
    except FfdtdUnavailable as e:
        pytest.skip(str(e))


def test_pack_unpack_roundtrip():
    lib = load_lib()
    for fn in ("ff_halo_pack", "ff_halo_unpack"):
        getattr(lib, fn).restype = ctypes.c_int
    nx, ny, nz = 48, 40, 24
    sim = FF3D(nx, ny, nz)
    sim.set_dt(0.5)
    wave = (np.sin(np.arange(120) / 5.0)
            * np.hanning(120)).astype(np.float32)
    sim.step(120, src=(FF3D.EZ, 24, 20, 12, wave))

    plane = nx * ny
    buf = ctypes.c_void_p()
    import pyff.ffdtd as F
    cudart = ctypes.CDLL("libcudart.so")
    assert cudart.cudaMalloc(ctypes.byref(buf), 3 * plane * 4) == 0

    for which, comps in ((0, (0, 1, 2)), (1, (3, 4, 5))):
        before = [sim.read(c).copy() for c in comps]
        # pack plane 12, unpack into plane 3: plane 3 must become
        # plane 12's data; everything else untouched
        assert lib.ff_halo_pack(sim.ctx, which, 12, buf) == 0
        assert lib.ff_halo_unpack(sim.ctx, which, 3, buf) == 0
        after = [sim.read(c) for c in comps]
        for b, a in zip(before, after):
            assert np.array_equal(a[:, :, 12], b[:, :, 12])
            assert np.array_equal(a[:, :, 3], b[:, :, 12])
            mask = np.ones(nz, bool)
            mask[3] = False
            assert np.array_equal(a[:, :, mask], b[:, :, mask])
    cudart.cudaFree(buf)
    sim.close()


def test_pack_unpack_roundtrip_axis():
    """Axis variants: x (strided gather) and y; z falls through to the
    contiguous path (covered above via the legacy entry points)."""
    lib = load_lib()
    for fn in ("ff_halo_pack_axis", "ff_halo_unpack_axis"):
        getattr(lib, fn).restype = ctypes.c_int
    nx, ny, nz = 48, 40, 24
    sim = FF3D(nx, ny, nz)
    sim.set_dt(0.5)
    wave = (np.sin(np.arange(120) / 5.0)
            * np.hanning(120)).astype(np.float32)
    sim.step(120, src=(FF3D.EZ, 24, 20, 12, wave))

    cudart = ctypes.CDLL("libcudart.so")
    cases = ((0, ny * nz, lambda a, i: a[i, :, :]),
             (1, nx * nz, lambda a, j: a[:, j, :]))
    for axis, plane, sl in cases:
        buf = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(buf), 3 * plane * 4) == 0
        for which, comps in ((0, (0, 1, 2)), (1, (3, 4, 5))):
            before = [sim.read(c).copy() for c in comps]
            src_i, dst_i = 20, 5
            assert lib.ff_halo_pack_axis(sim.ctx, which, axis, src_i,
                                         buf) == 0
            assert lib.ff_halo_unpack_axis(sim.ctx, which, axis, dst_i,
                                           buf) == 0
            after = [sim.read(c) for c in comps]
            for b, a in zip(before, after):
                assert np.array_equal(sl(a, src_i), sl(b, src_i))
                assert np.array_equal(sl(a, dst_i), sl(b, src_i))
                n_ax = (nx, ny)[axis]
                mask = np.ones(n_ax, bool)
                mask[dst_i] = False
                take = (a[mask], b[mask]) if axis == 0 else \
                       (a[:, mask], b[:, mask])
                assert np.array_equal(take[0], take[1])
        cudart.cudaFree(buf)
    sim.close()
