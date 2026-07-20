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


pytestmark = pytest.mark.skipif(not _two_p2p_gpus(),
                                reason="needs 2 P2P GPUs (NVLink rig)")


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
