# SPDX-License-Identifier: Apache-2.0
"""P1.3 item 2: dual-GPU BOARD solves (2 GPUs + P2P - NVLink rig).

Same config as validation/gen_p13_board.py's msl gate (canonical
geometry, extended mesh, 20000 steps). Shorter runs are NOT valid
here: before the waves settle, B*A^-1 is near-singular and amplifies
float-level engine deltas into tens of dB (6000 steps read 20.8 dB
where 20000 reads 0.018 dB).
"""
import ctypes

import numpy as np
import pytest


def _two_p2p_gpus():
    from pyff.ffdtd import FfdtdUnavailable, load_lib
    try:
        load_lib()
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

NSTEPS = 20000


def test_dual_board_matches_single():
    from pyff.canon_battery import case_msl_through
    from pyff.dual_board import DualBoardSolver
    from pyff.ffdtd_solver import FfdtdBoardSolver, s_matrix

    base = case_msl_through().solver
    lz = np.asarray(base.lz, np.float64)
    dz = lz[-1] - lz[-2]
    lz_ext = np.concatenate([lz, lz[-1] + dz * np.arange(1, 31)])
    sv = FfdtdBoardSolver(base.geometry, base.lx, base.ly,
                          list(lz_ext), base.ports,
                          fmax_hz=base.fmax_hz)
    _, ss = s_matrix([sv.solve(excite=p.number, nsteps=NSTEPS)
                      for p in sv.ports])

    dsv = DualBoardSolver(sv.geometry, sv.lx, sv.ly, sv.lz, sv.ports,
                          fmax_hz=sv.fmax_hz)
    _, sd = s_matrix([dsv.solve(excite=p.number, nsteps=NSTEPS)
                      for p in sv.ports])
    dsv.close()

    mask = np.abs(ss) > 0.01
    ddb = np.max(np.abs(20 * np.log10(np.abs(sd[mask]))
                        - 20 * np.log10(np.abs(ss[mask]))))
    assert ddb <= 0.05, f"dual-vs-single {ddb:.4f} dB > 0.05"


def test_choose_split_constraints():
    from pyff.dual_board import choose_split
    s, owner = choose_split(64, [(8, 20)], zpml=(10, 10))
    assert owner == 0 and 23 <= s <= 52
    with pytest.raises(ValueError, match="extend the air"):
        choose_split(31, [(10, 22)], zpml=(10, 10))
