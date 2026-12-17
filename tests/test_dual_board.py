# SPDX-License-Identifier: Apache-2.0
"""P1.3 item 2: dual-GPU BOARD solves (two GPUs; NVLink optional).

Same config as validation/gen_p13_board.py's msl gate (canonical
geometry, extended mesh, 20000 steps). Shorter runs are NOT valid
here: before the waves settle, B*A^-1 is near-singular and amplifies
float-level engine deltas into tens of dB (6000 steps read 20.8 dB
where 20000 reads 0.018 dB).
"""
import ctypes

import numpy as np
import pytest


def _two_gpus():
    # NVLink / P2P is not required: cudaMemcpyPeer stages through host
    # memory without it (slower, same bytes - checked on workstation3)
    from pyff.ffdtd import FfdtdUnavailable, load_lib
    try:
        load_lib()
    except FfdtdUnavailable:
        return False
    rt = ctypes.CDLL("libcudart.so")
    n = ctypes.c_int()
    rt.cudaGetDeviceCount(ctypes.byref(n))
    return n.value >= 2

pytestmark = [pytest.mark.multigpu,
              pytest.mark.skipif(not _two_gpus(),
                                reason="needs two GPUs")]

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


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_dual_matches_single_on_the_board_path(axis):
    """The graded, opened board grid, split each way. The z split puts
    every fine cell in one slab; its absorber used to be built in the
    other slab's units there and the fields went to NaN."""
    from test_run_request import microstrip_board

    from pyff.board_sim import build_board_simspec, ports_from_geometry
    from pyff.dual_board import DualBoardSolver
    from pyff.ffdtd_solver import FfdtdBoardSolver, s_matrix
    from pyff.run_board_ffdtd import gpu_ports_from_spec, open_grid

    g = microstrip_board()
    spec = build_board_simspec(g, ports_from_geometry(g, nets=["SIG"]),
                               excite_port=1, fmax_hz=6e9, name="m",
                               refine_nets=["SIG"])
    grid, ports = open_grid(spec), gpu_ports_from_spec(spec)
    sv = FfdtdBoardSolver(g, *grid, ports, fmax_hz=6e9)
    freq, ss = s_matrix([sv.solve(excite=e, nsteps=40000)
                         for e in (1, 2)])
    dsv = DualBoardSolver(g, *grid, ports, fmax_hz=6e9, axis=axis)
    assert dsv.axis == axis
    _, sd = s_matrix([dsv.solve(excite=e, nsteps=40000) for e in (1, 2)])
    dsv.close()
    band = freq >= 1.2e9
    assert np.isfinite(sd).all()
    assert np.max(np.abs(sd - ss)[band]) < 1e-4
    sv_max = max(np.linalg.svd(m, compute_uv=False)[0] for m in sd[band])
    assert sv_max <= 1.005


def test_dual_engine_end_to_end_from_simspec(tmp_path):
    from test_run_request import microstrip_board

    from pyff.board_sim import build_board_simspec, ports_from_geometry
    from pyff.run_board_ffdtd import run_from_simspec
    g = microstrip_board()
    spec = build_board_simspec(g, ports_from_geometry(g, nets=["SIG"]),
                               excite_port=1, fmax_hz=6e9, name="m",
                               refine_nets=["SIG"])
    p = tmp_path / "spec.json"
    spec.to_json(p)
    one = run_from_simspec(p, tmp_path / "one", progress=lambda m: None)
    two = run_from_simspec(p, tmp_path / "two", engine="dual",
                           progress=lambda m: None)
    assert one["meta"]["ring_down"]["rung_down"]
    assert two["meta"]["engine"] == "ffdtd-dual"
    band = one["freq"] >= 1.2e9
    # one stops on ring-down, two runs its fixed 40000 steps
    assert np.max(np.abs(one["s"] - two["s"])[band]) < 1e-3
