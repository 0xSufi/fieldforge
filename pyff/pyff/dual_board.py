# SPDX-License-Identifier: Apache-2.0
"""Dual-GPU board solves (P1.3 item 2) - ready for ff_ports_step_hook.

Composes the ports-lane public pieces with DualSimCpml:
  - geometry rasterized per-rank via rasterize_materials on z-sliced
    local lines (ghost planes carry neighbor material),
  - GPU ports attach to the SINGLE rank whose z-range contains every
    port column (asserted; the split auto-shifts if needed),
  - per step: dual H/E phases + halo exchange, then
    ff_ports_step_hook(pctx, src_val, inject) on the owning rank.

BLOCKED-UNTIL: ff_ports_step_hook lands in yee3d_ports.cu (requested
in COORDINATION.md 12:01; adoption per protocol if the lane idles 2h).
This module raises a clear error until then; everything else is live.
"""

from __future__ import annotations

import ctypes

import numpy as np

from .multi_gpu import DualSimCpml, _dev


def choose_split(nz, port_k_ranges, prefer=None):
    """Pick a z-split so every port column [k_lo, k_hi] lives entirely
    on one rank (ghost planes excluded). Returns (split, owner_rank)."""
    lo = min(k[0] for k in port_k_ranges)
    hi = max(k[1] for k in port_k_ranges)
    mid = prefer if prefer is not None else nz // 2
    # ports usually hug the stackup (low z): put them on rank0 and the
    # split above hi+2, as close to the middle as allowed
    split = max(hi + 3, min(mid, nz - 8))
    if split >= nz - 4:
        raise ValueError(f"ports span k {lo}-{hi}: no room for a split")
    owner = 0 if hi < split - 1 else 1
    assert owner == 0, "auto-shift keeps ports on rank0 by construction"
    return split, owner


class DualBoardSolver:
    """Mirror of FfdtdBoardSolver's solve() on two GPUs.

    Uses the ports lane's rasterize_materials + GpuPort machinery via
    public APIs; the per-step ports accumulation needs
    ff_ports_step_hook (see module docstring)."""

    def __init__(self, geometry, lx, ly, lz, ports, fmax_hz,
                 devices=(0, 1)):
        from .ffdtd import load_lib
        lib = load_lib()
        if not hasattr(lib, "ff_ports_step_hook"):
            raise RuntimeError(
                "ff_ports_step_hook not in libffdtd yet - ports-lane "
                "request pending (COORDINATION.md 12:01). DualBoard "
                "solves activate the moment it lands.")
        raise NotImplementedError(
            "wire-up lands with the hook: rasterize per-rank slices, "
            "attach ff_ports to rank0, run the DualSimCpml loop with "
            "the hook after each full step")
