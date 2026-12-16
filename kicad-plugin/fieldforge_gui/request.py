# SPDX-License-Identifier: GPL-3.0-or-later
"""Panel state -> pyff.run_request.RunRequest. No Qt here, so the mapping
from what the user clicked to what gets solved is unit-testable."""
from __future__ import annotations


def build_request(backend, nets, fmin_ghz, fmax_ghz, ref_layer, diff,
                  out_dir=None, strict=False):
    """Panel state -> RunRequest (pure: unit-testable without Qt).

    openEMS runs in quick mode (-30 dB, 60k steps) for an interactive
    first look unless strict; batch runs keep -40 dB (pyff.run_board)."""
    from pyff.run_request import RunRequest

    ref = None if (ref_layer or "auto").startswith("auto") else ref_layer
    is_mom = backend == "mom"
    return RunRequest(
        backend=backend, nets=tuple(nets),
        f_min_hz=fmin_ghz * 1e9 if is_mom else 0.0,
        f_max_hz=fmax_ghz * 1e9, name="fieldforge", out_dir=out_dir,
        ref_layer=ref, quick=not strict,
        diff_pair=tuple(nets) if (diff and is_mom and len(nets) == 2)
        else None)
