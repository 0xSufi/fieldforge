# SPDX-License-Identifier: Apache-2.0
"""Touchstone assembly from solver results (scikit-rf based).

An N-port S-matrix needs N single-excitation solver runs (one column each).
For the canonical one-port line studies a single run suffices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .openems import SolveResult


def assemble_network(results: Sequence[SolveResult], name: str = "fieldforge",
                     z0_ref: float = 50.0):
    """Build an skrf.Network from one solve per port.

    results[k] must be the run in which port (k+1) was excited. Port numbers
    must be 1..N, consistent across runs.
    """
    import skrf

    n = len(results)
    freq = results[0].freq_hz
    s = np.zeros((len(freq), n, n), dtype=complex)
    for k, res in enumerate(results):
        if res.excited_port != k + 1:
            raise ValueError(f"results[{k}] excited port {res.excited_port}, expected {k + 1}")
        if len(res.freq_hz) != len(freq) or not np.allclose(res.freq_hz, freq):
            raise ValueError("frequency grids differ between runs")
        col = res.s_column()
        for i in range(1, n + 1):
            s[:, i - 1, k] = col[i]
    net = skrf.Network(frequency=skrf.Frequency.from_f(freq, unit="hz"),
                       s=s, z0=z0_ref, name=name)
    return net


def write_touchstone(results: Sequence[SolveResult], path: Path,
                     name: str = "fieldforge") -> Path:
    """Write .sNp (suffix chosen from port count); returns the actual path."""
    net = assemble_network(results, name=name)
    path = Path(path)
    n = net.nports
    want = f".s{n}p"
    if path.suffix.lower() != want:
        path = path.with_suffix(want)
    net.write_touchstone(str(path.with_suffix("")))  # skrf appends suffix
    return path
