# SPDX-License-Identifier: Apache-2.0
"""Touchstone assembly from solver results (scikit-rf based).

File I/O lives in mom.touchstone; this module only assembles the N-port
network from per-excitation solver runs.

An N-port S-matrix needs N single-excitation solver runs (one column each).
For the canonical one-port line studies a single run suffices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .openems import SolveResult


def assemble_network(results: Sequence[SolveResult], name: str = "fieldforge",
                     z0_ref: float = 50.0, renormalize: bool = True):
    """Build an skrf.Network from one solve per port.

    results[k] must be the run in which port (k+1) was excited. Port numbers
    must be 1..N, consistent across runs.

    renormalize=True (default): openEMS CalcPort self-references each port's
    measured Z0, so the raw S-matrix mixes reference impedances. When every
    excited port's band-median |Re(Z0)| is plausible (5..400 ohm), the
    network is renormalized from those to z0_ref. Implausible measurements
    skip renorm (the run_board audit flags them anyway).
    """
    import skrf

    n = len(results)
    freq = results[0].freq_hz
    s = np.zeros((len(freq), n, n), dtype=complex)
    z0_meas = []
    band = (freq >= 0.1 * freq[-1]) & (freq <= 0.6 * freq[-1])
    for k, res in enumerate(results):
        if res.excited_port != k + 1:
            raise ValueError(f"results[{k}] excited port {res.excited_port}, expected {k + 1}")
        if len(res.freq_hz) != len(freq) or not np.allclose(res.freq_hz, freq):
            raise ValueError("frequency grids differ between runs")
        col = res.s_column()
        for i in range(1, n + 1):
            s[:, i - 1, k] = col[i]
        z = res.ports[res.excited_port].z0
        z0_meas.append(float(np.median(np.abs(z.real[band]))))

    do_renorm = renormalize and all(5.0 < z < 400.0 for z in z0_meas)
    net = skrf.Network(frequency=skrf.Frequency.from_f(freq, unit="hz"),
                       s=s, z0=z0_meas if do_renorm else z0_ref, name=name)
    if do_renorm:
        net.renormalize(z0_ref)
    return net


def write_touchstone(results: Sequence[SolveResult], path: Path,
                     name: str = "fieldforge") -> Path:
    """Write .sNp (suffix chosen from port count); returns the actual path.

    The network is assembled (and renormalized to 50 ohm) here; the file
    itself is written by mom.touchstone - the single Touchstone writer in
    the repo, so FDTD/openEMS and MoM outputs share one on-disk dialect
    (HZ / S / RI / R 50).
    """
    from mom.touchstone import write_touchstone as _write

    net = assemble_network(results, name=name)
    path = Path(path)
    n = net.nports
    want = f".s{n}p"
    if path.suffix.lower() != want:
        path = path.with_suffix(want)
    _write(path, net.f, list(net.s),
           comments=[f"FieldForge {name} ({n}-port, 50 ohm)"])
    return path
