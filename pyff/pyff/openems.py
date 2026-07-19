# SPDX-License-Identifier: Apache-2.0
"""Apache-side openEMS orchestration: SimSpec -> subprocess runner -> results.

The GPL-3 runner (pyff.solvers.openems_runner) is executed as a subprocess
with file-based I/O; see docs/licenses.md for the boundary rationale.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .simspec import SimSpec

DEFAULT_OPENEMS_LIB = Path.home() / "opt" / "openEMS" / "lib"


@dataclass
class PortSpectra:
    uf_inc: np.ndarray
    uf_ref: np.ndarray
    uf_tot: np.ndarray
    if_tot: np.ndarray
    z0: np.ndarray


@dataclass
class SolveResult:
    freq_hz: np.ndarray
    ports: dict[int, PortSpectra]
    excited_port: Optional[int]

    def s_column(self) -> dict[int, np.ndarray]:
        """S_i,excited for every port i (single-excitation column).

        b_i is the OUTGOING wave at port i = uf_ref for every port, passive
        ones included (uf_tot = inc+ref over-counts and broke unitarity by
        ~1 dB on the P0.5 coupon - verified against power conservation).
        """
        a = self.ports[self.excited_port].uf_inc
        return {n: p.uf_ref / a for n, p in self.ports.items()}


def _pairs2c(pairs) -> np.ndarray:
    a = np.asarray(pairs, dtype=float)
    return a[:, 0] + 1j * a[:, 1]


def run_openems(spec: SimSpec, out_dir: Path, threads: int = 0,
                timeout_s: float = 3600) -> SolveResult:
    """Run the GPL runner subprocess on `spec`, return parsed spectra."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "simspec.json"
    spec.to_json(spec_path)

    env = dict(os.environ)
    lib = str(DEFAULT_OPENEMS_LIB)
    env["LD_LIBRARY_PATH"] = lib + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    pyff_root = str(Path(__file__).parent.parent)
    env["PYTHONPATH"] = pyff_root + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    cmd = [sys.executable, "-m", "pyff.solvers.openems_runner",
           str(spec_path), str(out_dir), "--threads", str(threads)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True,
                          timeout=timeout_s)
    (out_dir / "runner.log").write_text(
        f"cmd: {' '.join(cmd)}\nrc: {proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n")
    if proc.returncode != 0:
        raise RuntimeError(
            f"openems_runner failed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}")

    data = json.loads((out_dir / "result.json").read_text())
    ports = {
        int(n): PortSpectra(
            uf_inc=_pairs2c(e["uf_inc"]),
            uf_ref=_pairs2c(e["uf_ref"]),
            uf_tot=_pairs2c(e["uf_tot"]),
            if_tot=_pairs2c(e["if_tot"]),
            z0=_pairs2c(e["z0"]),
        )
        for n, e in data["ports"].items()
    }
    return SolveResult(
        freq_hz=np.asarray(data["freq_hz"]),
        ports=ports,
        excited_port=data.get("excited_port"),
    )


def line_z0(result: SolveResult, f_lo_hz: float, f_hi_hz: float,
            port: Optional[int] = None) -> float:
    """Characteristic impedance: median of Re(Z0) over [f_lo, f_hi]."""
    n = port if port is not None else result.excited_port
    mask = (result.freq_hz >= f_lo_hz) & (result.freq_hz <= f_hi_hz)
    if not np.any(mask):
        raise ValueError("no frequency points in the requested band")
    return float(np.median(result.ports[n].z0.real[mask]))
