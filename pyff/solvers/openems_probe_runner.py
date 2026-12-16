# SPDX-License-Identifier: GPL-3.0-or-later
"""openEMS probe runner: sealed PEC cavity, point excitation, point probe.

Thin GPL-3 translator (like openems_runner) used by the P1.1 FDTD-vs-FDTD
cross-check: identical graded mesh lines go to openEMS and to ffdtd; the
resonance spectrum of the shared cavity is solver-agnostic ground truth.

    python -m pyff.solvers.openems_probe_runner job.json outdir

job.json: {lines_x_mm, lines_y_mm, lines_z_mm, src_mm: [x,y,z],
           probe_mm: [x,y,z], f0_hz, fc_hz, nsteps}
Writes outdir/probe.csv (t_seconds, value) - value is the voltage over the
single Ez edge at probe_mm (proportional to Ez there).
"""

import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    job = json.loads(Path(argv[0]).read_text())
    out_dir = Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    fdtd = openEMS(NrTS=int(job["nsteps"]), EndCriteria=0)
    fdtd.SetGaussExcite(job["f0_hz"], job["fc_hz"])
    fdtd.SetBoundaryCond(["PEC"] * 6)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1e-3)
    lx = np.asarray(job["lines_x_mm"], dtype=float)
    ly = np.asarray(job["lines_y_mm"], dtype=float)
    lz = np.asarray(job["lines_z_mm"], dtype=float)
    mesh.AddLine("x", list(lx))
    mesh.AddLine("y", list(ly))
    mesh.AddLine("z", list(lz))

    def snap(lines, v):
        return lines[int(np.argmin(np.abs(lines - v)))]

    sx, sy, sz = (snap(l, v) for l, v in zip((lx, ly, lz), job["src_mm"]))
    sz1 = lz[min(int(np.argmin(np.abs(lz - sz))) + 1, len(lz) - 1)]
    exc = csx.AddExcitation("exc", exc_type=0, exc_val=[0, 0, 1])
    exc.AddBox([sx, sy, sz], [sx, sy, sz1])

    px, py, pz = (snap(l, v) for l, v in zip((lx, ly, lz), job["probe_mm"]))
    pz1 = lz[min(int(np.argmin(np.abs(lz - pz))) + 1, len(lz) - 1)]
    probe = csx.AddProbe("ut_probe", p_type=0)
    probe.AddBox([px, py, pz], [px, py, pz1])

    sim = out_dir / "fdtd"
    sim.mkdir(exist_ok=True)
    fdtd.Run(str(sim), verbose=0, numThreads=4)

    data = np.loadtxt(sim / "ut_probe", comments="%")
    np.savetxt(out_dir / "probe.csv", data[:, :2], delimiter=",",
               header="t_seconds,value")
    print(f"probe samples: {len(data)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
