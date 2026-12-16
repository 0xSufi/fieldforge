# SPDX-License-Identifier: Apache-2.0
"""P1.2-1 CPML validation scenarios, shared by tests and the report
generator. Every scenario compares an absorbing domain against an
oversized reference whose own wall echoes stay outside the time window,
so the measured residual is CPML reflection alone (plus the float32
cancellation floor).
"""

from __future__ import annotations

import math

import numpy as np

from .cpml import apply_cpml
from .ffdtd import FF3D
from .ffdtd_driver import grid_tables_from_lines


def _pulse(nsteps, t0=70, sp=16):
    t = np.arange(nsteps)
    return (-(t - t0) / sp * np.exp(-(((t - t0) / sp) ** 2))).astype(np.float32)


def _uniform(*dims):
    return grid_tables_from_lines(*[np.arange(float(d)) for d in dims])


def normal_incidence(depth=12):
    """Quasi-1D pulse into x-face CPML; returns worst residual in dB."""
    nx, ns = 600, 1600
    wave = _pulse(ns, t0=80, sp=20)
    tab = _uniform(nx, 4, 4)

    sim = FF3D(nx, 4, 4, periodic=(0, 1, 1))
    sim.set_dt(tab.dt_norm)
    apply_cpml(sim, tab, depths=(depth, depth, 0, 0, 0, 0))
    a = sim.run_probe(ns, (FF3D.EY, nx // 2, 1, 1, wave),
                      (FF3D.EY, nx // 2 + 40, 1, 1))
    sim.close()

    nr = 4000
    ref = FF3D(nr, 4, 4, periodic=(0, 1, 1))
    ref.set_dt(tab.dt_norm)
    b = ref.run_probe(ns, (FF3D.EY, nr // 2, 1, 1, wave),
                      (FF3D.EY, nr // 2 + 40, 1, 1))
    ref.close()
    db = 20 * math.log10(float(np.max(np.abs(a - b)) / np.max(np.abs(b))))
    return {"name": "normal_incidence", "reflection_db": db,
            "pml": a, "ref": b}


def oblique_incidence(depth=12):
    """Cylindrical wave onto x/y CPML; residual vs incidence angle."""
    nx, ny, ns = 240, 640, 700
    wave = _pulse(ns)
    sx, sy = 120, 320
    probes = [(216, 320), (216, 400), (216, 470), (216, 530), (216, 570)]
    tab = _uniform(nx, ny, 4)

    res_pml = []
    for px, py in probes:
        s = FF3D(nx, ny, 4, periodic=(0, 0, 1))
        s.set_dt(tab.dt_norm)
        apply_cpml(s, tab, depths=(depth, depth, depth, depth, 0, 0))
        res_pml.append(s.run_probe(ns, (FF3D.EZ, sx, sy, 1, wave),
                                   (FF3D.EZ, px, py, 1)))
        s.close()

    nr, mr, rx, ry = 1600, 2000, 800, 1000
    angles, dbs = [], []
    for (px, py), a in zip(probes, res_pml):
        r = FF3D(nr, mr, 4, periodic=(0, 0, 1))
        r.set_dt(tab.dt_norm)
        b = r.run_probe(ns, (FF3D.EZ, rx, ry, 1, wave),
                        (FF3D.EZ, rx + (px - sx), ry + (py - sy), 1))
        r.close()
        angles.append(math.degrees(math.atan(abs(py - sy) / (nx - 12 - sx))))
        dbs.append(20 * math.log10(
            float(np.max(np.abs(a - b)) / np.max(np.abs(b)))))
    return {"name": "oblique_incidence", "angles_deg": angles,
            "reflection_db": dbs, "worst_db": max(dbs)}


def _graded_lines(extra_coarse):
    d = [1.0] * 300
    w = 1.0
    for _ in range(30):
        w = min(w * 1.25, 4.0)
        d.append(w)
    d += [4.0] * (12 + extra_coarse)
    return np.concatenate([[0.0], np.cumsum(d)])


def graded_axis(depth=12):
    """CPML on 4x-stretched cells behind a 1.25x graded transition."""
    ns = 900
    wave = _pulse(ns)

    def run(lines, depths):
        tab = grid_tables_from_lines(lines, np.arange(4.0), np.arange(4.0))
        s = FF3D(len(lines), 4, 4, periodic=(0, 1, 1))
        s.set_dt(tab.dt_norm)
        s.set_graded(tab.x.dual, None, None, tab.x.primal, None, None)
        if depths:
            apply_cpml(s, tab, depths=depths)
        out = s.run_probe(ns, (FF3D.EY, 250, 1, 1, wave),
                          (FF3D.EY, 290, 1, 1))
        s.close()
        return out

    a = run(_graded_lines(0), (0, depth, 0, 0, 0, 0))
    b = run(_graded_lines(500), None)
    db = 20 * math.log10(float(np.max(np.abs(a - b)) / np.max(np.abs(b))))
    return {"name": "graded_axis", "reflection_db": db}


def energy_decay(depth=12):
    """64^3 all-face CPML: energy history after a DC-free point pulse.

    The late-time floor is the float32 static residue of the soft source
    (sum(wave) ~ 1e-8 relative), parked at the source cell - not PML
    leakage - so monotonicity is gated above 1e-8 of peak.
    """
    tab = _uniform(64, 64, 64)
    s = FF3D(64, 64, 64)
    s.set_dt(tab.dt_norm)
    apply_cpml(s, tab, depths=(depth,) * 6)
    ns = 150
    wave = _pulse(ns)
    s.step(ns, src=(FF3D.EZ, 32, 32, 32, wave))
    es, ts = [s.energy()], [ns]
    for _ in range(28):
        s.step(50)
        es.append(s.energy())
        ts.append(ts[-1] + 50)
    s.close()
    es = np.array(es)
    peak = float(es.max())
    above = es / peak > 1e-8
    monotone = bool(np.all(np.diff(es[above]) < 0))
    return {"name": "energy_decay", "t": ts, "energy": es.tolist(),
            "final_over_peak": float(es[-1] / peak), "monotone": monotone}


def stripline_termination(depth=12):
    """PEC strip running through x-face CPML (conductor-backed PML)."""
    ns = 1200
    wave = _pulse(ns)

    def run(nx, si, pi, depths):
        ny, nz = 64, 32
        tab = _uniform(nx, ny, nz)
        s = FF3D(nx, ny, nz)
        s.set_dt(tab.dt_norm)
        m = np.zeros((nz, ny, nx), dtype=np.uint8)
        m[15, 28:36, :] = 1
        s.set_materials(m.ravel(), np.array([1.0, -1.0], dtype=np.float32))
        if depths:
            apply_cpml(s, tab, depths=depths)
        out = s.run_probe(ns, (FF3D.EZ, si, 32, 7, wave),
                          (FF3D.EZ, pi, 32, 7))
        s.close()
        return out

    a = run(400, 200, 240, (depth, depth, 0, 0, 0, 0))
    b = run(1600, 800, 840, None)
    db = 20 * math.log10(float(np.max(np.abs(a - b)) / np.max(np.abs(b))))
    return {"name": "stripline_termination", "reflection_db": db,
            "pml": a, "ref": b}
