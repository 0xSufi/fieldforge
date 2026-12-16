# SPDX-License-Identifier: Apache-2.0
"""Port construction audit (P2-fidelity item 1).

Every garbage-S incident this project has triaged ultimately traced to
a port whose structure silently failed to couple to the copper it was
supposed to measure. This module makes those failures LOUD and cheap:
geometric checks at attach time (before any GPU time is spent) and a
passivity sanity on results.

audit_ports(solver)      -> list of per-port finding dicts (geometric)
audit_s(results)         -> passivity findings from solve results
"""

from __future__ import annotations

import numpy as np


def audit_ports(solver) -> list[dict]:
    """Geometric audit against the ACTUAL rasterized volume.

    solver: FfdtdBoardSolver (its _prepare() output is re-derived; cheap
    relative to any solve). Returns one dict per port:
    {port, ok, checks: {name: bool}, notes: [str]}.
    """
    mat, eps, kap, pcs = solver._prepare()
    m3 = np.asarray(mat)
    pecv = int(np.where(np.asarray(eps) < 0)[0][0])
    lz = np.asarray(solver.lz)
    out = []
    for gp, pc in zip(solver.ports, pcs):
        (mi, mj, fi, fj, k_lo, k_hi, r_norm, dz, fw, paxis, a_loop,
         p0, p1, k0, k1, sign) = pc
        k_tr = int(np.argmin(np.abs(lz - gp.z_lo_mm)))
        k_ref = int(np.argmin(np.abs(lz - gp.z_hi_mm)))
        checks = {}
        notes = []
        checks["feed_on_trace"] = bool(m3[fi, fj, k_tr] == pecv)
        if not checks["feed_on_trace"]:
            notes.append(f"feed column ({fi},{fj}) has no painted "
                         f"trace cell at k={k_tr}")
        checks["reference_present"] = bool(m3[fi, fj, k_ref] == pecv)
        if not checks["reference_present"]:
            notes.append(f"no reference copper under the feed at "
                         f"k={k_ref}")
        if paxis == 0:
            loop_tr = (m3[a_loop, p0:p1 + 1, k_tr] == pecv).any()
        else:
            loop_tr = (m3[p0:p1 + 1, a_loop, k_tr] == pecv).any()
        checks["loop_encloses_trace"] = bool(loop_tr)
        if not loop_tr:
            notes.append("measurement H-loop encloses no painted "
                         "trace cell")
        checks["meas_on_trace"] = bool(m3[mi, mj, k_tr] == pecv)
        if not checks["meas_on_trace"]:
            notes.append(f"measurement plane cell ({mi},{mj}) off the "
                         f"painted trace")
        # column integrity: the resistor column cells must be the
        # resistor material (not overwritten by copper/pour)
        col = m3[fi, fj, k_lo:k_hi]
        checks["resistor_column_intact"] = bool(
            (col != pecv).all() and (col > 0).all())
        if not checks["resistor_column_intact"]:
            notes.append("feed resistor column overwritten "
                         f"(materials {sorted(set(col.tolist()))})")
        if gp.z_lo_mm > gp.z_hi_mm:
            notes.append("inverted orientation (trace on high-z sheet)"
                         " - exercises the V/I flip path")
        ok = all(checks.values())
        out.append({"port": gp.number, "ok": ok, "checks": checks,
                    "notes": notes})
    return out


def audit_time_budget(solver, nsteps, k_transits: float = 4.0) -> dict:
    """Flag time-starved solves BEFORE they run: an electrically long
    net needs several transits of simulated time or the wave never
    reaches the far port (cp_exp_pulse: 93 mm net, dt 2.3e-14 s from
    its 11 um min cell -> 30000 steps = 1.1 transits, S21 read 0.0000;
    at 5 transits S21 = 0.18)."""
    import numpy as np
    t = solver.t
    dt_s = t.dt_seconds
    span_mm = max(float(solver.lx[-1] - solver.lx[0]),
                  float(solver.ly[-1] - solver.ly[0]))
    eps_max = max(float(e) for e in
                  ([l.epsilon_r or 1.0 for l in
                    solver.geometry.stackup.layers
                    if l.epsilon_r] or [4.5]))
    v = 3e11 / np.sqrt(eps_max)          # mm/s
    transit_s = span_mm / v
    need = int(np.ceil(k_transits * transit_s / dt_s))
    if need > 5_000_000:
        raise ValueError(
            f"time-budget audit: {need} steps needed - degenerate "
            f"grid (dt {dt_s:.2e} s vs span {span_mm:.3f} mm); check "
            f"for near-duplicate mesh lines")
    ok = nsteps >= need
    return {"ok": ok, "nsteps": nsteps, "needed": need,
            "transits": round(nsteps * dt_s / transit_s, 2),
            "note": None if ok else (
                f"TIME-STARVED: {nsteps} steps = "
                f"{nsteps * dt_s / transit_s:.1f} transits of the "
                f"{span_mm:.0f} mm span; need >= {need} steps "
                f"({k_transits:.0f} transits) or far ports read zero")}


def audit_s(results: list[dict], tol: float = 1.05) -> list[dict]:
    """Passivity sanity from solve results: flag |S_ii| > tol.

    results: list of solve() dicts (one per excitation, as fed to
    s_matrix). Uses the excited port's own reflection b/a."""
    findings = []
    for res in results:
        exc = res["excited"]
        d = res["ports"][exc]
        with np.errstate(divide="ignore", invalid="ignore"):
            gii = np.abs(d["b"]) / np.maximum(np.abs(d["a"]), 1e-30)
        worst = float(np.nanmax(gii))
        if worst > tol:
            findings.append({
                "port": exc, "max_refl": round(worst, 3),
                "note": f"|S{exc}{exc}| reaches {worst:.2f} > {tol} - "
                        "non-passive port (structure or site defect)"})
    return findings
