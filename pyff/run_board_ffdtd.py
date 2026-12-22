# SPDX-License-Identifier: Apache-2.0
"""Board-to-S-parameters through the ffdtd GPU engine (P1.2-7).

Mirrors run_board.run() but solves with FfdtdBoardSolver instead of
openEMS, on the IDENTICAL SimSpec-baked mesh. New file so the ports
lane's run_board.py stays untouched; the --engine flag merge is a
5-line follow-up once both sessions converge (COORDINATION.md).

Usage:
    python3 -m pyff.run_board_ffdtd BOARD NET [NET...] --fmax 6e9 \
        --out outdir [--nsteps CAP] [--compare-s4p ref.s4p]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def gpu_ports_from_spec(spec):
    """SimSpec MslPorts -> GpuPorts (same sites, GPU V/I instrument)."""
    from .ffdtd_solver import GpuPort
    out = []
    for p in spec.ports:
        (x0, y0, z0), (x1, y1, z1) = p.box_min, p.box_max
        if p.prop_dir == "x":
            x, y = x0, (y0 + y1) / 2
            width = abs(y1 - y0)
            direction = "+x" if x1 > x0 else "-x"
        else:
            x, y = (x0 + x1) / 2, y0
            width = abs(x1 - x0)
            direction = "+y" if y1 > y0 else "-y"
        out.append(GpuPort(p.number, x, y, z0, z1, direction=direction,
                           width_mm=width))
    return out


# Air between the board mesh and the absorber, in free-space wavelengths
# at f_max, and the cells the absorber gets - both OUTSIDE the board mesh.
# The exact air distance is uncritical (0 to 1 wavelength agree to 1e-4 in
# S, validation/reports/p42_fdtd_open.json); on the board itself the
# absorber costs 0.01-0.02.
AIR_WAVELENGTHS = 1.0 / 12.0
ABSORBER_CELLS = 10
END_DB = -70.0            # ring-down that ends a run
MAX_STEPS = 1_000_000     # cap per excitation (bridge3090 pair: 677k)


def open_grid(spec, air_wavelengths=AIR_WAVELENGTHS,
              n_absorber=ABSORBER_CELLS):
    """(lx, ly, lz) of a board SimSpec with air and room for the CPML
    added outside it; the board's own mesh lines are kept exactly."""
    from .mesh import open_boundary_lines
    air_mm = air_wavelengths * 299.792458e9 / spec.fmax_hz
    return [open_boundary_lines(ax, air_mm, n_absorber)
            for ax in (spec.grid_x, spec.grid_y, spec.grid_z)]


def line_probe(geometry, number, x_mm, y_mm, layer, ref_layer,
               direction, width_mm):
    """A place to measure a line from inside: two passive planes on the
    trace at (x_mm, y_mm) of layer, toward direction, against ref_layer.
    Nothing is put into the board. number: above the port numbers and
    below pyff.port_planes.PROBE."""
    from .ffdtd_solver import GpuPort
    z = geometry.stackup.copper_sheet_z_nm
    return GpuPort(number, x_mm, y_mm, z(layer) / 1e6, z(ref_layer) / 1e6,
                   direction=direction, width_mm=width_mm, probe=True)


def _with_planes(geometry, grid, gports, fmax_hz, probes=()):
    """(planes, ports to solve with, probe planes): pyff.port_planes on
    this board; line probes (line_probe) planned the same way, apart."""
    from .ffdtd_driver import grid_tables_from_lines
    from .ffdtd_solver import rasterize_materials
    from .port_planes import (MAX_PORT_ENTRIES, plan, plan_probes,
                              with_planes)
    mat, _eps, _kap = rasterize_materials(
        geometry, grid_tables_from_lines(*grid), *grid,
        loss_f0_hz=0.5 * fmax_hz)
    mat = np.asarray(mat)
    planes = plan(gports, mat, *grid)
    pplanes = plan_probes(list(probes), mat, *grid) if probes else []
    solve = with_planes(gports, planes) + with_planes(list(probes), pplanes)
    if len(solve) > MAX_PORT_ENTRIES:
        raise ValueError(f"{len(solve)} measuring planes, the engine "
                         f"takes {MAX_PORT_ENTRIES}: fewer line probes")
    return planes, solve, pplanes


def _s_at_ports(solver, results, planes, fmax_hz):
    """(freq, S, port-plane report) referred to the feed-side plane."""
    from .port_planes import s_matrix_at_ports
    t = getattr(solver, "helper", solver).t
    return s_matrix_at_ports(results, planes, t.dt_seconds,
                             (0.2 * fmax_hz, fmax_hz))


def _ring_down(results):
    """Report block: steps run and level reached per excitation."""
    return {"steps": [r["steps"] for r in results],
            "end_db": [r["end_db"] for r in results],
            "rung_down": all(r["rung_down"] for r in results),
            "source_done": all(r["source_done"] for r in results)}


def solve_geometry_ffdtd(geometry, nets: list[str], out_dir: Path,
                         fmax_hz: float, name: str, ref_layer=None,
                         nsteps=MAX_STEPS, end_db=END_DB,
                         progress=print, line_probes=()) -> dict:
    """Clipped BoardGeometry -> S-parameters through the GPU engine.

    Each excitation runs until the ports have rung down to end_db,
    nsteps at most; meta["ring_down"] says which it was.

    The geometry-level entry point (no KiCad): run_ffdtd extracts and
    calls this; pyff.run_request calls it with geometry the panel
    already extracted. Writes <name>-ffdtd.sNp + report-ffdtd.json.

    line_probes (line_probe): lines measured from inside as well, in
    meta["line_probes"] - for a line whose ports sit past vias or
    other discontinuities, where the port planes cannot read it."""
    from .board_sim import (build_board_simspec, ports_from_geometry,
                            require_port_returns)
    from .ffdtd_solver import FfdtdBoardSolver

    out_dir.mkdir(parents=True, exist_ok=True)
    bports = ports_from_geometry(geometry, ref_layer=ref_layer, nets=nets)
    if not bports:
        raise RuntimeError("no usable port sites")
    require_port_returns(geometry, bports, nets)
    spec = build_board_simspec(geometry, bports, excite_port=bports[0].number,
                               fmax_hz=fmax_hz, name=name,
                               refine_nets=nets, pin_edges=False)
    lx, ly, lz = open_grid(spec)
    cells = (len(lx) - 1) * (len(ly) - 1) * (len(lz) - 1)
    progress(f"mesh: {len(lx)}x{len(ly)}x{len(lz)} = "
             f"{cells / 1e6:.2f} Mcells (air + absorber outside the "
             f"board included), {len(bports)} ports")
    planes, gports, pplanes = _with_planes(
        geometry, (lx, ly, lz), gpu_ports_from_spec(spec), fmax_hz,
        line_probes)
    solver = FfdtdBoardSolver(geometry, lx, ly, lz, gports,
                              fmax_hz=fmax_hz, cpml_depth=ABSORBER_CELLS)
    progress(f"at least {solver.source_steps()} steps per excitation "
             f"(the source pulse), {nsteps} at most; "
             f"time step {solver.t.dt_seconds * 1e15:.1f} fs")
    t0 = time.time()
    results = []
    for p in bports:
        progress(f"ffdtd excitation {p.number}/{len(bports)} ...")
        r = solver.solve(excite=p.number, nsteps=nsteps, end_db=end_db)
        progress(f"  {r['steps']} steps, ports at {r['end_db']:.0f} dB"
                 + ("" if r["rung_down"] else
                    f" - NOT rung down to {end_db:g} dB"))
        results.append(r)
    wall = time.time() - t0
    freq, s, at = _s_at_ports(solver, results, planes, fmax_hz)
    probed = {}
    if pplanes:
        from .port_planes import line_constants
        probed = line_constants(
            results, pplanes, getattr(solver, "helper", solver).t.dt_seconds,
            (0.2 * fmax_hz, fmax_hz))

    from mom.touchstone import write_touchstone
    ts = out_dir / f"{name}-ffdtd.s{len(bports)}p"
    write_touchstone(ts, freq, list(s),
                     comments=[f"FieldForge {name}-ffdtd"])
    meta = {"nets": nets, "fmax_hz": fmax_hz,
            "engine": "ffdtd", "cells": cells, "nsteps": nsteps,
            "ring_down": _ring_down(results), "port_planes": at,
            # ports between two planes of one net: where the planes are
            # joined behind the feed (ffdtd_solver._tie_planes)
            "plane_ties": {str(k): v for k, v in getattr(
                getattr(solver, "helper", solver), "plane_ties",
                {}).items()},
            "line_probes": {str(k): v for k, v in probed.items()},
            "ports": len(bports), "wallclock_s": round(wall, 1),
            "touchstone": ts.name}
    progress(f"ffdtd total {wall:.0f}s -> {ts.name}")
    return {"freq": freq, "s": s, "meta": meta, "touchstone": ts}


def run_ffdtd(board_path: Path, nets: list[str], out_dir: Path,
              fmax_hz: float, ref_layer=None, margin_mm=3.0,
              nsteps=MAX_STEPS, progress=print) -> dict:
    from .board_sim import clip_geometry
    from .extract import extract_geometry
    from .kicad_session import headless_board

    out_dir.mkdir(parents=True, exist_ok=True)
    progress(f"extracting {', '.join(nets)} from {board_path.name} ...")
    extra = [n for n in ("GND",) if n not in nets]
    with headless_board(board_path) as (kicad, board):
        geometry, report = extract_geometry(board, nets + extra,
                                            board_path=str(board_path))
    geometry = clip_geometry(geometry, nets, margin_mm=margin_mm)
    out = solve_geometry_ffdtd(geometry, nets, out_dir, fmax_hz,
                               name=board_path.stem, ref_layer=ref_layer,
                               nsteps=nsteps, progress=progress)
    meta = {"board": str(board_path), **out["meta"]}
    (out_dir / "report-ffdtd.json").write_text(json.dumps(meta, indent=2))
    return {"freq": out["freq"], "s": out["s"], "meta": meta}


def compare_to_reference(freq, s, ref_s4p: Path, out_dir: Path,
                         band_hi_hz=3e9, progress=print) -> dict:
    """|S| dB comparison against the openEMS reference touchstone over
    the GPU-port validated band (see p12_canon note)."""
    import skrf
    ref = skrf.Network(str(ref_s4p))
    band = (freq >= max(5e8, ref.f.min())) & (freq <= band_hi_hz)
    fr = freq[band]
    n = s.shape[1]
    worst = {}
    for j in range(n):
        for i in range(n):
            a = 20 * np.log10(np.abs(s[band, i, j]) + 1e-15)
            b = np.interp(fr, ref.f,
                          20 * np.log10(np.abs(ref.s[:, i, j]) + 1e-15))
            live = (a > -40) | (b > -40)
            if live.any():
                worst[f"S{i + 1}{j + 1}"] = float(
                    np.max(np.abs(a[live] - b[live])))
    out = {"band_hz": [5e8, band_hi_hz], "worst_dS_db": worst,
           "max_dS_db": max(worst.values())}
    progress(f"vs reference: max |dS| {out['max_dS_db']:.2f} dB "
             f"(entries > -40 dB, {fr[0] / 1e9:.1f}-{fr[-1] / 1e9:.1f} GHz)")
    (out_dir / "compare-ffdtd-vs-ref.json").write_text(
        json.dumps(out, indent=2))
    return out


def run_from_simspec(spec_path: Path, out_dir: Path, nsteps=None,
                     progress=print, engine="single") -> dict:
    """Two-stage mode: KiCad extraction happens on the dev box (CPU),
    the solve runs wherever the GPU is (server) from the SimSpec JSON
    (geometry + baked grids + ports are all embedded).
    engine="dual" runs DualBoardSolver (2 GPUs, z-split, NVLink).

    nsteps: the cap on a single-GPU run, which stops by itself once
    rung down; the dual driver has no such stop and runs exactly nsteps
    (default 40000 - check the ring before trusting sharp features)."""
    from .ffdtd_solver import FfdtdBoardSolver
    from .simspec import SimSpec

    spec = SimSpec.from_json(spec_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    lx, ly, lz = open_grid(spec)
    cells = (len(lx) - 1) * (len(ly) - 1) * (len(lz) - 1)
    progress(f"simspec {spec.name}: {cells / 1e6:.2f} Mcells, "
             f"{len(spec.ports)} ports, engine {engine}")
    planes, gports, _ = _with_planes(spec.geometry, (lx, ly, lz),
                                     gpu_ports_from_spec(spec),
                                     spec.fmax_hz)
    if engine == "dual":
        from .dual_board import DualBoardSolver
        solver = DualBoardSolver(spec.geometry, lx, ly, lz, gports,
                                 fmax_hz=spec.fmax_hz,
                                 cpml_depth=ABSORBER_CELLS)
        nsteps, stop = nsteps or 40000, {}
    else:
        solver = FfdtdBoardSolver(spec.geometry, lx, ly, lz, gports,
                                  fmax_hz=spec.fmax_hz,
                                  cpml_depth=ABSORBER_CELLS)
        nsteps, stop = nsteps or MAX_STEPS, {"end_db": END_DB}
    t0 = time.time()
    results = [solver.solve(excite=p.number, nsteps=nsteps, **stop)
               for p in spec.ports]
    wall = time.time() - t0
    freq, s, at = _s_at_ports(solver, results, planes, spec.fmax_hz)
    from mom.touchstone import write_touchstone
    ts = out_dir / f"{spec.name}-ffdtd.s{len(spec.ports)}p"
    write_touchstone(ts, freq, list(s),
                     comments=[f"FieldForge {spec.name}-ffdtd"])
    meta = {"engine": f"ffdtd-{engine}", "cells": cells,
            "z_pad_planes": getattr(solver, "z_pad_planes", 0), "nsteps": nsteps,
            "ring_down": _ring_down(results) if stop else None,
            "port_planes": at,
            "ports": len(spec.ports), "wallclock_s": round(wall, 1),
            "touchstone": ts.name, "simspec": str(spec_path)}
    (out_dir / "report-ffdtd.json").write_text(json.dumps(meta, indent=2))
    progress(f"ffdtd total {wall:.0f}s -> {ts.name}")
    return {"freq": freq, "s": s, "meta": meta}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("board", type=Path)
    ap.add_argument("nets", nargs="*")
    ap.add_argument("--fmax", type=float, default=6e9)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nsteps", type=int, default=None,
                    help="cap on steps per excitation; runs stop by "
                         f"themselves at {END_DB:g} dB ring-down "
                         f"(default {MAX_STEPS}; --engine dual has no "
                         "such stop and runs exactly this, default "
                         "40000)")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--compare-s4p", type=Path, default=None)
    ap.add_argument("--from-simspec", action="store_true",
                    help="BOARD is a simspec.json; solve only")
    ap.add_argument("--engine", choices=("single", "dual"),
                    default="single")
    a = ap.parse_args(argv)
    if a.from_simspec:
        r = run_from_simspec(a.board, a.out, nsteps=a.nsteps,
                             engine=a.engine)
    else:
        r = run_ffdtd(a.board, a.nets, a.out, a.fmax, ref_layer=a.ref,
                      nsteps=a.nsteps or MAX_STEPS)
    if a.compare_s4p:
        compare_to_reference(r["freq"], r["s"], a.compare_s4p, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
