# SPDX-License-Identifier: Apache-2.0
"""One-command board simulation: the P0 definition-of-done entry point.

    python -m pyff.run_board <board.kicad_pcb> NET [NET ...] \
        [--fmax 10e9] [--ref B.Cu] [--threads 8] [-o outdir]

Opens the board headless, extracts the nets (+GND), clips to the net
region, auto-meshes (zero manual edits), runs one openEMS excitation per
port, and writes:
    outdir/<name>.sNp        Touchstone
    outdir/report.json       run metadata + provenance + gate context
    outdir/sparams.png       |S| plot
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def solve_geometry_openems(geometry, nets: list[str], out_dir: Path,
                           fmax_hz: float, name: str,
                           ref_layer: str | None = None, threads: int = 8,
                           end_criteria_db: float = -40.0,
                           max_timesteps: int = 200_000,
                           progress=print) -> dict:
    """Clipped BoardGeometry -> one openEMS excitation per port.

    The geometry-level entry point (no KiCad): run() extracts and calls
    this; pyff.run_request calls it with geometry the panel already
    extracted. Returns {"results", "ports", "runs", "touchstone"} and
    writes <name>.sNp into out_dir."""
    from dataclasses import replace as _replace

    from .board_sim import (build_board_simspec, ports_from_geometry,
                            require_port_returns)
    from .openems import run_openems
    from .touchstone import write_touchstone

    out_dir.mkdir(parents=True, exist_ok=True)
    ports = ports_from_geometry(geometry, ref_layer=ref_layer, nets=nets)
    if not ports:
        raise RuntimeError("no usable port sites on the selected nets")
    require_port_returns(geometry, ports, nets)
    progress(f"model: {sum(len(c.polygons) for c in geometry.copper)} polys, "
             f"{len(geometry.vias)} vias, {len(ports)} ports")

    results = []
    runs_meta = []
    for p in ports:
        spec = build_board_simspec(geometry, ports, excite_port=p.number,
                                   fmax_hz=fmax_hz, name=name,
                                   refine_nets=nets)
        spec = _replace(spec, end_criteria_db=end_criteria_db,
                        max_timesteps=max_timesteps)
        cells = ((len(spec.grid_x) - 1) * (len(spec.grid_y) - 1)
                 * (len(spec.grid_z) - 1))
        progress(f"solving excitation {p.number}/{len(ports)} "
                 f"({cells / 1e3:.0f}k cells) ...")
        # timeout scales with grid size: corridor-refined boards (diagonal
        # routing) can be 10x the naive cell count
        res = run_openems(spec, out_dir / f"exc{p.number}", threads=threads,
                          timeout_s=max(3600.0, 3600.0 * cells / 4e6))
        results.append(res)
        # engine-side dropped primitives (sheet not exactly on a mesh line,
        # inverted box, off-grid via): silently missing copper - count them
        rlog = out_dir / f"exc{p.number}" / "runner.log"
        n_unused = rlog.read_text().count("Unused primitive") \
            if rlog.exists() else 0
        runs_meta.append({"excite": p.number, "cells": cells,
                          "unused_primitives": n_unused})

    ts = write_touchstone(results, out_dir / f"{name}.s2p", name=name)
    return {"results": results, "ports": ports, "runs": runs_meta,
            "touchstone": ts}


def audit_results(results, fmax_hz: float, runs_meta) -> dict:
    """Self-audit: passivity per excitation column + measured port
    impedances. Non-physical numbers here mean the auto-synthesized ports
    are not calibrated at these sites (e.g. endpoints on pads) - the
    report says so instead of silently shipping bad S-parameters."""
    import numpy as np

    quality: dict = {"columns": {}, "port_z0_ohm": {}, "warnings": []}
    fband = None
    for res in results:
        f = res.freq_hz
        band = (f >= 0.2 * fmax_hz) & (f <= fmax_hz)
        fband = [float(f[band][0]), float(f[band][-1])]
        col = res.s_column()
        psum = np.zeros(band.sum())
        for i, s in col.items():
            psum += np.abs(s[band]) ** 2
        quality["columns"][res.excited_port] = {
            "power_sum_median": float(np.median(psum)),
            "power_sum_max": float(np.max(psum)),
        }
        z = res.ports[res.excited_port].z0
        quality["port_z0_ohm"][res.excited_port] = float(
            np.median(np.abs(z.real[band])))
    quality["band_hz"] = fband
    for n, c in quality["columns"].items():
        if c["power_sum_median"] > 1.5:
            quality["warnings"].append(
                f"excitation {n}: power sum median {c['power_sum_median']:.2f} "
                f"> 1.5 - port calibration at this site is unreliable")
    for n, z in quality["port_z0_ohm"].items():
        if not 5.0 < z < 400.0:
            quality["warnings"].append(
                f"port {n}: measured Z0 {z:.1f} ohm implausible "
                f"(shorted by a crossed plane, or probe box off the trace)")
    n_unused_total = sum(r.get("unused_primitives", 0) for r in runs_meta)
    if n_unused_total:
        quality["warnings"].append(
            f"engine dropped {n_unused_total} primitives across runs "
            f"('Unused primitive' in runner.log) - copper may be missing "
            f"from the model")
    return quality


def _plot(ts: Path, title: str, png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import skrf

    net = skrf.Network(str(ts))
    fig, ax = plt.subplots(figsize=(8, 5))
    for j in range(net.nports):
        for i in range(net.nports):
            ax.plot(net.f / 1e9,
                    20 * np.log10(np.abs(net.s[:, i, j]) + 1e-15),
                    "-" if i == j else "--", lw=1.3,
                    label=f"S{i + 1}{j + 1}")
    ax.set_xlabel("f (GHz)")
    ax.set_ylabel("dB")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncols=4)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(png, dpi=130)


def run(board_path: Path, nets: list[str], out_dir: Path, fmax_hz: float,
        ref_layer: str | None, threads: int, margin_mm: float = 3.0,
        end_criteria_db: float = -40.0, max_timesteps: int = 200_000,
        lossless: bool = False, progress=print) -> dict:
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
    if lossless:
        from dataclasses import replace as _r

        from .model import Stackup

        geometry = _r(geometry, stackup=Stackup(layers=tuple(
            _r(l, loss_tangent=0.0) if l.loss_tangent else l
            for l in geometry.stackup.layers)))
        progress("lossless mode: loss tangents zeroed (calibration audit)")

    ref = ref_layer or "auto(nearest plane)"
    progress(f"stackup: {report.stackup_source}")
    out = solve_geometry_openems(
        geometry, nets, out_dir, fmax_hz, name=board_path.stem,
        ref_layer=ref_layer, threads=threads,
        end_criteria_db=end_criteria_db, max_timesteps=max_timesteps,
        progress=progress)
    ports, runs_meta, ts = out["ports"], out["runs"], out["touchstone"]

    quality = audit_results(out["results"], fmax_hz, runs_meta)
    for w in quality["warnings"]:
        progress(f"WARNING: {w}")

    _plot(ts, f"{board_path.stem}: {', '.join(nets)}",
          out_dir / "sparams.png")

    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "board": str(board_path),
        "nets": nets,
        "fmax_hz": fmax_hz,
        "reference_layer": ref,
        "ports": len(ports),
        "runs": runs_meta,
        "touchstone": ts.name,
        "extraction": {"stackup_source": report.stackup_source,
                       "assumed_fields": report.assumed_fields,
                       "warnings": report.warnings,
                       "counts": report.counts},
        "mesh_policy": "auto graded grid, 1/3-2/3 edge snap on signal nets, "
                       "smoothness<=1.5, net-region cutout, zero manual edits",
        "convergence": {"end_criteria_db": end_criteria_db,
                        "max_timesteps": max_timesteps},
        "quality": quality,
    }
    (out_dir / "report.json").write_text(json.dumps(meta, indent=2) + "\n")
    progress(f"wrote {ts} + report.json + sparams.png")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("board", type=Path)
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--fmax", type=float, default=10e9)
    ap.add_argument("--ref", default=None, help="reference plane layer")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--end-db", type=float, default=-40.0,
                    help="energy end criteria (dB); -30 for quick looks")
    ap.add_argument("--max-ts", type=int, default=200_000)
    ap.add_argument("--lossless", action="store_true",
                    help="zero loss tangents (port calibration audits)")
    ap.add_argument("-o", "--out", type=Path, default=Path("ff_out"))
    args = ap.parse_args(argv)
    run(args.board, args.nets, args.out, args.fmax, args.ref, args.threads,
        args.margin, end_criteria_db=args.end_db, max_timesteps=args.max_ts,
        lossless=args.lossless)
    return 0


if __name__ == "__main__":
    sys.exit(main())
