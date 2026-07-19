# SPDX-License-Identifier: GPL-3.0-or-later
"""openEMS runner: SimSpec JSON -> FDTD run -> per-port spectra JSON.

This file is licensed GPL-3.0-or-later (it imports the GPL-3 openEMS/CSXCAD
Python bindings) and is deliberately a *thin translator*: all modeling
intelligence lives on the Apache-2.0 side (pyff.simspec / pyff.canonical /
pyff.openems). It must only ever run as a subprocess:

    python -m pyff.solvers.openems_runner spec.json outdir [--threads N]

Outputs outdir/result.json:
    {freq_hz: [...], ports: {"1": {uf_inc: [[re,im]...], uf_ref, uf_tot,
                                    if_tot, z0: [[re,im]...]}, ...},
     excited_port: n, timesteps_run: int, energy_db: float}
"""

import argparse
import json
import sys
from pathlib import Path


def _c2pairs(arr):
    import numpy as np

    a = np.asarray(arr)
    return [[float(x.real), float(x.imag)] for x in a]


def build_and_run(spec, out_dir: Path, threads: int = 0, verbose: int = 0) -> dict:
    import numpy as np
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.physical_constants import EPS0

    g = spec.geometry
    NM = 1e6  # nm per mm

    end_lin = 10.0 ** (spec.end_criteria_db / 10.0)
    fdtd = openEMS(NrTS=spec.max_timesteps, EndCriteria=end_lin)
    f0 = spec.f0_hz if spec.f0_hz else spec.fmax_hz / 2.0
    fc = spec.fmax_hz - f0
    fdtd.SetGaussExcite(f0, fc)
    fdtd.SetBoundaryCond(list(spec.boundaries))

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1e-3)  # mm
    mesh.AddLine("x", spec.grid_x)
    mesh.AddLine("y", spec.grid_y)
    mesh.AddLine("z", spec.grid_z)

    # --- dielectrics: one box per stackup dielectric layer, spanning the grid
    x0, x1 = spec.grid_x[0], spec.grid_x[-1]
    y0, y1 = spec.grid_y[0], spec.grid_y[-1]
    n_diel = 0
    z_at = {}
    for layer in g.stackup.layers:
        z_top, z_bot = (v / NM for v in g.stackup.z_span_nm(layer.name))
        z_at[layer.name] = (z_top, z_bot)
        if layer.role.value in ("core", "prepreg") and layer.thickness_nm > 0:
            n_diel += 1
            er = layer.epsilon_r or 1.0
            tand = layer.loss_tangent or 0.0
            # conductivity representation of tanD is exact at one frequency
            # only; reference the *band center* fmax/2, not the excitation
            # center (kappa at f0=0.55 fmax made 1 GHz loss ~10x too high on
            # a 20 GHz run - caught by the gerber2ems cross-check)
            f_loss_ref = spec.fmax_hz / 2.0
            kappa = tand * 2 * np.pi * f_loss_ref * EPS0 * er
            mat = csx.AddMaterial(f"diel_{n_diel}_{layer.name}".replace(" ", "_"),
                                  epsilon=er, kappa=kappa)
            mat.AddBox([x0, y0, z_top], [x1, y1, z_bot], priority=1)

    # --- copper: zero-thickness PEC sheets at the copper/dielectric interface
    pec = csx.AddMetal("copper")
    hole_needed = any(p.holes for c in g.copper for p in c.polygons)
    puncher = None
    if hole_needed:
        # holes override the PEC sheet with the local dielectric at higher prio
        puncher = csx.AddMaterial("hole_punch", epsilon=1.0)

    for c in g.copper:
        z_sheet = g.stackup.copper_sheet_z_nm(c.layer_name) / NM
        for p in c.polygons:
            xs = [v[0] / NM for v in p.outline]
            ys = [v[1] / NM for v in p.outline]
            pec.AddPolygon([xs, ys], "z", z_sheet, priority=10)
            for h in p.holes:
                hxs = [v[0] / NM for v in h]
                hys = [v[1] / NM for v in h]
                puncher.AddPolygon([hxs, hys], "z", z_sheet, priority=20)

    # --- vias: PEC cylinders (barrel radius = mean of drill and pad radius)
    for v in g.vias:
        z1 = z_at[v.from_layer][0]
        z2 = z_at[v.to_layer][1]
        r = (v.drill_nm / 2 + v.diameter_nm / 2) / 2 / NM
        pec.AddCylinder([v.x_nm / NM, v.y_nm / NM, z1],
                        [v.x_nm / NM, v.y_nm / NM, z2], r, priority=10)

    # --- ports
    ports = []
    excited = None
    for p in spec.ports:
        if p.kind == "msl":
            kw = {}
            if getattr(p, "feed_r_ohm", None):
                kw["Feed_R"] = p.feed_r_ohm
            else:
                kw["FeedShift"] = p.feed_shift_mm
                kw["MeasPlaneShift"] = p.meas_shift_mm
            port = fdtd.AddMSLPort(
                p.number, pec, list(p.box_min), list(p.box_max),
                p.prop_dir, p.exc_dir,
                excite=-1 if p.excite else 0,
                priority=10, **kw)
        elif p.kind == "lumped":
            port = fdtd.AddLumpedPort(
                p.number, p.impedance_ohm, list(p.box_min), list(p.box_max),
                p.exc_dir, excite=1.0 if p.excite else 0.0, priority=30)
        else:
            raise ValueError(f"unknown port kind {p.kind}")
        ports.append((p.number, port))
        if p.excite:
            excited = p.number

    sim_path = out_dir / "fdtd"
    sim_path.mkdir(parents=True, exist_ok=True)
    csx.Write2XML(str(out_dir / "model.xml"))
    fdtd.Run(str(sim_path), verbose=verbose, numThreads=threads)

    freq = np.linspace(max(spec.fmax_hz / spec.nrfreq, 1e6), spec.fmax_hz,
                       spec.nrfreq)
    result = {"freq_hz": [float(f) for f in freq], "ports": {},
              "excited_port": excited}
    for number, port in ports:
        port.CalcPort(str(sim_path), freq)
        entry = {
            "uf_inc": _c2pairs(port.uf_inc),
            "uf_ref": _c2pairs(port.uf_ref),
            "uf_tot": _c2pairs(port.uf_tot),
            "if_tot": _c2pairs(port.if_tot),
        }
        z0 = np.asarray(port.uf_tot) / np.asarray(port.if_tot)
        entry["z0"] = _c2pairs(z0)
        result["ports"][str(number)] = entry
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec")
    ap.add_argument("out_dir")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--verbose", type=int, default=0)
    args = ap.parse_args(argv)

    from pyff.simspec import SimSpec  # Apache code imported by GPL code: fine

    spec = SimSpec.from_json(Path(args.spec))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = build_and_run(spec, out_dir, threads=args.threads,
                           verbose=args.verbose)
    (out_dir / "result.json").write_text(json.dumps(result) + "\n")
    print(f"openems_runner: wrote {out_dir / 'result.json'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
