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
import os
import sys
from pathlib import Path


def _c2pairs(arr):
    import numpy as np

    a = np.asarray(arr)
    return [[float(x.real), float(x.imag)] for x in a]


def _make_ff_msl_port():
    """Orientation-safe MSL port (lazy import: needs openEMS installed).

    Upstream openEMS MSLPort hands its primitives to CSXCAD with the
    caller's coordinate ordering, so an 'upside down' port (strip z above
    reference z) produces per-axis INVERTED boxes for the U probes, the
    excitation, the flat MSL metal plane (also x-inverted for -x ports)
    and the Feed_R lumped element. The engine's handling of inverted
    boxes is undefined; primitives can be silently dropped ('Unused
    primitive' warnings). This subclass rebuilds every primitive with
    per-axis SORTED coordinates; the voltage polarity the inverted
    U-probe box encoded moves into an explicit probe weight
    (upside_down). Everything else (beta/Z_ref math, CalcPort) is
    inherited from upstream.

    Validated by the scratchpad/updown mirror study: a fully mirrored
    canonical microstrip (mesh AND boundary faces mirrored - the ground
    is the PEC z-max face, an earlier version of that harness missed it)
    measures Z0 = 50.38 in both orientations with this port. Two engine
    gotchas documented by the same study: sheet polygons whose elevation
    is not float-EXACTLY a mesh line are silently dropped, as is any
    sheet polygon lying on the outermost mesh line of a non-PEC face.
    """
    import numpy as np
    from CSXCAD.Utilities import CheckNyDir
    from openEMS import ports as op

    def _sorted_box(a, b):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        return np.minimum(a, b), np.maximum(a, b)

    class FfMslPort(op.MSLPort):
        def __init__(self, CSX, port_nr, metal_prop, start, stop,
                     prop_dir, exc_dir, excite=0, **kw):
            op.Port.__init__(self, CSX, port_nr=port_nr, start=start,
                             stop=stop, excite=excite, **kw)
            self.exc_ny = CheckNyDir(exc_dir)
            self.prop_ny = CheckNyDir(prop_dir)
            self.direction = np.sign(stop[self.prop_ny] - start[self.prop_ny])
            self.upside_down = np.sign(stop[self.exc_ny] - start[self.exc_ny])
            if not (self.start != self.stop).all():
                raise Exception('Start must not equal stop coordinate')
            if not self.exc_ny != self.prop_ny:
                raise Exception('Excitation dir must differ from propagation')
            self.feed_shift = kw.get('FeedShift', 0)
            self.measplane_shift = kw.get(
                'MeasPlaneShift',
                0.5 * np.abs(self.start[self.prop_ny]
                             - self.stop[self.prop_ny]))
            self.measplane_pos = (self.start[self.prop_ny]
                                  + self.measplane_shift * self.direction)
            self.feed_R = kw.get('Feed_R', np.inf)

            # strip metal plane at the strip level (sorted: upstream hands
            # an x-inverted flat box for -x ports)
            MSL_start = np.array(self.start)
            MSL_stop = np.array(self.stop)
            MSL_stop[self.exc_ny] = MSL_start[self.exc_ny]
            lo, hi = _sorted_box(MSL_start, MSL_stop)
            metal_prop.AddBox(lo, hi, priority=self.priority)

            mesh = CSX.GetGrid()
            prop_lines = mesh.GetLines(self.prop_ny)
            if not len(prop_lines) > 5:
                raise Exception('At least 5 lines in prop direction required')
            meas_pos_idx = np.argmin(np.abs(prop_lines - self.measplane_pos))
            meas_pos_idx = min(max(meas_pos_idx, 1), len(prop_lines) - 2)
            self.measplane_shift = np.abs(self.start[self.prop_ny]
                                          - prop_lines[meas_pos_idx])
            prope_idx = np.array([meas_pos_idx - 1, meas_pos_idx,
                                  meas_pos_idx + 1], int)
            if self.direction < 0:
                prope_idx = np.flipud(prope_idx)
            u_prope_pos = prop_lines[prope_idx]
            self.U_delta = np.diff(u_prope_pos)
            self.U_filenames = []
            suffix = ['A', 'B', 'C']
            for n, upos in enumerate(u_prope_pos):
                u_start = 0.5 * (self.start + self.stop)
                u_stop = 0.5 * (self.start + self.stop)
                u_start[self.prop_ny] = upos
                u_stop[self.prop_ny] = upos
                u_start[self.exc_ny] = self.start[self.exc_ny]
                u_stop[self.exc_ny] = self.stop[self.exc_ny]
                u_name = self.lbl_temp.format('ut') + suffix[n]
                self.U_filenames.append(u_name)
                # sorted box + explicit weight replaces the inverted box:
                # integral runs low->high; upside_down restores strip->ref
                # polarity so V (and Z0) match the normal orientation
                lo, hi = _sorted_box(u_start, u_stop)
                u_probe = CSX.AddProbe(u_name, p_type=0,
                                       weight=float(self.upside_down))
                u_probe.AddBox(lo, hi)
                self.port_props.append(u_probe)

            i_prope_pos = u_prope_pos[0:2] + np.diff(u_prope_pos) / 2.0
            self.I_delta = np.diff(i_prope_pos)
            self.I_filenames = []
            i_start = np.array(self.start)
            i_stop = np.array(self.stop)
            i_stop[self.exc_ny] = self.start[self.exc_ny]
            for n, ipos in enumerate(i_prope_pos):
                i_start[self.prop_ny] = ipos
                i_stop[self.prop_ny] = ipos
                i_name = self.lbl_temp.format('it') + suffix[n]
                self.I_filenames.append(i_name)
                lo, hi = _sorted_box(i_start, i_stop)
                i_probe = CSX.AddProbe(i_name, p_type=1,
                                       weight=self.direction,
                                       norm_dir=self.prop_ny)
                i_probe.AddBox(lo, hi)
                self.port_props.append(i_probe)

            if excite != 0:
                exc_idx = np.argmin(np.abs(
                    prop_lines - (self.start[self.prop_ny]
                                  + self.feed_shift * self.direction)))
                exc_start = np.array(self.start)
                exc_stop = np.array(self.stop)
                exc_start[self.prop_ny] = prop_lines[exc_idx]
                exc_stop[self.prop_ny] = prop_lines[exc_idx]
                exc_vec = np.zeros(3)
                exc_vec[self.exc_ny] = -1 * self.upside_down * excite
                exc = CSX.AddExcitation(self.lbl_temp.format('excite'),
                                        exc_type=0, exc_val=exc_vec,
                                        delay=self.delay)
                lo, hi = _sorted_box(exc_start, exc_stop)
                exc.AddBox(lo, hi, priority=self.priority)
                self.port_props.append(exc)

            if self.feed_R >= 0 and not np.isinf(self.feed_R):
                R_start = np.array(self.start)
                R_stop = np.array(self.stop)
                R_stop[self.prop_ny] = R_start[self.prop_ny]
                lo, hi = _sorted_box(R_start, R_stop)
                if self.feed_R == 0:
                    metal_prop.AddBox(lo, hi)
                else:
                    lumped_R = CSX.AddLumpedElement(
                        self.lbl_temp.format('resist'), ny=self.exc_ny,
                        caps=True, R=self.feed_R)
                    lumped_R.AddBox(lo, hi)
                    self.port_props.append(lumped_R)

    return FfMslPort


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
            # per-axis sorted (defensive: engine behavior with inverted
            # boxes is undefined; reversed stackups produce them)
            z_lo, z_hi = sorted((z_top, z_bot))
            mat.AddBox([x0, y0, z_lo], [x1, y1, z_hi], priority=1)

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
            if os.environ.get("FF_OEMS_STOCK_MSL"):    # A/B debugging only
                from openEMS.ports import MSLPort as PortCls
                args = (csx,)
            else:
                PortCls = _make_ff_msl_port()
                args = (csx,)
            port = PortCls(
                *args, p.number, pec, list(p.box_min), list(p.box_max),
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
    run_kw = {}
    if os.environ.get("FF_OEMS_DEBUG_PEC"):
        run_kw["debug_pec"] = True
    fdtd.Run(str(sim_path), verbose=verbose, numThreads=threads, **run_kw)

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
        if getattr(port, "beta", None) is not None:
            entry["beta"] = _c2pairs(np.asarray(port.beta))
        if getattr(port, "Z_ref", None) is not None:
            entry["z_ref_engine"] = _c2pairs(np.asarray(port.Z_ref))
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
