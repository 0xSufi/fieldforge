# SPDX-License-Identifier: Apache-2.0
"""FieldForge MoM product loop (M3.9): ONE command from a KiCad
board (or a banked BoardGeometry cache) to a Touchstone file.

  python -m mom board.kicad_pcb --nets NET1,NET2 --band 0.5:4
  python -m mom geoms.ffgeo.json.gz --name jetson_can --band 0.5:4

Pipeline: extract (or cache load) -> board_to_mom_ml -> interior
via-gap ports -> adaptive band synthesis (absweep vector-fit
model, M3.8) -> <name>.sNp + <name>.report.json. Single-frequency
mode (--band 2:2 or --points 1) solves one point and writes a
one-line Touchstone - the gauntlet-v5 regression path.

Extraction needs the KiCad IPC session (dev box); the geometry
cache (pyff.geomcache, versioned JSON) decouples solves from KiCad,
so band sweeps can run on the GPU rig against banked geometry."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def _parse_band(s):
    a, _, b = s.partition(":")
    f0 = float(a) * 1e9
    f1 = float(b) * 1e9 if b else f0
    if f1 < f0:
        raise SystemExit(f"bad --band {s!r}: f1 < f0")
    return f0, f1


def _load_geometry(inp, name, nets, margin_mm):
    from pyff.geomcache import (GeometryCacheError, is_cache_path,
                                load_geometry_cache)
    if inp.suffix.lower() in (".pkl", ".pickle"):
        raise SystemExit(
            f"{inp}: pickle caches are no longer read (a pickle "
            "runs code on load). Convert once:\n"
            f"  python -m mom.migrate_cache {inp}\n"
            "then pass the .ffgeo.json.gz it writes.")
    if is_cache_path(inp):
        try:
            cache = load_geometry_cache(inp)
        except GeometryCacheError as e:
            raise SystemExit(str(e))
        if name is None:
            if len(cache) == 1:
                name = next(iter(cache))
            else:
                raise SystemExit(
                    f"--name required; cache holds "
                    f"{sorted(cache)}")
        if name not in cache:
            raise SystemExit(f"{name!r} not in cache "
                             f"{sorted(cache)}")
        return cache[name], name
    if inp.suffix == ".kicad_pcb":
        if not nets:
            raise SystemExit("--nets required for .kicad_pcb "
                             "extraction")
        from pyff.board_sim import clip_geometry
        from pyff.extract import extract_geometry
        from pyff.kicad_session import headless_board
        with headless_board(inp) as (_kicad, b):
            g, _ = extract_geometry(b, list(nets) + ["GND"],
                                    board_path=str(inp))
        g = clip_geometry(g, list(nets), margin_mm=margin_mm)
        return g, name or inp.stem
    raise SystemExit(f"unsupported input {inp.name!r} (.kicad_pcb "
                     "or a .ffgeo.json[.gz] geometry cache)")


def _quality(s_list):
    sv = max(float(np.linalg.svd(s, compute_uv=False)[0])
             for s in s_list)
    rec = max((float(np.max(np.abs(s - s.T)))
               for s in s_list if s.shape[0] > 1), default=0.0)
    return sv, rec


def build_parser():
    ap = argparse.ArgumentParser(
        prog="python -m mom",
        description="FieldForge shielded-MoM: KiCad board -> "
                    "Touchstone")
    ap.add_argument("input", type=Path,
                    help=".kicad_pcb or a geometry cache "
                         "(.ffgeo.json[.gz], see pyff.geomcache)")
    ap.add_argument("--name", help="cache entry / output stem")
    ap.add_argument("--nets", default="",
                    help="comma-separated net names (extraction)")
    ap.add_argument("--band", default="2:2",
                    help="f0:f1 in GHz (f0==f1 -> single point)")
    ap.add_argument("--points", type=int, default=12,
                    help="max adaptive solve points")
    ap.add_argument("--solver", choices=("dense", "spectral"),
                    default="dense",
                    help="spectral = matrix-free bordered FGMRES "
                         "(p40 K5: above the dense VRAM ceiling; "
                         "composes with loss since K3). GPU via "
                         "--gpu as usual")
    ap.add_argument("--sweep", choices=("auto", "linear"),
                    default="auto",
                    help="auto = absweep fit with linear fallback; "
                         "linear = straight to --points linear "
                         "solves (resonance-dense Ka bands where "
                         "the rational fit cannot converge - p40)")
    ap.add_argument("--tol-db", type=float, default=0.05)
    ap.add_argument("--grid", type=int, default=201,
                    help="model sample points written to the .sNp")
    ap.add_argument("--loss", nargs="?", const="5.8e7",
                    default="5.8e7:0.02", metavar="SIGMA[:TAND]",
                    help="conductor sigma S/m and tan_d. ON BY "
                         "DEFAULT since p40 K1 (copper 5.8e7, "
                         "tan_d 0.02); '--loss off' restores the "
                         "lossless PEC solver")
    ap.add_argument("--debye", action="store_true",
                    help="Djordjevic wideband-Debye eps(f) per "
                         "dielectric layer, pinned to (layer Dk, "
                         "tan_d) at 1 GHz - per-frequency stack "
                         "rebuild (p40 K1)")
    ap.add_argument("--roughness", default=None,
                    metavar="MODEL:PARAM",
                    help="conductor roughness K(f) on Zs: "
                         "hammerstad:RQ_UM or huray:R_UM[:SR] "
                         "(p40 K1; needs conductor loss on)")
    ap.add_argument("--via-stub", choices=("on", "off"),
                    default="off",
                    help="p40 K4: analytic residual through-stub + "
                         "antipad shunt at truncation ports. "
                         "DEFAULT OFF: the composite with the "
                         "one-cell via-port kernel is CONVICTED at "
                         "Ka (p40_ka.json k4 - port branch ~950 pH "
                         "vs ~17 pH physical; notch 40 vs 25.5 "
                         "GHz). Descriptors still recorded in "
                         "meta; flip on only for experiments")
    ap.add_argument("--aspect", type=float, default=1.0,
                    metavar="N",
                    help="cells N times longer ALONG an axis-aligned "
                         "route than across it: same DOF budget buys "
                         "N times the resolution across the trace, "
                         "which is what sets the Z0 error (~ +8.6%%/"
                         "cells across). Ignored, with a message, "
                         "when the route is not axis-aligned. "
                         "Default 1 (square cells)")
    ap.add_argument("--thick", action="store_true",
                    help="multi-sheet thick metal from stackup "
                         "copper thickness (M3.9 item 2)")
    ap.add_argument("--edge", action="store_true",
                    help="M3.8 edge-singular basis (BLOCKED: does "
                         "not compose with interior via ports - "
                         "p39_diff.json edge_product)")
    ap.add_argument("--gpu", choices=("auto", "on", "off"),
                    default="auto")
    ap.add_argument("--cells-per-w", type=int, default=8)
    ap.add_argument("--dx-mm", type=float, default=None)
    ap.add_argument("--pour-mode", default="mask",
                    choices=("mask", "drop"))
    ap.add_argument("--level-pick", default="deepest",
                    choices=("deepest", "area"),
                    help="sandwich group choice: 'deepest' = "
                         "banked M3.3 heuristic; 'area' = most "
                         "signal copper (pad-stack boards)")
    ap.add_argument("--diff", metavar="NETP,NETN",
                    help="treat the two named nets as a coupled "
                         "pair: also write <name>_mm.sNp mixed-"
                         "mode S ([d1..dK c1..cK]; DD ref 100, "
                         "CC ref 25 ohm)")
    # 9000 = the board_to_mom_ml default the banked gauntlet used
    # (the DOF estimator under-counts pour-fallback boards, so a
    # higher cap can explode: 423k DOFs at 35000 on cp_exp_pulse)
    ap.add_argument("--dense-cap", type=int, default=9000)
    ap.add_argument("--margin-mm", type=float, default=3.0)
    ap.add_argument("--force", action="store_true",
                    help="bypass the dense-size ceiling guard")
    ap.add_argument("--no-cache", action="store_true",
                    help="skip the bridge model cache")
    ap.add_argument("--plot", action="store_true",
                    help="render Smith chart + |S| dB panels "
                         "to <name>.png (needs matplotlib)")
    ap.add_argument("--out", type=Path, default=Path("."))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    t_all = time.time()
    nets = [n for n in args.nets.split(",") if n]
    g, name = _load_geometry(args.input, args.name, nets,
                             args.margin_mm)
    solve_geometry(g, name, args, t_all=t_all)
    return 0


def solve_geometry(g, name, args, t_all=None):
    """BoardGeometry -> <name>.sNp + <name>.report.json in args.out;
    returns the report dict. `args` is a build_parser() namespace
    (the `input`/`name`/`nets`/`margin_mm` fields are not read here),
    so library callers - pyff.run_request - get exactly the CLI's
    behavior: build_parser().parse_args([...]) then this.

    Stages: _bridge_model (geometry -> cached MoM model),
    _apply_materials, _check_size, _select_gpu, _Oracle (one solve),
    _validity, _sweep (single / linear / adaptive band), then the
    writers (_write_mixed_mode, _write_report)."""
    if t_all is None:
        t_all = time.time()
    f0, f1 = _parse_band(args.band)
    sigma, tan_d = _parse_loss(args.loss)
    model = _bridge_model(g, name, args, sigma, tan_d)
    stack_fn = _apply_materials(model, args, sigma, tan_d)
    npo = _check_size(model, args)
    gpu = _select_gpu(args.gpu)
    if args.edge:
        raise SystemExit(
            "--edge is blocked: the edge basis does not compose "
            "with interior via ports (convicted with numbers in "
            "validation/reports/p39_diff.json edge_product; fix "
            "= edge-subspace via-junction columns, queued)")
    oracle = _Oracle(model, args, tan_d, stack_fn, npo)

    args.out.mkdir(parents=True, exist_ok=True)
    validity = _validity(model, f0, f1)
    freqs_out, s_out, band_mode, fit_sv, info = _sweep(
        oracle, args, f0, f1)

    sv, rec = _quality(s_out)
    from .touchstone import write_touchstone
    ts = args.out / f"{name}.s{s_out[0].shape[0]}p"
    write_touchstone(
        ts, freqs_out, s_out,
        comments=[f"FieldForge M3.9 {name}",
                  f"band {f0 / 1e9:g}:{f1 / 1e9:g} GHz, "
                  f"solved at " + " ".join(
                      f"{f / 1e9:.4f}" for f in oracle.solved)])
    diff = None
    if args.diff:
        diff = _write_mixed_mode(model, args, name, freqs_out, s_out)
    png = None
    if args.plot:
        try:
            from .plot import plot_touchstone
            png = plot_touchstone([ts])
        except ImportError:
            print("--plot skipped: matplotlib not installed",
                  file=sys.stderr)
    report = {
        "name": name, "n_ports": npo,
        "diff": diff,
        "plot": png.name if png else None,
        "n_dofs": int(model.rz.n),
        "grid": {k: model.meta[k] for k in
                 ("nx", "ny", "dx_mm", "dy_mm", "mode", "levels")
                 if k in model.meta},
        "iports": [list(map(int, p[:3])) + [p[3]]
                   for p in model.meta["iports"]],
        "band_ghz": [f0 / 1e9, f1 / 1e9],
        "solved_ghz": [round(f / 1e9, 6) for f in oracle.solved],
        "solve_walls_s": oracle.walls,
        "gpu": gpu,
        "sigma": sigma, "tan_d": tan_d,
        "debye": bool(args.debye),
        "roughness": args.roughness,
        "via_stub": {"applied": bool(oracle.use_stubs),
                     "n_stub_ports": oracle.n_stubs,
                     "antipad_clear_mm":
                     model.meta.get("antipad_clear_mm")},
        "thick": bool(args.thick),
        "edge": bool(args.edge),
        "absweep": {k: info[k] for k in
                    ("disagree_db", "converged", "max_smag",
                     "npairs") if k in info},
        "band_mode": band_mode,
        "solver": args.solver,
        "spectral_info": oracle.sp_info or None,
        "fit_sv": fit_sv,
        "validity": validity,
        "passivity_sv": sv, "recip": rec,
        "touchstone": ts.name,
        "wall_s": round(time.time() - t_all, 1)}
    return _write_report(report, args.out, name, ts)


def _parse_loss(loss):
    """--loss SIGMA[:TAND] | off -> (sigma, tan_d), None where off."""
    sigma = tan_d = None
    if loss is not None and \
            loss.lower() not in ("off", "none", "0"):
        sg, _, td = loss.partition(":")
        sigma = float(sg)
        tan_d = float(td) if td else None
    return sigma, tan_d


def _bridge_model(g, name, args, sigma, tan_d):
    """Geometry -> MomBoardModel through the bridge cache: polygon
    rasterization dominates big boards (jetson_can ~1 h CPU vs a 212 s
    solve), so the model is cached keyed by geometry + bridge params
    and band sweeps / regressions pay it once. --no-cache disables."""
    from .board import board_to_mom_ml
    kw = dict(cells_per_w=args.cells_per_w, dx_mm=args.dx_mm,
              pour_mode=args.pour_mode, dense_cap=args.dense_cap,
              sigma=sigma, tan_d=tan_d)
    if args.thick:
        kw["thickness_um"] = "stackup"
    if args.level_pick != "deepest":
        # only keyed when non-default (keeps the kw dict - and so
        # the cache key - identical for the common case)
        kw["level_pick"] = args.level_pick
    if args.aspect != 1.0:
        kw["aspect"] = args.aspect
    model = None
    ck = None
    if not args.no_cache:
        from .modelio import (ModelCacheError, cache_key,
                              load_model, save_model)
        cdir = args.out / ".bridge_cache"
        ck = cdir / f"{name}-{cache_key(g, kw)}.npz"
        if ck.exists():
            try:
                model = load_model(ck)
                print(f"  bridge cache hit: {ck.name}", flush=True)
            except ModelCacheError as e:
                print(f"  bridge cache ignored ({e})", flush=True)
    if model is None:
        model = board_to_mom_ml(g, **kw)
        if ck is not None:
            ck.parent.mkdir(parents=True, exist_ok=True)
            save_model(ck, model)
    return model


def _apply_materials(model, args, sigma, tan_d):
    """p40 K1 materials: roughness K(f) on Zs + per-frequency
    Djordjevic stack. Applied POST-cache (they change no geometry;
    sigma/tan_d are already cache-keyed). Returns stack_fn(f) for
    --debye, else None."""
    if args.roughness:
        if sigma is None:
            raise SystemExit("--roughness needs conductor loss on "
                             "(drop '--loss off')")
        from .materials import parse_roughness
        rough = parse_roughness(args.roughness, sigma=sigma)
        if hasattr(model.rz, "set_rough"):
            model.rz.set_rough(rough)
        else:
            model.rz.rough = rough
    if not args.debye:
        return None
    if not tan_d:
        raise SystemExit("--debye needs tan_d "
                         "(--loss SIGMA:TAND)")
    from .materials import debye_layers
    from .shielded import Stack
    base_layers = model.rz.stack.layers
    base_iface = model.rz.stack.iface

    def stack_fn(f):
        return Stack(debye_layers(base_layers, f, tan_d),
                     base_iface)
    return stack_fn


def _check_size(model, args):
    """-> number of ports; exits when the model has none or exceeds
    the dense ceiling for the chosen backend."""
    npo = len(model.meta["iports"])
    if npo == 0:
        raise SystemExit("no interior ports found on the net")
    nt = model.rz.n + len(model.meta["vias"]) + npo
    cap = 30000 if args.gpu != "off" else 40000
    if args.solver == "spectral":
        cap = 10 ** 9        # matrix-free: no dense matrix exists
    if nt > cap and not args.force:
        raise SystemExit(
            f"{nt} DOFs exceeds the dense ceiling (~{cap} for "
            f"this backend; ~12 GB at 30k on a 24 GB GPU). "
            "Pour-fallback boards can explode the mask - try "
            "--dx-mm coarser, --pour-mode drop, or --force if "
            "you know the memory is there.")
    return npo


def _select_gpu(mode):
    """--gpu on|off|auto -> bool, and set FF_MOM_GPU for the solvers.
    auto probes that cupy can actually run a kernel on the device."""
    if mode == "on":
        os.environ["FF_MOM_GPU"] = "1"
    elif mode == "off":
        os.environ.pop("FF_MOM_GPU", None)
    else:
        from .gpu import gpu_usable
        ok, why = gpu_usable()
        if ok:
            os.environ["FF_MOM_GPU"] = "1"
        else:
            os.environ.pop("FF_MOM_GPU", None)
            if why != "cupy not installed":
                # a present-but-broken GPU stack is worth a line: the
                # run silently being 10x slower is a support question
                print(f"  --gpu auto: GPU not usable ({why}); "
                      "solving on CPU", flush=True)
    return os.environ.get("FF_MOM_GPU") == "1"


class _Oracle:
    """oracle(f) -> S at one frequency, recording every solve
    (solved / s_solved / walls / sp_info) for the report."""

    def __init__(self, model, args, tan_d, stack_fn, npo):
        self.model, self.args = model, args
        self.tan_d, self.stack_fn = tan_d, stack_fn
        self.solved, self.s_solved, self.walls = [], [], []
        self.sp_info = []
        self.stubs = model.meta.get("iport_stubs") or [None] * npo
        self.n_stubs = sum(1 for st_ in self.stubs if st_)
        self.use_stubs = args.via_stub == "on" and self.n_stubs > 0
        self.stub_eps_fn = None
        if self.use_stubs:
            from .materials import djordjevic
            self.stub_eps_fn = (
                (lambda er, f: djordjevic(er, tan_d)(f))
                if args.debye and tan_d else None)
            print(f"  via-stub: {self.n_stubs}/{npo} truncation ports "
                  f"carry a residual barrel (antipad clear "
                  f"{model.meta.get('antipad_clear_mm')} mm assumed)",
                  flush=True)

    def __call__(self, f):
        from .board import solve_iports
        model = self.model
        t0 = time.time()
        if self.stack_fn is not None:  # dispersive eps at THIS f
            model.rz.set_stack(self.stack_fn(float(f)))
        if self.args.solver == "spectral":
            from .gpu import get_cupy, want_gpu
            from .spectral import solve_iports_spectral
            xp_ = get_cupy() if want_gpu() else np
            s, y, inf = solve_iports_spectral(model, float(f),
                                              xp=xp_)
            self.sp_info.append({"f_ghz": round(float(f) / 1e9, 4),
                                 "iters": inf["iters"],
                                 "relres": [float(r) for r in
                                            inf["relres"]]})
            if max(inf["relres"]) > 1e-7:
                print(f"  WARNING: spectral relres "
                      f"{max(inf['relres']):.1e} at "
                      f"{f / 1e9:.3f} GHz", flush=True)
        else:
            s, y = solve_iports(model, float(f))
        if self.use_stubs:
            from .ports import s_from_y
            from .viastub import apply_stub_shunts
            y = apply_stub_shunts(y, float(f), self.stubs,
                                  tan_d=self.tan_d,
                                  eps_fn=self.stub_eps_fn)
            s = s_from_y(np.asarray(y))
        self.walls.append(round(time.time() - t0, 2))
        self.solved.append(float(f))
        self.s_solved.append(s)
        print(f"  solve {f / 1e9:7.3f} GHz  {self.walls[-1]:6.2f}s  "
              f"|S11| {abs(s[0, 0]):.4f}", flush=True)
        return s


def _validity(model, f0, f1):
    """Wideband validity (M3.10 item 3): grid sampling vs lambda/20 at
    f1, and the shielded box's own resonances - they are REAL for this
    model and the report should say where they sit."""
    eps_max = max((complex(e).real
                   for e, _t in model.meta["stack"]), default=1.0)
    dxm = model.meta["dx_mm"]
    dym = model.meta.get("dy_mm", dxm)       # anisotropic grids only
    lam20 = 299.792458 / (f1 / 1e9 * np.sqrt(eps_max)) / 20.0
    a_box = model.meta["nx"] * dxm * 1e-3
    b_box = model.meta["ny"] * dym * 1e-3
    modes = sorted(
        299792458.0 / (2 * np.sqrt(eps_max))
        * np.sqrt((mm / a_box) ** 2 + (nn / b_box) ** 2)
        for mm in range(0, 6) for nn in range(0, 6)
        if (mm, nn) != (0, 0))
    modes_in = [round(f / 1e9, 3) for f in modes
                if f0 <= f <= f1][:10]
    validity = {"dx_mm": dxm, "lambda20_mm": round(lam20, 4),
                "dx_ok": bool(max(dxm, dym) <= lam20),
                "box_modes_in_band_ghz": modes_in}
    if dym != dxm:
        validity["dy_mm"] = dym
    # cells across the narrowest trace -> expected Z0 bias (always
    # positive: too few cells cannot carry the edge-peaked current).
    # Absent on models cached before the field existed.
    ncw = model.meta.get("cells_across_w")
    if ncw:
        from .board import Z0_BIAS_PCT_PER_CELL, raster_widths_mm
        validity["cells_across_w"] = ncw
        validity["z0_bias_pct_est"] = round(
            Z0_BIAS_PCT_PER_CELL / ncw, 1)
        w_min = model.meta.get("w_min_mm")
        widths = raster_widths_mm(w_min, ncw) if w_min else ()
        if len(widths) > 1:
            validity["w_min_mm"] = w_min
            validity["raster_w_mm"] = list(widths)
            print(f"  WARNING: the {w_min:g} mm trace is {ncw:g} cells "
                  "wide - not a whole number, so it is modeled "
                  + " or ".join(f"{w:g}" for w in widths)
                  + " mm wide depending on where it sits; use "
                  "--cells-per-w instead of --dx-mm to make it exact",
                  flush=True)
        if ncw < 3.5:
            print(f"  WARNING: narrowest trace is {ncw:g} cells wide - "
                  f"expect Z0 about +{validity['z0_bias_pct_est']:g}% "
                  "high; raise --cells-per-w (with --aspect on "
                  "axis-aligned routes it costs no extra unknowns)",
                  flush=True)
    if not validity["dx_ok"]:
        print(f"  WARNING: dx={max(dxm, dym)} mm exceeds lambda/20="
              f"{lam20:.3f} mm at {f1 / 1e9:g} GHz", flush=True)
    if modes_in:
        print(f"  box modes in band (GHz): {modes_in}",
              flush=True)
    return validity


def _sweep(oracle, args, f0, f1):
    """-> (freqs_out, s_out, band_mode, fit_sv, absweep info).
    band_mode: single | linear | fit | points_fallback."""
    info = {}
    fit_sv = None
    if f0 == f1 or args.points <= 1:
        return np.array([f0]), [oracle(f0)], "single", fit_sv, info
    if args.sweep == "linear":
        lin = np.linspace(f0, f1, args.points)
        return lin, [oracle(f) for f in lin], "linear", fit_sv, info
    from .absweep import absweep
    _m, _f, info = absweep(oracle, f0, f1,
                           tol_db=args.tol_db,
                           max_pts=args.points)
    grid = np.linspace(f0, f1, args.grid)
    if _m is not None:
        s_grid = list(_m(grid))
        fit_sv = max(float(np.linalg.svd(s, compute_uv=False)[0])
                     for s in s_grid)
    else:           # vector fit unfittable (LinAlgError) at max_pts
        s_grid, fit_sv = None, None
    # trust the rational fit only when it converged AND its
    # interpolant stays passive - the bridge3090 trap was a
    # non-converged fit quietly written with sv up to 1.29
    if _m is not None and info.get("converged") \
            and fit_sv <= 1.0 + 5e-3:
        return grid, s_grid, "fit", fit_sv, info
    print(f"  absweep fit NOT trusted (converged="
          f"{info.get('converged')}, fit sv="
          f"{'n/a' if fit_sv is None else format(fit_sv, '.4f')})"
          f" -> falling back to "
          f"{args.points} linear point solves",
          flush=True)
    lin = np.linspace(f0, f1, args.points)
    return lin, [oracle(f) for f in lin], "points_fallback", fit_sv, info


def _write_mixed_mode(model, args, name, freqs_out, s_out):
    """--diff NETP,NETN: write <name>_mm.sNp, return the report's
    `diff` block."""
    from .mixedmode import mm_from_se, pair_stations
    from .touchstone import write_touchstone
    pn = [x for x in args.diff.split(",") if x]
    if len(pn) != 2:
        raise SystemExit(f"--diff wants NETP,NETN, got "
                         f"{args.diff!r}")
    inets = model.meta.get("iport_nets")
    if not inets:
        raise SystemExit("--diff needs a net-tagged model - "
                         "cached model predates M3.10; rerun "
                         "with --no-cache")
    pairs = pair_stations(model.meta["iports"], inets,
                          pn[0], pn[1])
    mm_list = []
    labels = None
    for s in s_out:
        smm, labels = mm_from_se(s, pairs)
        mm_list.append(smm)
    mm_sv, mm_rec = _quality(mm_list)
    tsm = args.out / f"{name}_mm.s{mm_list[0].shape[0]}p"
    write_touchstone(
        tsm, freqs_out, mm_list,
        comments=[f"FieldForge mixed-mode {name}",
                  f"pair {pn[0]} / {pn[1]}, port order "
                  + " ".join(labels),
                  "DD ref 100 ohm, CC ref 25 ohm"])
    print(f"wrote {tsm}")
    return {"pair_nets": pn,
            "stations": [[int(a), int(b)] for a, b in pairs],
            "mm_labels": labels,
            "mm_touchstone": tsm.name,
            "mm_passivity_sv": mm_sv, "mm_recip": mm_rec}


def _write_report(report, out_dir, name, ts):
    rp = out_dir / f"{name}.report.json"
    rp.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("name", "n_ports", "n_dofs", "gpu",
                       "passivity_sv", "recip", "wall_s")}))
    print(f"wrote {ts} + {rp}")
    return report


if __name__ == "__main__":
    raise SystemExit(main())
