# SPDX-License-Identifier: Apache-2.0
"""One run-request API over the three S-parameter backends.

    from pyff.run_request import RunRequest, run
    result = run(RunRequest(backend="mom", nets=("NET_P", "NET_N"),
                            f_min_hz=0.5e9, f_max_hz=4e9,
                            out_dir="results", diff_pair=("NET_P", "NET_N")),
                 geometry)

`geometry` is an extracted BoardGeometry (the KiCad panel hands over what
it pulled through the IPC API; tests hand over synthetic boards), so every
backend is reachable without a KiCad session:

    openems   reference FDTD (pyff.run_board.solve_geometry_openems)
    ffdtd     in-house GPU FDTD (pyff.run_board_ffdtd.solve_geometry_ffdtd)
    mom       shielded MoM product loop (mom.cli.solve_geometry)

Every backend returns the same RunResult: the S-matrix as read back from
the Touchstone it wrote (what a user would load, not what the solver held
in memory), the backend's own report, and one `quality` block computed
the same way for all three - passivity, reciprocity, and the
backend-specific honesty fields (MoM band_mode / grid validity / box
modes, FDTD port audit) flattened into `warnings`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

BACKENDS = ("openems", "mom", "ffdtd")

# quality thresholds (shared by all backends)
PASSIVITY_TOL = 5e-3        # largest singular value may exceed 1 by this
RECIP_TOL = 1e-2            # max |S - S^T|; FDTD ports are not symmetric
#                             to solver precision, so this is a sanity bar


class BackendUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class RunRequest:
    backend: str
    nets: tuple
    f_max_hz: float
    f_min_hz: float = 0.0          # MoM band start; FDTD runs are broadband
    name: str = "fieldforge"
    out_dir: Optional[Path] = None  # None -> a fresh temp dir (kept)
    ref_layer: Optional[str] = None  # FDTD port reference; None = nearest
    margin_mm: Optional[float] = 3.0  # net-region cutout; None = no clip
    # FDTD
    quick: bool = False            # openEMS: -30 dB / 60k steps first look
    threads: int = 8
    # ffdtd: cap on steps per excitation; a run ends by itself once the
    # ports have rung down (run_board_ffdtd.END_DB)
    nsteps: int = 1_000_000
    # MoM
    points: int = 12               # adaptive solve budget
    diff_pair: Optional[tuple] = None   # (NETP, NETN) -> mixed-mode file
    gpu: str = "auto"
    # extra backend arguments: MoM -> CLI flags without the dashes, e.g.
    # {"cells_per_w": 4, "loss": "off", "thick": True}
    options: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"backend {self.backend!r} not in {BACKENDS}")
        if not self.nets:
            raise ValueError("at least one net is required")
        object.__setattr__(self, "nets", tuple(self.nets))
        if self.diff_pair is not None:
            dp = tuple(self.diff_pair)
            if len(dp) != 2:
                raise ValueError("diff_pair wants (NETP, NETN)")
            object.__setattr__(self, "diff_pair", dp)
        if not self.f_max_hz > 0 or self.f_min_hz < 0 \
                or self.f_min_hz > self.f_max_hz:
            raise ValueError("need 0 <= f_min_hz <= f_max_hz, f_max_hz > 0")


@dataclass
class RunResult:
    backend: str
    freq_hz: np.ndarray            # (nf,)
    s: np.ndarray                  # (nf, n, n), 50 ohm single-ended
    touchstone: Path
    report_path: Path
    report: dict                   # backend report + "quality" + "request"
    quality: dict
    warnings: list
    mixed_mode: Optional[dict] = None   # {"s", "labels", "touchstone"}

    @property
    def n_ports(self) -> int:
        return int(self.s.shape[1])


def available_backends() -> dict:
    """{backend: (usable, reason)} on this machine, without solving."""
    import importlib.util
    try:
        from mom.gpu import gpu_usable
        gok, gwhy = gpu_usable()
    except Exception as e:      # pragma: no cover - defensive
        gok, gwhy = False, str(e)
    out = {"mom": (True, "GPU dense solve" if gok
                   else f"CPU solve (GPU not usable: {gwhy})")}
    try:
        from .openems import DEFAULT_OPENEMS_LIB
        if importlib.util.find_spec("openEMS") is None:
            out["openems"] = (False, "python package 'openEMS' not installed")
        elif not Path(DEFAULT_OPENEMS_LIB).exists():
            out["openems"] = (False, f"{DEFAULT_OPENEMS_LIB} not found")
        else:
            out["openems"] = (True, "openEMS found")
    except Exception as e:      # pragma: no cover - defensive
        out["openems"] = (False, str(e))
    try:
        from .ffdtd import FfdtdUnavailable, load_lib
        try:
            load_lib()
            out["ffdtd"] = (True, "libffdtd + CUDA device")
        except FfdtdUnavailable as e:
            out["ffdtd"] = (False, str(e))
    except Exception as e:
        out["ffdtd"] = (False, f"{type(e).__name__}: {e}")
    return out


def s_quality(s) -> dict:
    """Passivity (largest singular value over the band) and reciprocity
    (max |S - S^T|) of an (nf, n, n) array."""
    s = np.asarray(s)
    sv = float(max(np.linalg.svd(m, compute_uv=False)[0] for m in s))
    rec = float(max(np.max(np.abs(m - m.T)) for m in s)) \
        if s.shape[1] > 1 else 0.0
    return {"passivity_sv": sv, "recip": rec,
            "passive": bool(sv <= 1.0 + PASSIVITY_TOL),
            "reciprocal": bool(rec <= RECIP_TOL)}


def _common_warnings(q: dict) -> list:
    w = []
    if not q["passive"]:
        w.append(f"not passive: largest singular value "
                 f"{q['passivity_sv']:.4f} > 1")
    if not q["reciprocal"]:
        w.append(f"not reciprocal: max |S - S^T| {q['recip']:.3g}")
    return w


def _prep_geometry(request: RunRequest, geometry):
    if request.margin_mm is None:
        return geometry
    from .board_sim import clip_geometry
    return clip_geometry(geometry, list(request.nets),
                         margin_mm=request.margin_mm)


# ---------------------------------------------------------------- backends

def mom_argv(request: RunRequest, out_dir: Path) -> list:
    """The `python -m mom` argument list equivalent to a request (the
    positional input is a placeholder - geometry is passed in memory)."""
    f0 = request.f_min_hz if request.f_min_hz > 0 else request.f_max_hz
    argv = ["<geometry>", "--name", request.name,
            "--band", f"{f0 / 1e9:.9g}:{request.f_max_hz / 1e9:.9g}",
            "--points", str(request.points), "--gpu", request.gpu,
            "--out", str(out_dir)]
    if request.diff_pair:
        argv += ["--diff", ",".join(request.diff_pair)]
    for key, val in request.options.items():
        flag = "--" + key.replace("_", "-")
        if val is True:
            argv.append(flag)
        elif val is False or val is None:
            continue
        else:
            argv += [flag, str(val)]
    return argv


def _run_mom(request, geometry, out_dir, progress):
    from mom.cli import build_parser, solve_geometry
    from mom.touchstone import read_touchstone

    argv = mom_argv(request, out_dir)
    args = build_parser().parse_args(argv)
    progress(f"mom: {' '.join(argv[1:])}")
    report = solve_geometry(geometry, request.name, args)
    ts = out_dir / report["touchstone"]
    freq, s = read_touchstone(ts, report["n_ports"])
    warnings = []
    mode = report.get("band_mode")
    if mode == "points_fallback":
        warnings.append(
            "band fit not trusted (it did not converge, or its "
            f"interpolant is non-passive): the file holds {len(freq)} "
            "directly solved points, no interpolation between them")
    val = report.get("validity") or {}
    if val and not val.get("dx_ok", True):
        warnings.append(
            f"grid too coarse at f_max: dx {val['dx_mm']} mm > lambda/20 "
            f"{val['lambda20_mm']} mm")
    ncw = val.get("cells_across_w")
    if val.get("raster_w_mm"):
        warnings.append(
            f"the {val['w_min_mm']:g} mm trace is {ncw:g} cells wide, "
            "not a whole number: it is modeled "
            + " or ".join(f"{w:g}" for w in val["raster_w_mm"])
            + " mm wide depending on where it sits on the grid")
    if ncw and ncw < 3.5:
        warnings.append(
            f"narrowest trace is only {ncw:g} cells wide: expect Z0 "
            f"about +{val['z0_bias_pct_est']:g}% high (options "
            "cells_per_w / aspect)")
    modes = val.get("box_modes_in_band_ghz") or []
    if modes:
        warnings.append(
            "shielded-box resonances in band (GHz): "
            + ", ".join(f"{m:g}" for m in modes)
            + " - real for this model, not for an open board")
    quality = {"band_mode": mode, "fit_sv": report.get("fit_sv"),
               "validity": val, "n_dofs": report.get("n_dofs"),
               "solved_ghz": report.get("solved_ghz"),
               "gpu": report.get("gpu")}
    mixed = None
    if report.get("diff"):
        d = report["diff"]
        tsm = out_dir / d["mm_touchstone"]
        _f, smm = read_touchstone(tsm, report["n_ports"])
        mixed = {"s": smm, "labels": d["mm_labels"], "touchstone": tsm}
        quality["mm_passivity_sv"] = d["mm_passivity_sv"]
        quality["mm_recip"] = d["mm_recip"]
    rp = out_dir / f"{request.name}.report.json"
    return freq, s, ts, rp, report, quality, warnings, mixed


def _run_openems(request, geometry, out_dir, progress):
    from mom.touchstone import read_touchstone

    from .run_board import audit_results, solve_geometry_openems

    kw = dict(end_criteria_db=-30.0, max_timesteps=60_000) \
        if request.quick else {}
    kw.update({k: v for k, v in request.options.items()
               if k in ("end_criteria_db", "max_timesteps")})
    out = solve_geometry_openems(
        geometry, list(request.nets), out_dir, request.f_max_hz,
        name=request.name, ref_layer=request.ref_layer,
        threads=request.threads, progress=progress, **kw)
    audit = audit_results(out["results"], request.f_max_hz, out["runs"])
    ts = out["touchstone"]
    freq, s = read_touchstone(ts)
    report = {"engine": "openems", "nets": list(request.nets),
              "fmax_hz": request.f_max_hz, "ports": len(out["ports"]),
              "runs": out["runs"], "touchstone": ts.name,
              "quick": request.quick, "audit": audit}
    quality = {"band_mode": "broadband",
               "valid_band_hz": _fdtd_band(freq, request.f_max_hz),
               "port_z0_ohm": audit["port_z0_ohm"],
               "columns": audit["columns"]}
    return (freq, s, ts, out_dir / f"{request.name}.report.json", report,
            quality, list(audit["warnings"]), None)


def _run_ffdtd(request, geometry, out_dir, progress):
    from mom.touchstone import read_touchstone

    from .ffdtd import FfdtdUnavailable, load_lib
    from .run_board_ffdtd import solve_geometry_ffdtd
    try:
        load_lib()
    except FfdtdUnavailable as e:
        raise BackendUnavailable(f"ffdtd: {e}")
    out = solve_geometry_ffdtd(
        geometry, list(request.nets), out_dir, request.f_max_hz,
        name=request.name, ref_layer=request.ref_layer,
        nsteps=request.nsteps, progress=progress)
    ts = out["touchstone"]
    freq, s = read_touchstone(ts)
    quality = {"band_mode": "broadband",
               "valid_band_hz": _fdtd_band(freq, request.f_max_hz),
               "cells": out["meta"]["cells"],
               "ring_down": out["meta"]["ring_down"]}
    warnings = []
    rd = out["meta"]["ring_down"]
    if not rd["source_done"]:
        warnings.append(
            f"run stopped at {max(rd['steps'])} steps, before the source "
            "pulse was over: these S-parameters are meaningless - raise "
            "nsteps")
    elif not rd["rung_down"]:
        warnings.append(
            f"run stopped at {max(rd['steps'])} steps with the ports "
            f"still ringing at {max(rd['end_db']):.0f} dB: sharp features "
            "are smeared and passivity may fail - raise nsteps")
    from .port_planes import CLEAR_H
    planes = out["meta"]["port_planes"]
    close = [n for n, p in sorted(planes.items())
             if p["plane_heights"] < CLEAR_H]
    if close:
        warnings.append(
            f"port(s) {', '.join(map(str, close))}: no straight line long "
            "enough to measure clear of the feed (plane "
            f"{min(planes[n]['plane_heights'] for n in close):g} board "
            "heights away) - expect a few % error and up to ~6 ps of "
            "extra delay per port")
    quality["port_planes"] = planes
    report = dict(out["meta"])
    return (freq, s, ts, out_dir / f"{request.name}.report.json", report,
            quality, warnings, None)


def _fdtd_band(freq, f_max_hz):
    """Band the FDTD quality numbers are computed over: 0.2..1.0 f_max,
    the same window pyff.run_board audits. Below it the Gaussian
    excitation carries almost no energy, the incident wave a -> 0 and
    S = b/a is noise (sv > 6 at 15 MHz on a clean line) - the file still
    holds those points, the quality block just does not judge them."""
    band = (freq >= 0.2 * f_max_hz) & (freq <= f_max_hz)
    return [float(freq[band][0]), float(freq[band][-1])]


_RUNNERS = {"mom": _run_mom, "openems": _run_openems, "ffdtd": _run_ffdtd}


def run(request: RunRequest, geometry, progress=print) -> RunResult:
    """Solve `geometry` with the requested backend; writes
    <out_dir>/<name>*.sNp and <out_dir>/<name>.report.json."""
    import tempfile

    out_dir = Path(request.out_dir) if request.out_dir is not None \
        else Path(tempfile.mkdtemp(prefix=f"ff-{request.backend}-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    g = _prep_geometry(request, geometry)
    (freq, s, ts, rp, report, quality, warnings, mixed) = \
        _RUNNERS[request.backend](request, g, out_dir, progress)

    band = None
    if "valid_band_hz" in quality:
        lo, hi = quality["valid_band_hz"]
        band = (freq >= lo) & (freq <= hi)
    q = s_quality(s[band] if band is not None else s)
    quality = {**q, **quality}
    warnings = _common_warnings(q) + list(warnings)
    for w in warnings:
        progress(f"WARNING: {w}")

    report = dict(report)
    report["backend"] = request.backend
    report["quality"] = quality
    report["warnings"] = warnings
    report["request"] = {
        "backend": request.backend, "nets": list(request.nets),
        "f_min_hz": request.f_min_hz, "f_max_hz": request.f_max_hz,
        "name": request.name, "diff_pair": list(request.diff_pair)
        if request.diff_pair else None,
        "options": dict(request.options)}
    rp.write_text(json.dumps(report, indent=1, default=_json_default)
                  + "\n")
    return RunResult(backend=request.backend, freq_hz=freq, s=s,
                     touchstone=ts, report_path=rp, report=report,
                     quality=quality, warnings=warnings, mixed_mode=mixed)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")
