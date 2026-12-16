# SPDX-License-Identifier: Apache-2.0
"""Measured-vs-predicted S-parameter correlation.

    python -m mom.correlate measured.s2p predicted.s2p \\
        [--out DIR] [--name N] [--band 0.5:20] [--map 2,1] \\
        [--p95-max 0.05] [--no-plot]

Reads two Touchstone files (any units / RI-MA-DB / reference
impedance - a VNA export and a solver output rarely agree on those),
puts both on 50 ohm, interpolates the PREDICTED data onto the
MEASURED frequencies inside the band they share, and reports

  |dS| = |S_measured - S_predicted|   p50 / p95 / max, overall and
                                      per entry, with where the max is
  dB error p95 per entry              (points above a -40 dB floor)
  delay offset per through path       (ps; an er or length error
                                      shows up here before anywhere)
  passivity and reciprocity of BOTH files

and draws an overlay. Nothing is fitted or de-embedded: reference
planes must already agree (see docs/correlation.md).

Exit code: 0 compared (and the --p95-max gate, if given, held);
1 the gate failed; 2 the files cannot be compared (port counts,
no common band)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .mixedmode import s_renorm
from .touchstone import read_touchstone_ex

PASSIVITY_TOL = 5e-3     # same tolerances as pyff.run_request
RECIP_TOL = 1e-2
DB_FLOOR = -40.0         # dB errors are not scored below this
THROUGH_MIN_DB = -20.0   # mean level for a "through" path
# categorical slots, assigned to the drawn S-parameter entries in fixed
# order (an entry keeps its color in every panel); measured = solid,
# predicted = dashed, so the source is never color-only
_SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_TEXT, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


class CorrelateError(ValueError):
    """The two files cannot be compared."""


def load(path):
    """(freq_hz, s (nf, n, n) on 50 ohm, info) from a Touchstone file."""
    f, s, info = read_touchstone_ex(path)
    z0 = float(info["z0"])
    if abs(z0 - 50.0) > 1e-9:
        s = np.array([s_renorm(m, z0, 50.0) for m in s])
    order = np.argsort(f)
    return f[order], s[order], info


def interp_s(f_src, s_src, f_dst):
    """Complex S on f_dst, interpolating magnitude and unwrapped
    phase separately - linear interpolation of real/imag parts cuts
    the chord of every phase rotation and under-reads |S| on a
    sparse solver sweep."""
    out = np.empty((len(f_dst),) + s_src.shape[1:], complex)
    for i in range(s_src.shape[1]):
        for j in range(s_src.shape[2]):
            v = s_src[:, i, j]
            mag = np.interp(f_dst, f_src, np.abs(v))
            ph = np.interp(f_dst, f_src, np.unwrap(np.angle(v)))
            out[:, i, j] = mag * np.exp(1j * ph)
    return out


def undersampled(f_sparse, f_dense, s_dense, limit_rad=np.pi / 2):
    """Entries whose phase turns more than limit_rad between adjacent
    f_sparse points while carrying signal: interpolation between
    those points is a guess.

    The turn is read off the DENSE sweep (the measurement), not the
    sparse one: a sweep sparse enough to alias - 300 degrees between
    points reads as -60 - looks perfectly smooth from the inside."""
    bad = []
    n = s_dense.shape[1]
    if len(f_sparse) < 2 or len(f_dense) < 2:
        return bad
    for i in range(n):
        for j in range(n):
            v = s_dense[:, i, j]
            if np.max(np.abs(v)) < 0.1:
                continue
            ph = np.interp(f_sparse, f_dense, np.unwrap(np.angle(v)))
            mag = np.interp(f_sparse, f_dense, np.abs(v))
            live = (mag[:-1] > 0.1) & (mag[1:] > 0.1)
            if np.any(np.abs(np.diff(ph))[live] > limit_rad):
                bad.append(f"S{i + 1}{j + 1}")
    return bad


def quality(s):
    """Passivity / reciprocity of an (nf, n, n) S array."""
    sv = float(max(np.linalg.svd(m, compute_uv=False)[0] for m in s))
    rec = float(np.max(np.abs(s - np.transpose(s, (0, 2, 1)))))
    return {"passivity_sv": sv, "passive": bool(sv <= 1 + PASSIVITY_TOL),
            "recip": rec, "reciprocal": bool(rec <= RECIP_TOL)}


def _db(v):
    return 20.0 * np.log10(np.maximum(np.abs(v), 1e-12))


def _delay_offset_ps(f, sm, sp):
    """Delay of measured minus predicted from the slope of the phase
    of their ratio (least squares through the band)."""
    ph = np.unwrap(np.angle(sm / sp))
    slope = np.polyfit(f, ph, 1)[0]            # rad / Hz
    return float(-slope / (2 * np.pi) * 1e12)


def correlate(measured, predicted, band_ghz=None, port_map=None):
    """Compare two Touchstone files; returns (report dict, arrays).

    port_map: measured port k corresponds to predicted port
    port_map[k] (1-based), for a VNA cabled the other way round.
    arrays = {"f", "sm", "sp", "ds"} on the compared grid."""
    fm, sm, im = load(measured)
    fp, sp, ip = load(predicted)
    n = sm.shape[1]
    if sp.shape[1] != n:
        raise CorrelateError(
            f"port counts differ: measured {n}, predicted "
            f"{sp.shape[1]}")
    if port_map is not None:
        if sorted(port_map) != list(range(1, n + 1)):
            raise CorrelateError(
                f"--map must be a permutation of 1..{n}, got "
                f"{list(port_map)}")
        idx = [p - 1 for p in port_map]
        sp = sp[:, idx, :][:, :, idx]
    lo, hi = max(fm[0], fp[0]), min(fm[-1], fp[-1])
    if band_ghz is not None:
        lo, hi = max(lo, band_ghz[0] * 1e9), min(hi, band_ghz[1] * 1e9)
    sel = (fm >= lo * (1 - 1e-12)) & (fm <= hi * (1 + 1e-12))
    if hi < lo or not np.any(sel):
        raise CorrelateError(
            f"no common band: measured {fm[0] / 1e9:g}-"
            f"{fm[-1] / 1e9:g} GHz, predicted {fp[0] / 1e9:g}-"
            f"{fp[-1] / 1e9:g} GHz"
            + (f", --band {band_ghz[0]:g}:{band_ghz[1]:g}"
               if band_ghz else ""))
    f = fm[sel]
    sm = sm[sel]
    spi = sp[0][None].repeat(len(f), 0) if len(fp) == 1 \
        else interp_s(fp, sp, f)
    ds = np.abs(sm - spi)
    warnings = []
    psel = (fp >= lo * (1 - 1e-12)) & (fp <= hi * (1 + 1e-12))
    if psel.sum() < 2:
        warnings.append(
            f"predicted file has {int(psel.sum())} point(s) in the "
            "common band: nothing to interpolate between")
    else:
        bad = undersampled(fp[psel], f, sm)
        if bad:
            warnings.append(
                "predicted sweep is too sparse to interpolate "
                f"({', '.join(bad)} turn more than 90 degrees "
                "between points): solve more points before trusting "
                "|dS|")
    qm, qp = quality(sm), quality(sp[psel] if psel.any() else sp)
    for who, q in (("measured", qm), ("predicted", qp)):
        if not q["passive"]:
            warnings.append(
                f"{who} data is not passive: max singular value "
                f"{q['passivity_sv']:.4f}")
        if n > 1 and not q["reciprocal"]:
            warnings.append(
                f"{who} data is not reciprocal: max |S - S^T| "
                f"{q['recip']:.3g}")
    per, delay = {}, {}
    for i in range(n):
        for j in range(n):
            name = f"S{i + 1}{j + 1}" if n < 10 else f"S{i + 1},{j + 1}"
            d = ds[:, i, j]
            dbm, dbp = _db(sm[:, i, j]), _db(spi[:, i, j])
            ok = (dbm > DB_FLOOR) & (dbp > DB_FLOOR)
            per[name] = {
                "p95": float(np.percentile(d, 95)),
                "max": float(d.max()),
                "db_p95": (float(np.percentile(
                    np.abs(dbm - dbp)[ok], 95)) if ok.any() else None)}
            if (i != j and len(f) >= 3
                    and min(dbm.mean(), dbp.mean()) > THROUGH_MIN_DB):
                delay[name] = round(_delay_offset_ps(
                    f, sm[:, i, j], spi[:, i, j]), 3)
    k = int(np.argmax(ds))
    q, i, j = np.unravel_index(k, ds.shape)
    report = {
        "measured": {"path": str(measured), "n_points": int(len(fm)),
                     "band_ghz": [fm[0] / 1e9, fm[-1] / 1e9],
                     "z0": float(im["z0"]), **qm},
        "predicted": {"path": str(predicted), "n_points": int(len(fp)),
                      "band_ghz": [fp[0] / 1e9, fp[-1] / 1e9],
                      "z0": float(ip["z0"]), **qp},
        "n_ports": n,
        "port_map": list(port_map) if port_map else None,
        "band_ghz": [float(f[0] / 1e9), float(f[-1] / 1e9)],
        "n_compared": int(len(f)),
        "ds": {"p50": float(np.percentile(ds, 50)),
               "p95": float(np.percentile(ds, 95)),
               "max": float(ds.max()),
               "f_at_max_ghz": float(f[q] / 1e9),
               "entry_at_max": (f"S{i + 1}{j + 1}" if n < 10
                                else f"S{i + 1},{j + 1}")},
        "per_entry": per,
        "delay_offset_ps": delay,
        "warnings": warnings,
    }
    if n == 2 and port_map is None:
        swapped = np.abs(sm - spi[:, ::-1, ::-1])
        if np.percentile(swapped, 95) < 0.5 * report["ds"]["p95"]:
            warnings.append(
                "the files agree much better with ports 1 and 2 "
                "exchanged - rerun with --map 2,1")
    return report, {"f": f, "sm": sm, "sp": spi, "ds": ds}


def _shown(arr, n):
    """Entries to draw: reflections of the first four ports and the
    four strongest transmissions - (reflections, transmissions)."""
    refl = [(i, i) for i in range(min(n, 4))]
    thru = sorted(((i, j) for i in range(n) for j in range(n) if i != j),
                  key=lambda ij: -float(np.mean(
                      np.abs(arr["sm"][:, ij[0], ij[1]]))))[:4]
    return refl, sorted(thru)


def plot(report, arr, out):
    """Overlay png: reflections, transmissions, phase of the strongest
    through path, and |dS| against frequency."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = report["n_ports"]
    f = arr["f"] / 1e9
    refl, thru = _shown(arr, n)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), facecolor="white")
    (a_r, a_t), (a_p, a_d) = axs
    dash = (0, (4, 2))
    color = {ij: c for ij, c in zip(refl + thru, _SERIES)}

    def name(ij):
        return f"S{ij[0] + 1}{ij[1] + 1}"

    def phase(v):
        """Degrees, with the line broken at each wrap."""
        ph = np.degrees(np.angle(v))
        ph[1:][np.abs(np.diff(ph)) > 180.0] = np.nan
        return ph

    def pair(ax, ents, fn, legend=True):
        for ij in ents:
            ax.plot(f, fn(arr["sm"][:, ij[0], ij[1]]),
                    color=color[ij], lw=2, label=name(ij))
            ax.plot(f, fn(arr["sp"][:, ij[0], ij[1]]),
                    color=color[ij], lw=2, ls=dash)
        if legend:
            ax.legend(fontsize=8, frameon=False, labelcolor=_TEXT,
                      ncols=min(len(ents), 4))

    pair(a_r, refl, _db)
    a_r.set_title("Reflection", loc="left", fontsize=10, color=_TEXT)
    a_r.set_ylabel("|S|  [dB]")
    best = max(thru, key=lambda ij: float(np.mean(
        np.abs(arr["sm"][:, ij[0], ij[1]])))) if thru else refl[0]
    pair(a_p, [best], phase, legend=False)
    a_p.set_title(f"Phase of {name(best)}", loc="left", fontsize=10,
                  color=_TEXT)
    a_p.set_ylabel("phase  [deg]")
    if thru:
        pair(a_t, thru, _db)
        a_t.set_title("Transmission", loc="left", fontsize=10,
                      color=_TEXT)
        a_t.set_ylabel("|S|  [dB]")
    else:
        a_t.set_axis_off()
    for ij in refl + thru:
        a_d.semilogy(f, np.maximum(arr["ds"][:, ij[0], ij[1]], 1e-6),
                     color=color[ij], lw=2, label=name(ij))
    p95 = report["ds"]["p95"]
    a_d.axhline(max(p95, 1e-6), color=_MUTED, lw=1, ls=(0, (2, 2)))
    a_d.annotate(f"p95 of all entries  {p95:.3g}",
                 xy=(f[0], max(p95, 1e-6)), xytext=(2, 3),
                 textcoords="offset points", fontsize=8, color=_MUTED)
    a_d.set_title("|S measured − S predicted|", loc="left",
                  fontsize=10, color=_TEXT)
    a_d.set_ylabel("|dS|")
    a_d.legend(fontsize=8, frameon=False, labelcolor=_TEXT,
               ncols=min(len(refl + thru), 4), loc="lower right")
    fig.legend(handles=[
        Line2D([], [], color=_MUTED, lw=2, label="measured"),
        Line2D([], [], color=_MUTED, lw=2, ls=dash, label="predicted")],
        loc="upper right", bbox_to_anchor=(0.985, 0.995), ncols=2,
        fontsize=9, frameon=False,
        labelcolor=_TEXT)
    for ax in (a_r, a_t, a_p, a_d):
        ax.set_xlabel("f  [GHz]", color=_MUTED)
        ax.grid(color=_GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=_MUTED, labelsize=8)
        ax.yaxis.label.set_color(_MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
    total = n * n
    drawn = len(refl) + len(thru)
    fig.suptitle(
        f"{Path(report['measured']['path']).name}  vs  "
        f"{Path(report['predicted']['path']).name}     "
        f"{report['band_ghz'][0]:g}–{report['band_ghz'][1]:g} GHz, "
        f"{report['n_compared']} points"
        + (f"     ({drawn} of {total} entries drawn)"
           if drawn < total else ""),
        fontsize=11, color=_TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(out)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def summary(report):
    """Human-readable lines for the terminal."""
    d = report["ds"]
    lines = [
        f"compared {report['n_ports']}-port data at "
        f"{report['n_compared']} measured points, "
        f"{report['band_ghz'][0]:g}-{report['band_ghz'][1]:g} GHz",
        f"|dS|  p50 {d['p50']:.4f}   p95 {d['p95']:.4f}   max "
        f"{d['max']:.4f} ({d['entry_at_max']} at "
        f"{d['f_at_max_ghz']:.4g} GHz)"]
    for name, e in report["per_entry"].items():
        db = ("   dB p95 n/a (below floor)" if e["db_p95"] is None
              else f"   dB p95 {e['db_p95']:.2f}")
        dl = report["delay_offset_ps"].get(name)
        lines.append(
            f"  {name}: p95 {e['p95']:.4f}   max {e['max']:.4f}{db}"
            + ("" if dl is None else f"   delay {dl:+.2f} ps"))
    for who in ("measured", "predicted"):
        q = report[who]
        lines.append(
            f"{who}: max singular value {q['passivity_sv']:.4f} "
            f"({'passive' if q['passive'] else 'NOT passive'}), "
            f"max |S - S^T| {q['recip']:.2e}")
    lines += [f"WARNING: {w}" for w in report["warnings"]]
    g = report.get("gate")
    if g:
        lines.append(
            f"gate: p95 {d['p95']:.4f} "
            f"{'<=' if g['pass'] else '>'} {g['p95_max']:g} -> "
            f"{'PASS' if g['pass'] else 'FAIL'}")
    return lines


def _pair(text, cast, what):
    try:
        a, b = text.split(":")
        return cast(a), cast(b)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{what} must look like A:B, got {text!r}") from None


def build_parser():
    ap = argparse.ArgumentParser(
        prog="python -m mom.correlate",
        description="Compare a measured Touchstone file with a "
                    "predicted one.")
    ap.add_argument("measured", type=Path)
    ap.add_argument("predicted", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: next to the "
                         "measured file)")
    ap.add_argument("--name", default=None,
                    help="output stem (default: measured file stem)")
    ap.add_argument("--band", default=None, metavar="F0:F1",
                    type=lambda t: _pair(t, float, "--band"),
                    help="restrict the comparison, GHz")
    ap.add_argument("--map", default=None, metavar="P,Q,...",
                    help="measured port k is predicted port P,Q,... "
                         "(1-based), e.g. 2,1 for a swapped 2-port")
    ap.add_argument("--p95-max", type=float, default=None,
                    help="fail (exit 1) when the overall |dS| p95 "
                         "exceeds this")
    ap.add_argument("--no-plot", action="store_true")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    port_map = None
    if args.map:
        try:
            port_map = [int(t) for t in args.map.split(",")]
        except ValueError:
            print(f"error: --map must be integers, got {args.map!r}")
            return 2
    try:
        report, arr = correlate(args.measured, args.predicted,
                                band_ghz=args.band, port_map=port_map)
    except (CorrelateError, OSError, ValueError) as e:
        print(f"error: {e}")
        return 2
    out_dir = args.out or args.measured.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or args.measured.stem
    if args.p95_max is not None:
        report["gate"] = {"p95_max": args.p95_max,
                          "pass": bool(report["ds"]["p95"]
                                       <= args.p95_max)}
    if not args.no_plot:
        report["plot"] = str(plot(report, arr,
                                  out_dir / f"{stem}_overlay.png"))
    rp = out_dir / f"{stem}.correlate.json"
    rp.write_text(json.dumps(report, indent=1))
    print("\n".join(summary(report)))
    print(f"report: {rp}"
          + (f"\nplot:   {report['plot']}" if "plot" in report else ""))
    return 0 if report.get("gate", {}).get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
