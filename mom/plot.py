# SPDX-License-Identifier: Apache-2.0
"""Smith-chart + magnitude rendering for Touchstone output
(M3.9 product-loop viewer).

  python -m mom.plot out/net.s2p               # -> out/net.png
  python -m mom.plot a.s2p b.s2p -o cmp.png    # overlay

Matplotlib-only (Agg, no scikit-rf): the Smith grid - constant-
resistance circles and constant-reactance arcs in the reflection
plane, normalized to the file's 50-ohm reference - is drawn
directly. Left panel: S_kk loci with start (open) / stop (solid)
frequency markers; right panel: |S11| (and |S21| on multiports)
in dB. Passing several files overlays them on one figure (the
lossless-vs-lossy comparison shape); each file then contributes
its S11 locus + dB traces."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .touchstone import read_touchstone

_RS = (0.2, 0.5, 1.0, 2.0, 5.0)
_XS = (0.2, 0.5, 1.0, 2.0, 5.0)
_GRID = dict(color="0.80", lw=0.6, zorder=1)


def _db(v):
    return 20.0 * np.log10(np.maximum(np.abs(v), 1e-12))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _smith_grid(ax):
    th = np.linspace(0.0, 2.0 * np.pi, 721)
    ax.plot(np.cos(th), np.sin(th), color="0.45", lw=1.0,
            zorder=2)
    ax.plot([-1, 1], [0, 0], **_GRID)
    for r in _RS:
        c, rad = r / (1 + r), 1 / (1 + r)
        ax.plot(c + rad * np.cos(th), rad * np.sin(th), **_GRID)
        ax.text((r - 1) / (r + 1), 0.03, f"{r:g}", fontsize=6,
                color="0.45", ha="center", va="bottom", zorder=2)
    for x in _XS:
        for sgn in (1.0, -1.0):
            cy, rad = sgn / x, 1 / x
            gx = 1 + rad * np.cos(th)
            gy = cy + rad * np.sin(th)
            m = gx * gx + gy * gy <= 1.000001
            ax.plot(np.where(m, gx, np.nan),
                    np.where(m, gy, np.nan), **_GRID)
            z = (1j * sgn * x - 1) / (1j * sgn * x + 1)
            ax.text(z.real * 1.10, z.imag * 1.10,
                    f"{'+' if sgn > 0 else '-'}j{x:g}",
                    fontsize=6, color="0.45",
                    ha="center", va="center")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def _locus(ax, g, color, label):
    if g.size == 1:
        ax.plot(g.real, g.imag, "o", color=color, ms=6,
                label=label, zorder=4)
        return
    # sparse data: mark the actual points - the chords between
    # them are NOT the physical locus
    mk = dict(marker="o", ms=3.5) if g.size <= 24 else {}
    ax.plot(g.real, g.imag, color=color, lw=1.6, label=label,
            zorder=4, **mk)
    ax.plot(g.real[0], g.imag[0], "o", color=color, ms=5,
            mfc="white", zorder=5)
    ax.plot(g.real[-1], g.imag[-1], "o", color=color, ms=5,
            zorder=5)


def _read_sel(paths, ports):
    """[(freqs, s, n)] per file with an optional 1-based port
    sub-block selection, plus display names of the kept ports
    (None = natural numbering)."""
    data = []
    for p in paths:
        n = int(p.suffix[2:-1])
        f, s = read_touchstone(p, n)
        if ports:
            idx = [q - 1 for q in ports]
            s = s[:, idx, :][:, :, idx]
            n = len(idx)
        data.append((f, s, n))
    return data, ([str(q) for q in ports] if ports else None)


def _pn(pnames, k):
    return pnames[k] if pnames else str(k + 1)


def _slabel(pnames, i, j):
    """S-parameter label for (row i, col j). Mixed-mode port
    names (d1/c2...) render as standard SDD21-style labels."""
    a, b = _pn(pnames, i), _pn(pnames, j)
    if (a[0] in "dc" and a[1:].isdigit()
            and b[0] in "dc" and b[1:].isdigit()):
        return f"S{a[0].upper()}{b[0].upper()}{a[1:]}{b[1:]}"
    return f"S{a}{b}"


def plot_touchstone(paths, out=None, labels=None, title=None,
                    ports=None, port_names=None):
    """Render one .sNp (full port set) or overlay several (S11 +
    dB traces per file). ports=[i, j] (1-based) restricts the
    display to that sub-block, keeping the original port names
    in the labels. Returns the written png Path."""
    plt = _plt()

    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(p) for p in paths]
    data, pnames = _read_sel(paths, ports)
    if port_names:
        pnames = port_names
    if labels is None:
        labels = [p.stem for p in paths]

    fig, (axs, axd) = plt.subplots(
        1, 2, figsize=(11, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.1]})
    _smith_grid(axs)
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if len(paths) == 1:
        f, s, n = data[0]
        for k in range(n):
            _locus(axs, s[:, k, k], cyc[k % len(cyc)],
                   _slabel(pnames, k, k))
            axd.plot(f / 1e9, _db(s[:, k, k]), color=cyc[k],
                     ls="--", lw=1.3,
                     label=f"|{_slabel(pnames, k, k)}|")
        if n > 1:
            axd.plot(f / 1e9, _db(s[:, 1, 0]), color="k",
                     lw=1.6,
                     label=f"|{_slabel(pnames, 1, 0)}|")
    else:
        for i, ((f, s, n), lab) in enumerate(zip(data, labels)):
            c = cyc[i % len(cyc)]
            _locus(axs, s[:, 0, 0], c,
                   f"{_slabel(pnames, 0, 0)} {lab}")
            axd.plot(f / 1e9, _db(s[:, 0, 0]), color=c, ls="--",
                     lw=1.3,
                     label=f"|{_slabel(pnames, 0, 0)}| {lab}")
            if n > 1:
                axd.plot(f / 1e9, _db(s[:, 1, 0]), color=c,
                         lw=1.6,
                         label=f"|{_slabel(pnames, 1, 0)}| {lab}")

    f0, f1 = data[0][0][0] / 1e9, data[0][0][-1] / 1e9
    axs.legend(loc="lower left", fontsize=8, framealpha=0.9)
    axs.text(0, -1.17, "○ start / ● stop",
             fontsize=7, color="0.4", ha="center")
    axd.set_xlabel("f  [GHz]")
    axd.set_ylabel("|S|  [dB]")
    axd.grid(color="0.88")
    axd.legend(loc="best", fontsize=8)
    fig.suptitle(title or (
        f"{' vs '.join(labels)}   {f0:g}–{f1:g} GHz   "
        "(Z₀ = 50 Ω)"), fontsize=11)

    if out is None:
        stem = paths[0].stem + ("_cmp" if len(paths) > 1 else "")
        out = paths[0].with_name(stem + ".png")
    out = Path(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _sphere_pts(gx, gy):
    """Inverse stereographic map (from the south pole): the
    passive disk |G|<=1 lifts onto the upper hemisphere - G=0 at
    the north pole ("match"), |G|=1 on the equator, the 3D Smith
    chart construction on the Riemann sphere."""
    gx = np.asarray(gx, float)
    gy = np.asarray(gy, float)
    d = 1.0 + gx * gx + gy * gy
    return 2 * gx / d, 2 * gy / d, (1.0 - gx * gx - gy * gy) / d


def _grid_curves():
    """(gx, gy) polylines of the impedance grid clipped to the
    unit disk (NaN gaps outside)."""
    th = np.linspace(0.0, 2.0 * np.pi, 721)
    out = []
    for r in _RS:
        c, rad = r / (1 + r), 1 / (1 + r)
        out.append((c + rad * np.cos(th), rad * np.sin(th)))
    for x in _XS:
        for sgn in (1.0, -1.0):
            gx = 1 + (1 / x) * np.cos(th)
            gy = sgn / x + (1 / x) * np.sin(th)
            m = gx * gx + gy * gy <= 1.000001
            out.append((np.where(m, gx, np.nan),
                        np.where(m, gy, np.nan)))
    return out


def _sphere_grid(ax):
    th = np.linspace(0.0, 2.0 * np.pi, 361)
    # equator = |G|=1 boundary, shared by every family
    ax.plot(np.cos(th), np.sin(th), np.zeros_like(th),
            color="0.35", lw=1.2)
    curves = _grid_curves()
    # combined grids on the dome: impedance solid, admittance
    # (G -> -G, the 180-degree rotation) dashed + lighter
    for flip, style in (
            (1.0, dict(color="0.55", lw=0.7)),
            (-1.0, dict(color="0.78", lw=0.55,
                        ls=(0, (2.5, 2.5))))):
        for gx, gy in curves:
            X, Y, Z = _sphere_pts(flip * gx, flip * gy)
            ax.plot(X, Y, Z, **style)
    # flat chart kept on the base plane (the projection source)
    for gx, gy in curves:
        ax.plot(gx, gy, np.zeros_like(gx), color="0.88", lw=0.45)
    for r in _RS:
        g = (r - 1) / (r + 1)
        X, Y, Z = _sphere_pts(g, 0.0)
        ax.text(float(X), float(Y), float(Z) + 0.04, f"{r:g}",
                fontsize=6, color="0.4", ha="center")
    for g, lab in ((-1.0, "short"), (1.0, "open")):
        ax.text(g * 1.12, 0, 0, lab, fontsize=7, color="0.4",
                ha="center")
    ax.text(0, 0, 1.10, "match", fontsize=7, color="0.4",
            ha="center")


def _locus3(ax, g, color, label):
    X, Y, Z = _sphere_pts(g.real, g.imag)
    if g.size == 1:
        ax.plot(X, Y, Z, "o", color=color, ms=6, label=label)
        return
    ax.plot(X, Y, Z, color=color, lw=2.0, label=label)
    # shadow on the base plane + projection ties at endpoints
    ax.plot(g.real, g.imag, np.zeros_like(g.real), color=color,
            lw=0.9, alpha=0.35)
    for i, mfc in ((0, "white"), (-1, color)):
        ax.plot([X[i]], [Y[i]], [Z[i]], marker="o", ms=5,
                color=color, mfc=mfc)
        ax.plot([g.real[i], X[i]], [g.imag[i], Y[i]],
                [0.0, Z[i]], color=color, lw=0.7, alpha=0.5,
                ls=(0, (2, 2)))


def plot_touchstone_sphere(paths, out=None, labels=None,
                           title=None, elev=24.0, azim=-56.0,
                           ports=None, port_names=None):
    """Hemisphere (3D Smith chart) view: loci on the Riemann-
    sphere dome over the flat chart, impedance + admittance
    grids combined. ports=[i, j] (1-based) restricts the display
    to that sub-block. Returns the written png Path."""
    plt = _plt()
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(p) for p in paths]
    data, pnames = _read_sel(paths, ports)
    if port_names:
        pnames = port_names
    if labels is None:
        labels = [p.stem for p in paths]

    fig = plt.figure(figsize=(8.0, 6.6))
    ax = fig.add_subplot(projection="3d")
    _sphere_grid(ax)
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    if len(paths) == 1:
        f, s, n = data[0]
        for k in range(n):
            _locus3(ax, s[:, k, k], cyc[k % len(cyc)],
                    _slabel(pnames, k, k))
    else:
        for i, ((f, s, n), lab) in enumerate(zip(data, labels)):
            _locus3(ax, s[:, 0, 0], cyc[i % len(cyc)],
                    f"{_slabel(pnames, 0, 0)} {lab}")

    f0, f1 = data[0][0][0] / 1e9, data[0][0][-1] / 1e9
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_zlim(-0.02, 1.06)
    ax.set_box_aspect((1, 1, 0.60))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    # a bare 3D axes pads heavily - stretch it past the figure
    # edges so the dome fills the canvas
    ax.set_position((-0.12, -0.16, 1.24, 1.30))
    ax.legend(loc="upper left", fontsize=8,
              bbox_to_anchor=(0.06, 0.92))
    fig.suptitle(title or (
        f"{' vs '.join(labels)}   {f0:g}–{f1:g} GHz   "
        "hemisphere projection (solid Z-grid, dashed Y-grid)"),
        fontsize=10, y=0.96)

    if out is None:
        stem = (paths[0].stem
                + ("_cmp" if len(paths) > 1 else "")
                + "_sphere")
        out = paths[0].with_name(stem + ".png")
    out = Path(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m mom.plot",
        description="Smith chart + |S| dB panels from Touchstone")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path,
                    help="output png (default <first>.png)")
    ap.add_argument("--labels",
                    help="comma-separated legend labels")
    ap.add_argument("--title")
    ap.add_argument("--ports",
                    help="1-based port pair to display from a "
                         "multiport file, e.g. 5,6")
    ap.add_argument("--mm", action="store_true",
                    help="interpret ports as mixed-mode "
                         "[d1..dK c1..cK] (the CLI --diff "
                         "output) and label SDD/SCC style")
    ap.add_argument("--sphere", action="store_true",
                    help="hemisphere (3D Smith chart) view with "
                         "combined impedance+admittance grids")
    ap.add_argument("--elev", type=float, default=24.0,
                    help="sphere view elevation (deg)")
    ap.add_argument("--azim", type=float, default=-56.0,
                    help="sphere view azimuth (deg)")
    args = ap.parse_args(argv)
    labels = args.labels.split(",") if args.labels else None
    ports = [int(x) for x in args.ports.split(",")] \
        if args.ports else None
    port_names = None
    if args.mm:
        n0 = int(args.files[0].suffix[2:-1])
        k = n0 // 2
        full = [f"d{q + 1}" for q in range(k)] \
            + [f"c{q + 1}" for q in range(k)]
        port_names = [full[q - 1] for q in ports] if ports \
            else full
    if args.sphere:
        png = plot_touchstone_sphere(
            args.files, out=args.out, labels=labels,
            title=args.title, elev=args.elev, azim=args.azim,
            ports=ports, port_names=port_names)
    else:
        png = plot_touchstone(args.files, out=args.out,
                              labels=labels, title=args.title,
                              ports=ports, port_names=port_names)
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
