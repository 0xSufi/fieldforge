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
    ax.plot(g.real, g.imag, color=color, lw=1.6, label=label,
            zorder=4)
    ax.plot(g.real[0], g.imag[0], "o", color=color, ms=5,
            mfc="white", zorder=5)
    ax.plot(g.real[-1], g.imag[-1], "o", color=color, ms=5,
            zorder=5)


def plot_touchstone(paths, out=None, labels=None, title=None):
    """Render one .sNp (full port set) or overlay several (S11 +
    dB traces per file). Returns the written png Path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(p) for p in paths]
    data = []
    for p in paths:
        n = int(p.suffix[2:-1])
        f, s = read_touchstone(p, n)
        data.append((f, s, n))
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
                   f"S{k + 1}{k + 1}")
            axd.plot(f / 1e9, _db(s[:, k, k]), color=cyc[k],
                     ls="--", lw=1.3, label=f"|S{k + 1}{k + 1}|")
        if n > 1:
            axd.plot(f / 1e9, _db(s[:, 1, 0]), color="k",
                     lw=1.6, label="|S21|")
    else:
        for i, ((f, s, n), lab) in enumerate(zip(data, labels)):
            c = cyc[i % len(cyc)]
            _locus(axs, s[:, 0, 0], c, f"S11 {lab}")
            axd.plot(f / 1e9, _db(s[:, 0, 0]), color=c, ls="--",
                     lw=1.3, label=f"|S11| {lab}")
            if n > 1:
                axd.plot(f / 1e9, _db(s[:, 1, 0]), color=c,
                         lw=1.6, label=f"|S21| {lab}")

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
    args = ap.parse_args(argv)
    labels = args.labels.split(",") if args.labels else None
    png = plot_touchstone(args.files, out=args.out,
                          labels=labels, title=args.title)
    print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
