# SPDX-License-Identifier: Apache-2.0
"""ff-view: 3D field viewer for FieldForge dumps (P1.5 tier V1).

    python3 -m pyff.ffview DUMP.h5 [options]            # interactive
    python3 -m pyff.ffview FRAMES_DIR --gif out.gif     # time-scrub gif
    python3 -m pyff.ffview DUMP.h5 --screenshot out.png # offscreen

Views: |E| volume slices + isosurface, E/H component slices, Poynting
streamlines, copper solids (from mat==PEC or sheet masks), and the
SIBC/EMI killer view: surface-current |Js| heatmaps painted on copper
sheets (Js = H_below - H_above at the sheet plane).

Headless boxes: uses off_screen rendering; if GL is unavailable run
under xvfb-run (same recipe as docs/headless-kicad.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

COMP = ("ex", "ey", "ez", "hx", "hy", "hz")


def load_dump(path):
    d = {}
    with h5py.File(path, "r") as f:
        for c in COMP:
            d[c] = f[c][...]
        for ax in "xyz":
            d[f"lines_{ax}"] = f[f"lines_{ax}"][...]
        d["mat"] = f["mat"][...] if "mat" in f else None
        d["sheets"] = []
        if "sheets" in f:
            for name, sg in f["sheets"].items():
                d["sheets"].append({"name": name, "k": int(sg.attrs["k"]),
                                    "mask": sg["mask"][...]})
        d["meta"] = json.loads(f.attrs.get("meta", "{}"))
        d["t_step"] = int(f.attrs.get("t_step", 0))
    return d


def to_grid(d):
    """RectilinearGrid with |E|, |S| and components as point data."""
    import pyvista as pv
    g = pv.RectilinearGrid(d["lines_x"], d["lines_y"], d["lines_z"])
    ex, ey, ez = d["ex"], d["ey"], d["ez"]
    hx, hy, hz = d["hx"], d["hy"], d["hz"]
    emag = np.sqrt(ex ** 2 + ey ** 2 + ez ** 2)
    sx = ey * hz - ez * hy
    sy = ez * hx - ex * hz
    sz = ex * hy - ey * hx
    # pyvista expects F-order flat (x fastest) — arrays are (nx,ny,nz)
    for name, arr in (("Emag", emag), ("Ex", ex), ("Ey", ey), ("Ez", ez),
                      ("Hx", hx), ("Hy", hy), ("Hz", hz)):
        g[name] = arr.ravel(order="F")
    g["S"] = np.column_stack([sx.ravel(order="F"), sy.ravel(order="F"),
                              sz.ravel(order="F")])
    g["Smag"] = np.linalg.norm(g["S"], axis=1)
    return g


def js_sheet(d, sheet):
    """StructuredGrid at the sheet plane colored by |Js|."""
    import pyvista as pv
    k = sheet["k"]
    mask = sheet["mask"]
    jsx = d["hy"][:, :, k - 1] - d["hy"][:, :, k]
    jsy = d["hx"][:, :, k - 1] - d["hx"][:, :, k]
    js = np.sqrt(jsx ** 2 + jsy ** 2)
    js = np.where(mask, js, np.nan)
    X, Y = np.meshgrid(d["lines_x"], d["lines_y"], indexing="ij")
    Z = np.full_like(X, d["lines_z"][k])
    g = pv.StructuredGrid(X[:, :, None], Y[:, :, None], Z[:, :, None])
    g["Js"] = js.ravel(order="F")
    return g


def copper_solid(d):
    import pyvista as pv
    if d["mat"] is None:
        return None
    pec = (d["mat"] == d["meta"].get("pec_id", 2)).astype(np.uint8)
    if not pec.any():
        return None
    g = pv.RectilinearGrid(d["lines_x"], d["lines_y"], d["lines_z"])
    g["pec"] = pec.ravel(order="F")
    return g.threshold(0.5, scalars="pec")


def lobe_mesh(theta, phi, D_db, center=(0.0, 0.0, 0.0), scale=10.0,
              floor_db=-30.0):
    """Far-field balloon: radius ~ normalized directivity above floor,
    colored by D (dB). theta/phi 1D (rad), D_db (ntheta, nphi)."""
    import pyvista as pv
    D = np.maximum(D_db, floor_db)
    r = (D - floor_db) / max(float(D.max() - floor_db), 1e-9)
    th, ph = np.meshgrid(theta, phi, indexing="ij")
    x = center[0] + scale * r * np.sin(th) * np.cos(ph)
    y = center[1] + scale * r * np.sin(th) * np.sin(ph)
    z = center[2] + scale * r * np.cos(th)
    g = pv.StructuredGrid(x[:, :, None], y[:, :, None], z[:, :, None])
    g["D_dB"] = D.ravel(order="F")
    return g


def build_scene(pl, d, iso=None, slice_axis="y", log_js=True):
    import pyvista as pv
    g = to_grid(d)
    cop = copper_solid(d)
    if cop is not None and cop.n_cells:
        pl.add_mesh(cop, color="peru", opacity=0.9, label="copper")
    for s in d["sheets"]:
        sh = js_sheet(d, s)
        js = sh["Js"]
        finite = js[np.isfinite(js) & (js > 0)]
        if finite.size:
            clim = (float(np.percentile(finite, 5)), float(finite.max()))
            pl.add_mesh(sh, scalars="Js", cmap="inferno",
                        log_scale=log_js and clim[0] > 0, clim=clim,
                        nan_opacity=0.0,
                        scalar_bar_args={"title": f"Js {s['name']}"})
    center = g.center
    sl = g.slice(normal=slice_axis, origin=center)
    pl.add_mesh(sl, scalars="Emag", cmap="viridis", opacity=0.85)
    if iso:
        emax = float(g["Emag"].max()) or 1.0
        surf = g.contour([iso * emax], scalars="Emag")
        if surf.n_points:
            pl.add_mesh(surf, color="cyan", opacity=0.35)
    try:
        seeds = pv.PointSet(np.array(
            [center + np.array([dx, dy, 0.0])
             for dx in (-2, 0, 2) for dy in (-2, 0, 2)]))
        stream = g.streamlines_from_source(
            seeds, vectors="S", max_length=50.0)
        if stream.n_points:
            pl.add_mesh(stream.tube(radius=0.03), color="white")
    except Exception:
        pass  # degenerate S fields (all-zero frames)
    pl.add_axes()
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--iso", type=float, default=0.15,
                    help="isosurface at fraction of max |E| (0 = off)")
    ap.add_argument("--slice", dest="slice_axis", default="y",
                    choices=["x", "y", "z"])
    ap.add_argument("--screenshot", type=Path)
    ap.add_argument("--gif", type=Path)
    ap.add_argument("--frame-every", type=int, default=1)
    ap.add_argument("--lobes", type=Path, help="npz with theta/phi/D_db "
                    "(pyff.nf2ff output) rendered as a far-field "
                    "balloon over the scene")
    a = ap.parse_args(argv)

    import pyvista as pv
    off = bool(a.screenshot or a.gif)
    if a.path.is_dir():
        frames = sorted(a.path.glob("frame_*.h5"))[::a.frame_every]
        assert frames, f"no frame_*.h5 in {a.path}"
        if a.gif:
            pl = pv.Plotter(off_screen=True, window_size=(960, 640))
            pl.open_gif(str(a.gif))
            for fp in frames:
                pl.clear()
                build_scene(pl, load_dump(fp), iso=a.iso,
                            slice_axis=a.slice_axis)
                pl.write_frame()
            pl.close()
            print(f"wrote {a.gif} ({len(frames)} frames)")
            return 0
        # interactive scrub: show last frame + slider
        pl = pv.Plotter()
        state = {"i": len(frames) - 1}

        def show(idx):
            pl.clear()
            build_scene(pl, load_dump(frames[int(idx)]), iso=a.iso,
                        slice_axis=a.slice_axis)

        show(state["i"])
        pl.add_slider_widget(show, [0, len(frames) - 1],
                             value=state["i"], title="frame",
                             fmt="%.0f")
        pl.show()
        return 0

    d = load_dump(a.path)
    pl = pv.Plotter(off_screen=off, window_size=(1100, 750))
    g = build_scene(pl, d, iso=a.iso, slice_axis=a.slice_axis)
    if a.lobes:
        lz = np.load(a.lobes)
        span = max(float(d["lines_x"][-1] - d["lines_x"][0]),
                   float(d["lines_y"][-1] - d["lines_y"][0]))
        pl.add_mesh(lobe_mesh(lz["theta"], lz["phi"], lz["D_db"],
                              center=g.center, scale=0.45 * span),
                    scalars="D_dB", cmap="turbo", opacity=0.55,
                    scalar_bar_args={"title": "far field (dB)"})
    if a.screenshot:
        pl.screenshot(str(a.screenshot))
        print(f"wrote {a.screenshot}")
    else:
        pl.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
