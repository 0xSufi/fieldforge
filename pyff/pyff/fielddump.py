# SPDX-License-Identifier: Apache-2.0
"""Field-volume dumps for the 3D viewer (P1.5 V1, ff-p12-main lane).

One HDF5 file per snapshot (or a series for time-scrub): all six field
components (float32, x-fastest reshaped to (nx, ny, nz)), the mm grid
lines, optional material volume and copper sheet masks, and free-form
metadata. Readable by pyff.ffview (PyVista) and convertible to .vtr
for ParaView.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

COMP = ("ex", "ey", "ez", "hx", "hy", "hz")


def dump_fields(sim, tables, path, mat=None, sheets=None, meta=None,
                t_step=None):
    """Write one snapshot.

    sim: FF3D; tables: GridTables (mm lines recovered from primal
    spacings x scale); mat: optional (nx,ny,nz) uint8 volume;
    sheets: optional list of dicts {name, k, mask(nx,ny)} for copper
    sheet planes (enables Js heatmaps); meta: dict -> JSON attr.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for c in range(6):
            f.create_dataset(COMP[c], data=sim.read(c).astype(np.float32),
                             compression="gzip", compression_opts=1)
        for ax, name in ((tables.x, "x"), (tables.y, "y"), (tables.z, "z")):
            primal = np.asarray(ax.primal, dtype=np.float64)
            lines = np.concatenate([[0.0], np.cumsum(primal[:-1])])
            f.create_dataset(f"lines_{name}", data=lines * tables.scale_mm)
        if mat is not None:
            f.create_dataset("mat", data=np.asarray(mat, dtype=np.uint8),
                             compression="gzip", compression_opts=1)
        if sheets:
            g = f.create_group("sheets")
            for s in sheets:
                sg = g.create_group(s["name"])
                sg.attrs["k"] = int(s["k"])
                sg.create_dataset("mask", data=np.asarray(s["mask"], bool))
        f.attrs["meta"] = json.dumps(meta or {})
        if t_step is not None:
            f.attrs["t_step"] = int(t_step)
    return path


class SeriesDumper:
    """Snapshot every `every` steps into dir/frame_%05d.h5.

    Usage:
        d = SeriesDumper(sim, tables, outdir, every=100, **kw)
        for blk in range(nblocks):
            sim.step(100, src=...)      # or module-composed stepping
            d.snap()
    """

    def __init__(self, sim, tables, outdir, every=100, **kw):
        self.sim, self.tables, self.kw = sim, tables, kw
        self.dir = Path(outdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every = every
        self.n = 0

    def snap(self):
        p = self.dir / f"frame_{self.n:05d}.h5"
        dump_fields(self.sim, self.tables, p,
                    t_step=self.n * self.every, **self.kw)
        self.n += 1
        return p


class FaceDumper:
    """Box-face time series for NF2FF (P1.5 V3).

    box = (i0, i1, j0, j1, k0, k1) cell-index bounds (inside any CPML).
    snap() slices the current fields on the 6 faces and accumulates in
    memory; faces() returns the pyff.nf2ff input dict plus dt_frame_s.
    """

    def __init__(self, sim, tables, box, every_steps, dt_s):
        self.sim, self.box = sim, box
        self.every, self.dt_s = every_steps, dt_s
        i0, i1, j0, j1, k0, k1 = box
        primal = [np.asarray(a.primal, np.float64) for a in
                  (tables.x, tables.y, tables.z)]
        lines = [np.concatenate([[0.0], np.cumsum(p[:-1])])
                 * tables.scale_mm for p in primal]
        self.lines = lines
        self._acc = {f: [] for f in ("x_lo", "x_hi", "y_lo", "y_hi",
                                     "z_lo", "z_hi")}

    def snap(self):
        i0, i1, j0, j1, k0, k1 = self.box
        F = [self.sim.read(c) for c in range(6)]
        sl = {
            "x_lo": np.s_[i0, j0:j1, k0:k1],
            "x_hi": np.s_[i1, j0:j1, k0:k1],
            "y_lo": np.s_[i0:i1, j0, k0:k1],
            "y_hi": np.s_[i0:i1, j1, k0:k1],
            "z_lo": np.s_[i0:i1, j0:j1, k0],
            "z_hi": np.s_[i0:i1, j0:j1, k1],
        }
        for name, s in sl.items():
            self._acc[name].append(
                np.stack([f[s] for f in F], axis=-1).astype(np.float32))

    def faces(self, f_hz):
        """Frequency-domain faces dict for pyff.nf2ff.far_field."""
        from .nf2ff import face_dft
        i0, i1, j0, j1, k0, k1 = self.box
        lx, ly, lz = self.lines
        axes_ab = {
            "x_lo": (ly[j0:j1], lz[k0:k1], lx[i0]),
            "x_hi": (ly[j0:j1], lz[k0:k1], lx[i1]),
            "y_lo": (lx[i0:i1], lz[k0:k1], ly[j0]),
            "y_hi": (lx[i0:i1], lz[k0:k1], ly[j1]),
            "z_lo": (lx[i0:i1], ly[j0:j1], lz[k0]),
            "z_hi": (lx[i0:i1], ly[j0:j1], lz[k1]),
        }
        comp_ab = {"x_lo": (1, 2, 0), "x_hi": (1, 2, 0),
                   "y_lo": (0, 2, 1), "y_hi": (0, 2, 1),
                   "z_lo": (0, 1, 2), "z_hi": (0, 1, 2)}
        out = {}
        dt_frame = self.every * self.dt_s
        for name, frames in self._acc.items():
            arr = np.stack(frames, axis=0)      # (nt, na, nb, 6)
            ph = face_dft(arr, dt_frame, f_hz)   # (na, nb, 6)
            a_ax, b_ax, cpos = axes_ab[name]
            A, B = np.meshgrid(a_ax, b_ax, indexing="ij")
            pts = np.zeros(A.shape + (3,))
            ia, ib, ic = comp_ab[name]
            pts[..., ia] = A
            pts[..., ib] = B
            pts[..., ic] = cpos
            da = np.gradient(a_ax) if len(a_ax) > 1 else np.array([1.0])
            db = np.gradient(b_ax) if len(b_ax) > 1 else np.array([1.0])
            dA = np.outer(da, db)
            out[name] = {"E": ph[..., :3], "H": ph[..., 3:],
                         "pts_mm": pts, "dA_mm2": dA}
        return out
