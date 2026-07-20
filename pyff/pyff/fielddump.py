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
