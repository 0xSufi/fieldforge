# SPDX-License-Identifier: Apache-2.0
"""ffdtd GPU board solver (ff-p12-ports lane): BoardGeometry -> S-parameters.

Pipeline: grid tables (ffdtd_driver) -> material rasterization (dielectric
slabs by z-span, copper sheets as one-cell PEC layers, per-port resistor
columns) -> CPML -> lumped z-column ports with on-device V/I DFT
(core/src/yee3d_ports.cu) -> a/b waves -> SolveResult objects compatible
with pyff.touchstone.assemble_network.

Port electrical model: R distributed over the gap column (kappa material),
soft Ez source, V = line integral, I = mid-cell resistor current, so
  a = (V + I R) / (2 sqrt R),   b = (V - I R) / (2 sqrt R)
independent of source normalization. Note V/I == R by construction (the
current is measured through the resistor): the measured-Z0 audit is
meaningful for openEMS MSL ports but trivially R here - S-parameters carry
the line information instead.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ffdtd_driver import C0_MM, GridTables, grid_tables_from_lines
from .model import BoardGeometry, LayerRole

ETA0 = 376.730313668
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        so = Path(__file__).parent.parent / "core" / "build" / "libffdtd.so"
        L = ctypes.CDLL(str(so))
        for fn in ("ff_yee3d_create", "ff_yee3d_set_dt", "ff_yee3d_set_graded",
                   "ff_yee3d_set_materials", "ff_yee3d_set_cpml",
                   "ff_ports_create", "ff_ports_add", "ff_ports_alloc_acc",
                   "ff_ports_run", "ff_ports_get"):
            getattr(L, fn).restype = ctypes.c_int
        _LIB = L
    return _LIB


def _fp(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


@dataclass
class GpuPort:
    number: int
    x_mm: float
    y_mm: float
    z_lo_mm: float          # trace-side sheet z (may be above or below ref)
    z_hi_mm: float          # reference sheet z
    direction: str = "+x"   # toward the network interior (loop side/sign)
    width_mm: float = 3.0   # trace width (H-loop extent)
    r_ohm: float = 50.0
    plane_cells: int = 2    # measuring plane, cells from the feed
    probe: bool = False     # measure only: no resistor, no source, no
                            # copper removed (pyff.port_planes)


_NM = 1e6
COARSE_CELL_W = 0.6            # cell / feature width above which a feature
                               # is fattened to stay connected
ANTIPAD_MM = 0.25              # typical via clearance when sub-cell


@dataclass
class _MatGrid:
    """Working state of rasterize_materials: the material array being
    painted plus the per-cell copper ownership the clearance and antipad
    rules need."""
    mat: np.ndarray                # (nx, ny, nz) uint8 material index
    lx: object
    ly: object
    lz: object
    cx: np.ndarray                 # cell-center coordinates
    cy: np.ndarray
    cz: np.ndarray
    pec_idx: int = 0
    base: np.ndarray = None        # dielectric-only (clearance restore)
    net_idx: dict = None           # net name -> small int (0 = none)
    net_id: dict = None            # plane k -> per-cell net owner
    solid: np.ndarray = None       # PEC through the cell's height: barrels

    @property
    def shape(self):
        return self.mat.shape

    def sheet_k(self, stackup, layer_name):
        """z index of a copper layer's sheet plane."""
        nz = self.mat.shape[2]
        z_sheet = stackup.copper_sheet_z_nm(layer_name) / _NM
        k = int(np.argmin(np.abs(np.asarray(self.lz) - z_sheet)))
        return min(k, nz - 2)

    def supersample_hits(self, path, ii, jj, coarse_x=None, coarse_y=None):
        """Mark a cell when ANY of its subsamples falls inside the path:
        4 x 4 by default; with coarse_x / coarse_y (cells x cells bool),
        four along each coarse direction only, at the cell's centre in a
        fine one, nothing where neither is coarse. A cell long only along
        a trace is no reason to widen it: on a 1/3-2/3 mesh the cell
        outside the edge holds a third of a cell of trace and took it
        whole (p44's diagonal board, 2026-12-23). Winding- and
        library-quirk-independent, and cheap on thin-polygon bounding
        boxes."""
        nx, ny, _nz = self.mat.shape
        exl = np.asarray(self.lx)[np.clip(ii, 0, nx - 1)]
        exh = np.asarray(self.lx)[np.clip(np.array(ii) + 1, 0, nx - 1)]
        eyl = np.asarray(self.ly)[np.clip(jj, 0, ny - 1)]
        eyh = np.asarray(self.ly)[np.clip(np.array(jj) + 1, 0, ny - 1)]
        shape = (len(ii), len(jj))
        if coarse_x is None:
            coarse_x = coarse_y = np.ones(shape, bool)
        fr = (np.arange(4) + 0.5) / 4.0
        mid = np.full(4, 0.5)
        hit = np.zeros(shape, bool)
        for cx_, cy_ in ((True, True), (True, False), (False, True)):
            sel = (coarse_x == cx_) & (coarse_y == cy_)
            if not sel.any():
                continue
            fx, fy = (fr if cx_ else mid), (fr if cy_ else mid)
            sx = exl[:, None] + (exh - exl)[:, None] * fx[None, :]
            sy = eyl[:, None] + (eyh - eyl)[:, None] * fy[None, :]
            shape4 = shape + (4, 4)
            SX = np.broadcast_to(sx[:, None, :, None], shape4)
            SY = np.broadcast_to(sy[None, :, None, :], shape4)
            pts = np.column_stack([SX[sel].ravel(), SY[sel].ravel()])
            hit[sel] = path.contains_points(pts).reshape(-1, 16).any(axis=1)
        return hit

    def stamp_pec(self, ii, jj, k, where, nid=None):
        """Paint PEC (and, with nid, net ownership) on plane k."""
        sub = self.mat[np.ix_(ii, jj, [k])]
        sub[where[:, :, None]] = self.pec_idx
        self.mat[np.ix_(ii, jj, [k])] = sub
        if nid is not None:
            nsub = self.net_id[k][np.ix_(ii, jj)]
            nsub[where] = nid
            self.net_id[k][np.ix_(ii, jj)] = nsub

    def disk(self, xv, yv, rr):
        """Cells within rr of (xv, yv); never empty (nearest cell)."""
        cx, cy = self.cx, self.cy
        ii = list(np.where(np.abs(cx - xv) <= rr)[0]) \
            or [int(np.argmin(np.abs(cx - xv)))]
        jj = list(np.where(np.abs(cy - yv) <= rr)[0]) \
            or [int(np.argmin(np.abs(cy - yv)))]
        gx, gy = np.meshgrid(cx[ii], cy[jj], indexing="ij")
        d = (gx - xv) ** 2 + (gy - yv) ** 2 <= rr * rr
        if not d.any():
            d[int(np.argmin(np.abs(cx[ii] - xv))),
              int(np.argmin(np.abs(cy[jj] - yv)))] = True
        return ii, jj, d


def _resin_of(layers, q):
    """Index in layers of the dielectric that fills the gaps of inner
    copper layer q: a prepreg next to it if there is one (its resin is
    what flows there), else the dielectric on the side of its sheet."""
    diel = (LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG)
    near = [n for n in (q - 1, q + 1)
            if 0 <= n < len(layers) and layers[n].role in diel
            and layers[n].thickness_nm > 0]
    if len(near) < 2:
        return None                 # an outer layer: air or mask beside it
    pre = [n for n in near if layers[n].role is LayerRole.DIELECTRIC_PREPREG]
    return (pre or near)[0]


def _paint_dielectrics(geometry, t, g, loss_f0_hz):
    """Dielectric slabs by z-span -> (eps, kap) tables; mat 0 = air.

    The thickness of an inner copper layer is dielectric too, wherever
    there is no copper: left as air it was a 35 um air gap through the
    whole board at the level of every inner trace."""
    eps: list[float] = [1.0]
    kap: list[float] = [0.0]
    layers = list(geometry.stackup.layers)
    index = {}
    for q, layer in enumerate(layers):
        if layer.role in (LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG) \
                and layer.thickness_nm > 0:
            zt, zb = (v / _NM for v in geometry.stackup.z_span_nm(layer.name))
            idx = index[q] = len(eps)
            eps.append(layer.epsilon_r or 1.0)
            tand = layer.loss_tangent or 0.0
            if loss_f0_hz and tand > 0.0:
                w0_norm = 2.0 * np.pi * loss_f0_hz * t.scale_mm / C0_MM
                kap.append(w0_norm * tand * t.dt_norm / 2.0)
            else:
                kap.append(0.0)
            kmask = (g.cz >= min(zt, zb)) & (g.cz < max(zt, zb))
            g.mat[:, :, :-1][:, :, kmask] = idx
    for q, layer in enumerate(layers):
        if layer.role is not LayerRole.COPPER or layer.thickness_nm <= 0:
            continue
        n = _resin_of(layers, q)
        if n is None:
            continue
        zt, zb = (v / _NM for v in geometry.stackup.z_span_nm(layer.name))
        kmask = (g.cz >= min(zt, zb)) & (g.cz < max(zt, zb))
        g.mat[:, :, :-1][:, :, kmask] = index[n]
    return eps, kap


CUT_TOL_MM = 1e-5      # clip_geometry rounds the window to whole nm


def _past_the_cutout(shape, pts, ii, jj, inside, cutout_mm):
    """(ii, jj, inside) with a cut polygon carried on to the edge of the
    grid: where it reaches a side of the cutout, its row of cells along
    that side is repeated outward, corners included.

    clip_geometry cuts every pour 3 mm from the nets. In the board the
    planes go on; ending them there leaves strips of plane that ring
    against each other as open-edged resonators, with nothing but the
    dielectric loss to stop them (the bridge3090 pair: -8 dB after
    400 000 steps). Carried into the absorber they are the planes of a
    large board, which is also what the dielectric already is and what
    the MoM assumes."""
    nx, ny, _nz = shape
    x0, y0, x1, y1 = cutout_mm
    if pts[:, 0].min() <= x0 + CUT_TOL_MM and ii[0] > 0:
        n = int(ii[0])
        inside = np.vstack([np.repeat(inside[:1], n, axis=0), inside])
        ii = np.concatenate([np.arange(n), ii])
    if pts[:, 0].max() >= x1 - CUT_TOL_MM and ii[-1] < nx - 2:
        new = np.arange(ii[-1] + 1, nx - 1)
        inside = np.vstack([inside, np.repeat(inside[-1:], len(new), axis=0)])
        ii = np.concatenate([ii, new])
    if pts[:, 1].min() <= y0 + CUT_TOL_MM and jj[0] > 0:
        n = int(jj[0])
        inside = np.hstack([np.repeat(inside[:, :1], n, axis=1), inside])
        jj = np.concatenate([np.arange(n), jj])
    if pts[:, 1].max() >= y1 - CUT_TOL_MM and jj[-1] < ny - 2:
        new = np.arange(jj[-1] + 1, ny - 1)
        inside = np.hstack([inside, np.repeat(inside[:, -1:], len(new), axis=1)])
        jj = np.concatenate([jj, new])
    return ii, jj, inside


def _stamp_polygon(g, poly, k, nid, cutout_mm=None):
    from matplotlib.path import Path as MplPath

    nx, ny, _nz = g.shape
    cx, cy, lx, ly = g.cx, g.cy, g.lx, g.ly
    pts = np.array([(v[0] / _NM, v[1] / _NM) for v in poly.outline])
    path = MplPath(pts)
    ii = np.where((cx >= pts[:, 0].min()) & (cx <= pts[:, 0].max()))[0]
    jj = np.where((cy >= pts[:, 1].min()) & (cy <= pts[:, 1].max()))[0]
    if not len(ii) or not len(jj):
        return
    gx, gy = np.meshgrid(cx[ii], cy[jj], indexing="ij")
    pts_flat = np.column_stack([gx.ravel(), gy.ravel()])
    inside = path.contains_points(pts_flat).reshape(gx.shape)
    # sub-cell features: a 0.25 mm trace between 1 mm cell
    # centers paints NOTHING (cp_exp_pulse lost 73 mm of its
    # run this way - an invisible trace, the exact silent-bad-
    # mesh class). Second pass inflates the path by ~half the
    # local cell so thin features always stamp a continuous
    # row; the coarse-level widening is what the convergence
    # ladder quantifies. Only in cells that are coarse THEMSELVES: one
    # large cell anywhere in a trace's bounding box used to fatten all of
    # it, 150 um drawn 215 um wide on a well-meshed diagonal.
    dx = np.diff(lx)[np.clip(ii, 0, nx - 2)][:, None]
    dy = np.diff(ly)[np.clip(jj, 0, ny - 2)][None, :]
    coarse = np.maximum(dx, dy)
    # ONLY thin features inflate: a pour is already many cells
    # wide, and inflating its outline invades the clearance
    # corridor around the very traces it surrounds (welds the
    # net to the plane). Mean width = 2*area/perimeter.
    x0, y0 = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x0, np.roll(y0, -1))
                     - np.dot(y0, np.roll(x0, -1)))
    per = float(np.sum(np.hypot(np.diff(np.append(x0, x0[0])),
                                np.diff(np.append(y0, y0[0])))))
    mean_w = 2.0 * area / max(per, 1e-9)
    lim = COARSE_CELL_W * mean_w
    coarse = coarse > lim
    if coarse.any():
        shape = (len(ii), len(jj))
        inside |= coarse & g.supersample_hits(
            path, ii, jj, np.broadcast_to(dx > lim, shape),
            np.broadcast_to(dy > lim, shape))
    for h in poly.holes:
        hp = MplPath(np.array([(v[0] / _NM, v[1] / _NM) for v in h]))
        inside &= ~hp.contains_points(pts_flat).reshape(gx.shape)
    if cutout_mm is not None:
        ii, jj, inside = _past_the_cutout(g.shape, pts, ii, jj, inside,
                                          cutout_mm)
    g.stamp_pec(ii, jj, k, inside, nid)


def _paint_copper(geometry, g):
    """Copper sheets as one-cell PEC layers, with per-cell net owner."""
    nx, ny, _nz = g.shape

    # paint order: big-area nets (pours, guards) FIRST, thin signal
    # nets LAST - a coarse cell can host both a signal trace and a
    # nearby plane feature, and single-owner cells must go to the
    # measured net (cp_exp_pulse's mid-route vanished under the GND
    # overwrite)
    def _net_area(net):
        tot = 0.0
        for cc in geometry.copper:
            if cc.net != net:
                continue
            for q in cc.polygons:
                pp = np.array(q.outline, float)
                tot += 0.5 * abs(np.dot(pp[:, 0], np.roll(pp[:, 1], -1))
                                 - np.dot(pp[:, 1], np.roll(pp[:, 0], -1)))
        return tot
    order = sorted(geometry.copper,
                   key=lambda c: -_net_area(c.net))
    cutout = (tuple(v / _NM for v in geometry.cutout)
              if geometry.cutout else None)
    for c in order:
        k = g.sheet_k(geometry.stackup, c.layer_name)
        nid = g.net_idx.setdefault(c.net, len(g.net_idx))
        if k not in g.net_id:
            g.net_id[k] = np.zeros((nx, ny), np.int16)
        for poly in c.polygons:
            _stamp_polygon(g, poly, k, nid, cutout)


def _enforce_clearance(g):
    """INTER-NET CLEARANCE (P2, found on cp_exp_pulse L0): with sub-cell
    trace-to-pour clearance, adjacent cells of different nets weld the
    whole route to the plane - PEC is PEC regardless of net. Enforce
    >= 1 air cell between nets by eroding the LARGER net (the pour
    retreats, the signal survives), restoring the dielectric beneath.
    Runs again after via pads (they create fresh adjacencies)."""
    # victim choice by GLOBAL cell count: the plane/pour net always
    # retreats, the (thin, refined, measured) signal survives - a
    # per-plane count picked the wrong victim on F.Cu where the pour
    # is locally smaller than the 80 mm signal run
    gcounts = {}
    for nid_plane_ in g.net_id.values():
        for n_ in np.unique(nid_plane_):
            if n_ > 0:
                gcounts[n_] = gcounts.get(n_, 0) + int((nid_plane_ == n_).sum())
    for k, nid_plane in g.net_id.items():
        nets_here = [n for n in np.unique(nid_plane) if n > 0]
        if len(nets_here) < 2:
            continue
        counts = gcounts
        for a in nets_here:
            for b in nets_here:
                if a >= b:
                    continue
                small, big = (a, b) if counts[a] <= counts[b] else (b, a)
                sm = nid_plane == small
                grow = np.zeros_like(sm)
                grow[1:, :] |= sm[:-1, :]
                grow[:-1, :] |= sm[1:, :]
                grow[:, 1:] |= sm[:, :-1]
                grow[:, :-1] |= sm[:, 1:]
                grow[1:, 1:] |= sm[:-1, :-1]
                grow[:-1, :-1] |= sm[1:, 1:]
                grow[1:, :-1] |= sm[:-1, 1:]
                grow[:-1, 1:] |= sm[1:, :-1]
                contact = (nid_plane == big) & grow
                if contact.any():
                    g.mat[:, :, k][contact] = g.base[:, :, k][contact]
                    nid_plane[contact] = 0


def _paint_bridges(geometry, g):
    """COMPONENT BRIDGES (P2 v0): C-kind 2-pad passives become thin PEC
    paths between their pads (in-band |Z| < 3 ohm for RF-path caps -
    documented approximation on the Bridge dataclass). The bridged
    nets are ALIASED for the clearance erosion - they are one
    galvanic island in-band, and without aliasing the erosion would
    sever the bridge from one side.

    Only parts whose BOTH nets are modeled: extraction lists every part
    touching GND, and a strip to a net that is not there joins nothing
    but whatever it happens to cross (StickHub: C12, GND to a supply
    net, shorted the /U1D- trace to ground)."""
    from matplotlib.path import Path as MplPath

    cx, cy = g.cx, g.cy
    for br in getattr(geometry, "bridges", ()):
        if br.kind != "C":
            continue
        kb = g.sheet_k(geometry.stackup, br.layer_name)
        na = g.net_idx.get(br.net_a)
        nb = g.net_idx.get(br.net_b)
        if not (na and nb):
            continue
        if na != nb:
            for nid_plane in g.net_id.values():
                nid_plane[nid_plane == nb] = na
            # ... and by name, for the vias painted after this
            for net, nid in g.net_idx.items():
                if nid == nb:
                    g.net_idx[net] = na
        x0, y0 = br.x0_nm / _NM, br.y0_nm / _NM
        x1, y1 = br.x1_nm / _NM, br.y1_nm / _NM
        # thin rect between pads, width 0.3 mm, supersampled stamp
        dxv, dyv = x1 - x0, y1 - y0
        ln = max(np.hypot(dxv, dyv), 1e-6)
        ux, uy = -dyv / ln * 0.15, dxv / ln * 0.15
        pts_b = np.array([[x0 + ux, y0 + uy], [x1 + ux, y1 + uy],
                          [x1 - ux, y1 - uy], [x0 - ux, y0 - uy]])
        pb = MplPath(pts_b)
        ii = list(np.where((cx >= pts_b[:, 0].min() - 0.3)
                           & (cx <= pts_b[:, 0].max() + 0.3))[0])
        jj = list(np.where((cy >= pts_b[:, 1].min() - 0.3)
                           & (cy <= pts_b[:, 1].max() + 0.3))[0])
        if not ii or not jj:
            continue
        hit = g.supersample_hits(pb, ii, jj)
        g.stamp_pec(ii, jj, kb, hit, na if (kb in g.net_id and na) else None)


def _paint_vias(geometry, g):
    """Via barrels: PEC columns between the two copper sheets (P2 - the
    gauntlet's cp_exp_pulse read S21=0 at every level because its one
    via was simply absent). Two fidelity rules learned from the same
    entry once barrels landed:
     - ANTIPAD: on coarse meshes the pour's clearance ring is
       sub-cell, so the barrel would short to every other-net plane
       it crosses - carve the clearance ourselves at crossed planes.
     - ENDPOINT PADS: the barrel is thinner than a cell and its
       nearest-column fallback can miss the trace fill by one cell -
       stamp at least a cell-sized pad at the via's OWN two sheets."""
    nx, ny, nz = g.shape
    cx, cy, lx, ly, lz = g.cx, g.cy, g.lx, g.ly, g.lz
    for v in geometry.vias:
        za = geometry.stackup.copper_sheet_z_nm(v.from_layer) / _NM
        zb = geometry.stackup.copper_sheet_z_nm(v.to_layer) / _NM
        k_a = int(np.argmin(np.abs(np.asarray(lz) - min(za, zb))))
        k_b = int(np.argmin(np.abs(np.asarray(lz) - max(za, zb))))
        k_b = min(k_b, nz - 2)
        r = 0.5 * v.diameter_nm / _NM
        xv, yv = v.x_nm / _NM, v.y_nm / _NM
        # antipad first: clear OTHER-NET copper around the barrel at
        # every crossed sheet plane INCLUDING the endpoints (2-layer
        # boards put the pour on the via's own planes; per-cell net
        # identity keeps the same-net trace attached while the pour's
        # sub-cell clearance ring is restored)
        vnid = g.net_idx.setdefault(v.net, len(g.net_idx))
        ic = min(int(np.argmin(np.abs(cx - xv))), nx - 2)
        jc = min(int(np.argmin(np.abs(cy - yv))), ny - 2)
        cell = max(float(np.diff(lx)[ic]), float(np.diff(ly)[jc]))
        # pad covers the center cell; the carve stays PHYSICAL - a
        # cell-scaled carve at a coarse-region stitching via measured
        # ~10 mm and erased the signal trace it passed. Re-weld
        # prevention is the clearance erosion's job (re-run below).
        # pad blob is only needed on FINE meshes (rounding can put the
        # barrel and its trace in adjacent cells); on coarse cells the
        # shared center cell is the contact, and an uncapped 0.6*cell
        # pad at a tall-cell stitching via overwrote 11 mm of the
        # signal trace it neighbored
        pad_r = max(r, min(0.6 * cell, r + 0.3))
        r_anti = 0.5 * v.drill_nm / _NM + ANTIPAD_MM
        for k in range(k_a, k_b + 1):
            if k not in g.net_id:
                continue
            ai, aj, ad = g.disk(xv, yv, r_anti)
            sub = g.mat[np.ix_(ai, aj, [k])]
            nsub = g.net_id[k][np.ix_(ai, aj)]
            cut = (sub[:, :, 0] == g.pec_idx) & ad & (nsub != vnid)
            sub[cut[:, :, None]] = g.base[np.ix_(ai, aj, [k])][
                cut[:, :, None]]
            g.mat[np.ix_(ai, aj, [k])] = sub
            nsub[cut] = 0
            g.net_id[k][np.ix_(ai, aj)] = nsub
        # barrel through the interior planes. On a copper sheet its cells
        # are the via's net: left unowned, the clearance pass below could
        # not tell them from the plane they cross, and where the cells
        # are larger than the clearance ring the two stayed welded
        # (bridge3090 NV12 pair: both traces shorted to every plane at
        # one via, 0.13 mm of ring in 0.2 mm cells).
        ii, jj, disk = g.disk(xv, yv, r)
        for k in range(k_a, k_b + 1):
            g.stamp_pec(ii, jj, k, disk, vnid if k in g.net_id else None)
            if k < k_b:
                # the barrel runs up through this cell; cell k_b is its
                # last sheet, which it only touches
                sol = g.solid[np.ix_(ii, jj, [k])]
                sol[disk[:, :, None]] = True
                g.solid[np.ix_(ii, jj, [k])] = sol
        # endpoint pads: guarantee lateral overlap with the trace fill
        for k in (k_a, k_b):
            pi, pj, pd = g.disk(xv, yv, pad_r)
            g.stamp_pec(pi, pj, k, pd, vnid if k in g.net_id else None)


def rasterize_materials(geometry: BoardGeometry, t: GridTables,
                        lx, ly, lz,
                        loss_f0_hz: float | None = None
                        ) -> tuple[np.ndarray, list, list]:
    """Per-cell uint8 material array (x-fastest layout) + eps/kappa tables.

    mat 0 = air; dielectric layers get materials 1..; copper cells use the
    PEC marker (eps < 0). Port resistors are appended by the caller.

    loss_f0_hz: reference frequency for dielectric loss. tan(delta) maps to
    a constant conductivity sigma = w0 eps tan(delta) (exact at f0, the
    openEMS kappa convention); in normalized units the update kappa is
    kappa = w0_norm tan(delta) dt/2 (eps_r cancels). None = lossless.

    Stages: dielectric slabs -> copper sheets (net-owned PEC) -> inter-net
    clearance -> component bridges -> via barrels/antipads/pads ->
    clearance again (via pads make new adjacencies).
    """
    g, eps, kap = _rasterize(geometry, t, lx, ly, lz, loss_f0_hz)
    return g.mat, eps, kap


def _rasterize(geometry, t, lx, ly, lz, loss_f0_hz=None):
    """rasterize_materials with its working state: (_MatGrid, eps, kap)."""
    nx, ny, nz = len(lx), len(ly), len(lz)
    # cell (i,j,k) for i<nx-1 etc.; grid arrays are node-sized - pad last
    g = _MatGrid(
        mat=np.zeros((nx, ny, nz), dtype=np.uint8), lx=lx, ly=ly, lz=lz,
        cx=0.5 * (np.asarray(lx[:-1]) + np.asarray(lx[1:])),
        cy=0.5 * (np.asarray(ly[:-1]) + np.asarray(ly[1:])),
        cz=0.5 * (np.asarray(lz[:-1]) + np.asarray(lz[1:])))
    eps, kap = _paint_dielectrics(geometry, t, g, loss_f0_hz)
    g.pec_idx = len(eps)
    eps.append(-1.0)   # PEC marker
    kap.append(0.0)
    g.base = g.mat.copy()
    g.solid = np.zeros(g.mat.shape, bool)
    g.net_idx = {"": 0}
    g.net_id = {}
    _paint_copper(geometry, g)
    _enforce_clearance(g)
    _paint_bridges(geometry, g)
    _paint_vias(geometry, g)
    _enforce_clearance(g)
    return g, eps, kap


def sheet_eps(kind: int, eps_free: float) -> float:
    """eps marker of a sheet cell for ff_yee3d_set_materials: kind 0 pins
    Ex and Ey, 1 Ex alone, 2 Ey alone; what is not pinned sees eps_free."""
    return -(1.0 + eps_free + 1000.0 * kind)


def copper_cells(mat, eps) -> np.ndarray:
    """Cells that are copper: PEC, or sheet material of kind 0. Kind 1
    and 2 cells are the row and column past a sheet's edge that pin the
    one edge they share with it (_sheets); they are not copper."""
    e = np.asarray(eps, np.float64)[np.asarray(mat)]
    pec = (e < 0.0) & (e > -2.0)
    return pec | ((e <= -2.0) & ((-e - 1.0) // 1000.0 == 0))


def _sheets(g, mat, eps, kap, feeds=()):
    """Copper on the sheet planes becomes sheet material; in place.

    A cell owns the three edges that leave its lower node: Ex, Ey on its
    node plane and Ez up through it. A copper cell as PEC pinned those
    three, which is a different conductor to E than to H:
     - Ez pinned makes the sheet a cell thick to the electric field,
       and on the far side only;
     - the far two of the cell's four in-plane edges belong to its
       neighbours, so the sheet's last row of nodes was conductor across
       the strip (Ey) and not along it (Ex).
    C up, L not. On a 1.6 mm board the cell is 3 % of the dielectric; on
    bridge3090's 0.19 mm layers it is 23 %, and a 0.11 mm stripline there
    read 56.4 ohm for 63.8 and eps_eff 5.1 for 4.5
    (validation/reports/p47_sheets.json).

    Now every in-plane edge of a copper cell is pinned, by the cell that
    owns it, and no Ez. Via barrels stay PEC through the cell.
    feeds: (i, j, k, kappa) of port columns that start on a sheet: Ez of
    that sheet cell is the port's resistor."""
    made = {}

    def material(kind, e, kp):
        key = (kind, float(e), float(kp))
        if key not in made:
            made[key] = len(eps)
            eps.append(sheet_eps(kind, e))
            kap.append(kp)
        return made[key]

    for k in g.net_id:
        plane = mat[:, :, k]
        solid = g.solid[:, :, k]
        cu = (plane == g.pec_idx) & ~solid
        if not cu.any():
            continue
        px, py = cu.copy(), cu.copy()
        px[:, 1:] |= cu[:, :-1]             # Ex(i, j) is also an edge of
        py[1:, :] |= cu[:-1, :]             # cell (i, j-1); Ey of (i-1, j)
        kind = np.where(px & py, 0, np.where(px, 1, 2))
        todo = (px | py) & ~((plane == g.pec_idx) & solid)
        # what the free components see: the dielectric that was there, or
        # whatever is there now when that is not copper (a port column)
        free = np.where(plane == g.pec_idx, g.base[:, :, k], plane)
        new = plane.copy()
        for kd, b in {(int(a), int(c)) for a, c in
                      zip(kind[todo].tolist(), free[todo].tolist())}:
            if eps[b] < 0:
                continue                    # already metal of some kind
            new[todo & (kind == kd) & (free == b)] = material(
                kd, eps[b], kap[b])
        mat[:, :, k] = new
    for i, j, k, kp in feeds:
        if eps[mat[i, j, k]] <= -2.0:
            mat[i, j, k] = material(0, 1.0, kp)


TIE_CLEAR_MM = 0.1             # a plane tie keeps this far from other copper
TIE_REACH_MM = 3.0             # ... and this near its port (the cleared stub)


def _tie_planes(g, cell, k_tr, k_ref, axis, back, width_mm):
    """Join the two planes a port's trace runs between, just behind its
    feed; in place. -> where, or None when the port has no second plane
    or there is no room.

    A port feeds its trace against one plane. Between two planes of one
    net that is half a stripline port: the other half of the return
    current has to find its way round, and what the feed launches as
    well is a wave between the planes. With the planes 0.19 mm from the
    trace that is little; with 0.8 mm it took 1.2 % of the power and the
    line read eps_eff 4.41 for 4.5. On bridge3090's pair, where the
    planes meet at one via, it was S12 off S21 by 0.13
    (validation/reports/p47_sheets.json, p48_pair_fdtd.json).

    The tie is a wall of the port's width from plane to plane, as far
    behind the feed as the trace is from its plane, in the corridor
    _prepare has cleared of the trace. cell: the feed's (i, j); k_tr,
    k_ref: sheet planes of the trace and its reference; back: -1 or +1,
    the way out of the network along axis."""
    i, j = cell
    mat, pec = g.mat, g.pec_idx
    ref = g.net_id.get(k_ref)
    if ref is None or mat[i, j, k_ref] != pec or not ref[i, j]:
        return None
    nid = int(ref[i, j])
    side = 1 if k_tr > k_ref else -1
    k_o = None
    for k in range(k_tr + side, mat.shape[2] if side > 0 else -1, side):
        if k in g.net_id and mat[i, j, k] == pec:
            k_o = k if int(g.net_id[k][i, j]) == nid else None
            break
    if k_o is None:
        return None
    k0, k1 = sorted((k_ref, k_o))
    ca, cb = (g.cx, g.cy) if axis == 0 else (g.cy, g.cx)
    a0, b0 = (i, j) if axis == 0 else (j, i)
    lz = np.asarray(g.lz)
    h = abs(float(lz[k_tr] - lz[k_ref]))
    wall_b = np.where(np.abs(cb - cb[b0]) <= width_mm / 2)[0]
    if not len(wall_b):
        wall_b = np.array([b0])
    near_b = np.where((cb >= cb[wall_b[0]] - TIE_CLEAR_MM - 1e-9)
                      & (cb <= cb[wall_b[-1]] + TIE_CLEAR_MM + 1e-9))[0]
    near_b = np.arange(max(near_b[0] - 1, 0),
                       min(near_b[-1] + 2, len(cb)))

    def box(aa, bb, kk=None):
        ii, jj = (aa, bb) if axis == 0 else (bb, aa)
        return np.ix_(ii, jj) if kk is None else np.ix_(ii, jj, kk)

    cand = [a for a in range(a0 + 2 * back, len(ca) if back > 0 else -1,
                             back)
            if abs(ca[a] - ca[a0]) <= TIE_REACH_MM]
    for a in sorted(cand, key=lambda a: abs(abs(ca[a] - ca[a0]) - h)):
        near_a = np.where(np.abs(ca - ca[a]) <= TIE_CLEAR_MM + 1e-9)[0]
        near_a = np.arange(max(near_a[0] - 1, 0),
                           min(near_a[-1] + 2, len(ca)))
        here = np.array([a])
        # nothing between the planes near the wall ...
        if (mat[box(near_a, near_b, np.arange(k0 + 1, k1))] == pec).any():
            continue
        # ... and both planes there, of this net and no other
        ok = True
        for k in (k0, k1):
            cu, own = mat[:, :, k] == pec, g.net_id[k] == nid
            ok &= bool((own | ~cu)[box(near_a, near_b)].all()
                       and (cu & own)[box(here, wall_b)].all())
        if not ok:
            continue
        mat[box(here, wall_b, np.arange(k0, k1))] = pec
        g.solid[box(here, wall_b, np.arange(k0, k1))] = True
        for k in range(k0 + 1, k1):
            if k in g.net_id:
                g.net_id[k][box(here, wall_b)] = nid
        xy = (ca[a], cb[b0]) if axis == 0 else (cb[b0], ca[a])
        return {"x_mm": round(float(xy[0]), 4), "y_mm": round(float(xy[1]), 4),
                "behind_mm": round(abs(float(ca[a] - ca[a0])), 4),
                "z_mm": [round(float(lz[k0]), 4), round(float(lz[k1]), 4)]}
    return None


def joined_nets(g) -> list[tuple[str, ...]]:
    """Nets that came out of the rasterizer as one piece of metal, as
    groups of names. Nets joined by a bridged part count as one net.

    Whatever a solve returns for such a grid is the S-matrix of a short.
    It has happened three ways so far (pads on every layer, a capacitor
    strip across a trace, a via welded to the plane it crosses), each
    time found weeks later in results that looked like a bad port."""
    from scipy import ndimage

    pec = g.mat == g.pec_idx
    # copper cells that share a corner on a sheet share a node: one metal
    link = np.zeros((3, 3, 3), int)
    link[:, :, 1] = 1
    link[1, 1, :] = 1
    lab, _n = ndimage.label(pec, structure=link)
    owners: dict[int, set[int]] = {}
    for k, plane in g.net_id.items():
        m = (plane > 0) & pec[:, :, k]
        if not m.any():
            continue
        pairs = np.unique(np.stack([lab[:, :, k][m], plane[m]]), axis=1)
        for comp, nid in pairs.T.tolist():
            owners.setdefault(comp, set()).add(nid)
    name = {}
    for net, nid in g.net_idx.items():
        name.setdefault(nid, net)
    return sorted(tuple(sorted(name[n] for n in ids))
                  for ids in owners.values() if len(ids) > 1)


def _conductor_span(pec, lines, centre, p0, p1, width_mm):
    """Lines p0..p1 the current loop of a port spans: the whole conductor
    under the port at its measuring plane, not the nominal track width.
    Where a track ends in a pad the copper is wider than the track and
    off its centre line; a loop of the track's width then misses the
    edges, where the current is (HackRF marzipan: |S21| 0.89 against
    |S12| 1.10). pec: the trace sheet's cells across the port.

    Falls back to the given span when the port centre is not on copper
    or the copper runs on past 3 track widths (a pour, a T)."""
    c = int(np.clip(np.searchsorted(lines, centre, side="right") - 1,
                    0, len(pec) - 1))
    if not pec[c] and c > 0 and pec[c - 1] \
            and abs(lines[c] - centre) < 1e-9:
        c -= 1
    if not pec[c]:
        return p0, p1
    lo = hi = c
    while lo > 0 and pec[lo - 1]:
        lo -= 1
    while hi < len(pec) - 1 and pec[hi + 1]:
        hi += 1
    if lines[hi + 1] - lines[lo] > 3.0 * width_mm:
        return p0, p1
    return lo, hi + 1


class FfdtdBoardSolver:
    """One single-excitation GPU solve; mirrors run_openems's result shape."""

    TIE_PLANES = True       # a port between two planes is fed against both

    def __init__(self, geometry: BoardGeometry, lx, ly, lz,
                 ports: list[GpuPort], fmax_hz: float,
                 courant: float = 0.9, cpml_depth: int = 10,
                 nrfreq: int = 401):
        self.lib = _lib()
        self.geometry = geometry
        self.t = grid_tables_from_lines(lx, ly, lz, courant=courant)
        self.lx = np.asarray(lx, float)
        self.ly = np.asarray(ly, float)
        self.lz = np.asarray(lz, float)
        self.ports = ports
        self.fmax_hz = fmax_hz
        self.cpml_depth = cpml_depth
        self.nrfreq = nrfreq
        # dielectric-loss reference: kappa exact at band center
        self.loss_f0_hz = 0.5 * fmax_hz

    def _prepare(self):
        """Materials + port resistor columns + port cell descriptors -
        ctx-independent (shared by single- and dual-GPU paths)."""
        t = self.t
        # materials + port resistor columns
        g, eps, kap = _rasterize(self.geometry, t, self.lx, self.ly,
                                 self.lz, loss_f0_hz=self.loss_f0_hz)
        joined = joined_nets(g)
        if joined:
            raise RuntimeError(
                "in the solver's grid "
                + "; ".join(" and ".join(j) for j in joined)
                + " are one piece of metal, so the result would be that "
                "of a short. Copper of different nets closer together "
                "than a mesh cell that the rasterizer did not separate")
        mat = g.mat
        scale = t.scale_mm
        port_cells, feeds, fed = [], [], []
        for gp in self.ports:
            i = int(np.argmin(np.abs(self.lx - gp.x_mm)))
            j = int(np.argmin(np.abs(self.ly - gp.y_mm)))
            # cell c spans [line[c], line[c+1]], so a feed column at the
            # port node only ties into the trace sheet's PEC verticals when
            # its cell lies UNDER painted copper. For +x/+y ports (trace
            # continues toward +axis) cell i qualifies; for -x/-y the cell
            # hangs off the trace end - one dielectric edge in series (a
            # ~0.2 pF contact capacitor that turned port 2 terminations
            # into opens). Shift one cell into the trace footprint.
            if gp.direction == "-x":
                i -= 1
            elif gp.direction == "-y":
                j -= 1
            k_a = int(np.argmin(np.abs(self.lz - min(gp.z_lo_mm, gp.z_hi_mm))))
            k_b = int(np.argmin(np.abs(self.lz - max(gp.z_lo_mm, gp.z_hi_mm))))
            # the sheets are the node planes k_a and k_b: the port column
            # is every Ez edge between them, cells k_a .. k_b - 1
            k_lo, k_hi = k_a, k_b
            gap = k_hi - k_lo
            assert gap >= 2, f"port {gp.number}: gap {gap} cells too thin"
            r_norm = gp.r_ohm / ETA0
            # distributed resistor: each cell R_c = R/gap;
            # sigma = dz_c / (R_c * dA); kappa_norm = sigma*dt/(2*eps0*epsr)
            # (normalized eps0=1, cell eps_r from the local dielectric ~ use 1
            # in the column; the resistor dominates)
            midx = len(eps)
            dz_cells = np.diff(self.lz)[k_lo:k_hi] / scale
            dA = (np.diff(self.lx)[i] / scale) * (np.diff(self.ly)[j] / scale)
            sig_cells = dz_cells * gap / (r_norm * dA)
            if not gp.probe:
                kcol = float(np.mean(sig_cells)) * t.dt_norm / 2.0
                eps.append(1.0)
                kap.append(kcol)
                mat[i, j, k_lo + 1:k_hi] = midx
                # its first cell is also a cell of the lower sheet: the
                # copper stays, Ez there is the resistor (_sheets)
                if mat[i, j, k_lo] == g.pec_idx:
                    feeds.append((i, j, k_lo, kcol))
                else:
                    mat[i, j, k_lo] = midx

            # measurement plane: plane_cells (default 2) toward the interior from the feed;
            # H-loop encloses the TRACE sheet cell there. The feed shunt +
            # source stay at (i, j) - behind the measurement plane, so they
            # act as termination/source, not as part of the measured network.
            k_trace = int(np.argmin(np.abs(self.lz - gp.z_lo_mm)))
            k0, k1 = k_trace - 1, k_trace + 1
            d = gp.direction
            axis = 0 if d in ("+x", "-x") else 1
            step2 = gp.plane_cells if d in ("+x", "+y") \
                else -gp.plane_cells
            if axis == 0:
                mi, mj = i + step2, j
                a_loop = mi
                perp, pc = self.ly, gp.y_mm
            else:
                mi, mj = i, j + step2
                a_loop = mj
                perp, pc = self.lx, gp.x_mm
            w2 = gp.width_mm / 2
            pidx = np.where((perp >= pc - w2) & (perp <= pc + w2))[0]
            p0, p1 = int(pidx[0]), int(pidx[-1])
            p0, p1 = _conductor_span(
                np.asarray(eps)[mat[a_loop, :, k_trace] if axis == 0
                                else mat[:, a_loop, k_trace]] < 0,
                perp, pc, p0, p1, gp.width_mm)
            # flux weights for the exact Ampere identity: eps * dual-area
            # per enclosed longitudinal-E edge, 0 on PEC edges, so
            # I_sheet = circulation - jw * sum(w * E) (see yee3d_ports.cu)
            if axis == 0:
                me = mat[a_loop, p0:p1 + 1, k0:k1 + 1]
                dpd = np.asarray(t.y.dual)[p0:p1 + 1]
            else:
                me = mat[p0:p1 + 1, a_loop, k0:k1 + 1]
                dpd = np.asarray(t.x.dual)[p0:p1 + 1]
            dzd = np.asarray(t.z.dual)[k0:k1 + 1]
            eps_e = np.asarray(eps)[me]
            flux_w = np.where(eps_e < 0, 0.0, eps_e) \
                * dpd[:, None] * dzd[None, :]
            sign = 1.0 if d in ("+x", "+y") else -1.0
            port_cells.append((mi, mj, i, j, k_lo, k_hi, r_norm, dz_cells,
                               flux_w, axis, a_loop, p0, p1, k0, k1, sign))
            if gp.probe:
                continue
            fed.append((gp, (i, j), k_trace, int(np.argmin(np.abs(
                self.lz - gp.z_hi_mm))), axis, -1 if sign > 0 else 1))

            # STUB TRUNCATION (P2-trust p23): the walk-back leaves open
            # copper BEHIND the feed plane (pad + 1.5w of trace); the
            # controlled sweep measured |b/a| up to 16 WORSENING with
            # refinement from that stub - even with NO pad at all. The
            # port replaces the component: clear the trace-sheet copper
            # behind the plane within a bounded corridor (3 mm deep,
            # 3x port width wide).
            k_tr = int(np.argmin(np.abs(self.lz - gp.z_lo_mm)))
            wc = max(3, int(3.0 * gp.width_mm / max(
                float(np.diff(self.ly)[min(j, len(self.ly) - 2)]), 1e-6)))
            depth_mm = 3.0
            if axis == 0:
                step_b = -1 if d in ("+x",) else 1
                ib = i + step_b
                cxs = 0.5 * (self.lx[:-1] + self.lx[1:])
                sel_i = np.where(np.abs(cxs - cxs[min(ib, len(cxs) - 1)])
                                 <= depth_mm)[0]
                sel_i = sel_i[(sel_i - i) * step_b > 0]
                jlo, jhi = max(0, j - wc), min(len(self.ly) - 1, j + wc)
                if len(sel_i):
                    cut = np.ix_(sel_i, np.arange(jlo, jhi + 1), [k_tr])
                    mat[cut] = g.base[cut]
            else:
                step_b = -1 if d in ("+y",) else 1
                jb = j + step_b
                cys = 0.5 * (self.ly[:-1] + self.ly[1:])
                sel_j = np.where(np.abs(cys - cys[min(jb, len(cys) - 1)])
                                 <= depth_mm)[0]
                sel_j = sel_j[(sel_j - j) * step_b > 0]
                ilo, ihi = max(0, i - wc), min(len(self.lx) - 1, i + wc)
                if len(sel_j):
                    cut = np.ix_(np.arange(ilo, ihi + 1), sel_j, [k_tr])
                    mat[cut] = g.base[cut]
        # once every port has cleared its stub: a neighbour's is in the way
        self.plane_ties = {}
        for gp, cell, k_tr, k_ref, axis, back in fed if self.TIE_PLANES \
                else ():
            at = _tie_planes(g, cell, k_tr, k_ref, axis, back, gp.width_mm)
            if at:
                self.plane_ties[gp.number] = at
        if self.plane_ties:
            assert not joined_nets(g), joined_nets(g)
        _sheets(g, mat, eps, kap, feeds)
        return mat, eps, kap, port_cells

    def _attach_ports(self, lib, ctx, port_cells, excite, keep,
                      ports=None):
        """ff_ports context on an existing engine ctx (shared paths).
        ports: the GpuPort subset matching port_cells (default: all -
        dual drivers pass each rank's slab-resident subset)."""
        ports = self.ports if ports is None else ports
        freq = np.linspace(max(self.fmax_hz / self.nrfreq, 1e6),
                           self.fmax_hz, self.nrfreq)
        dt_s = self.t.dt_seconds
        fps, fps_p = _fp(freq * dt_s)
        keep.append(fps)
        pctx = ctypes.c_void_p()
        assert lib.ff_ports_create(ctypes.byref(pctx), ctx, self.nrfreq,
                                   fps_p) == 0
        for (mi, mj, fi, fj, k_lo, k_hi, r_norm, dz_cells, flux_w, axis,
             a_loop, p0, p1, k0, k1, sign), gp in zip(port_cells,
                                                      ports):
            dz_arr, dz_p = _fp(dz_cells)
            keep.append(dz_arr)
            fw_arr, fw_p = _fp(flux_w.ravel())
            keep.append(fw_arr)
            assert lib.ff_ports_add(
                pctx, mi, mj, fi, fj, k_lo, k_hi, ctypes.c_float(r_norm),
                dz_p, fw_p, axis, a_loop, p0, p1, k0, k1,
                ctypes.c_float(sign), 1 if gp.number == excite else 0) == 0
        assert lib.ff_ports_alloc_acc(pctx) == 0
        return pctx, freq

    def _extract(self, lib, pctx, freq, excite, ports=None):
        """Fetch accumulators, assemble V/I/a/b per port (shared)."""
        ports = self.ports if ports is None else ports
        dt_s = self.t.dt_seconds
        n = len(ports) * self.nrfreq
        v_re, v_re_p = _fp(np.zeros(n))
        v_im, v_im_p = _fp(np.zeros(n))
        i_re, i_re_p = _fp(np.zeros(n))
        i_im, i_im_p = _fp(np.zeros(n))
        x_re, x_re_p = _fp(np.zeros(n))
        x_im, x_im_p = _fp(np.zeros(n))
        assert lib.ff_ports_get(pctx, v_re_p, v_im_p, i_re_p, i_im_p,
                                x_re_p, x_im_p) == 0
        out = {"freq_hz": freq, "ports": {}}
        for q, gp in enumerate(ports):
            V = (v_re[q * self.nrfreq:(q + 1) * self.nrfreq]
                 + 1j * v_im[q * self.nrfreq:(q + 1) * self.nrfreq])
            if gp.z_lo_mm > gp.z_hi_mm:
                V = -V
            I = (i_re[q * self.nrfreq:(q + 1) * self.nrfreq]
                 + 1j * i_im[q * self.nrfreq:(q + 1) * self.nrfreq])
            X = (x_re[q * self.nrfreq:(q + 1) * self.nrfreq]
                 + 1j * x_im[q * self.nrfreq:(q + 1) * self.nrfreq])
            omega_step = 2 * np.pi * freq * dt_s
            I = I - 1j * (omega_step / self.t.dt_norm) * X
            # INVERTED ports (trace on the high-z sheet): flip exactly
            # ONE of V/I. Flipping BOTH (the old code: V=-V above AND
            # I=-I here) leaves b/a INVARIANT - inverted ports were
            # never corrected at all, reading a flat |b/a|~13 (V ~
            # -1.17 I R) on every inverted port in every dataset
            # (synthetic sweep, cp_exp_pulse port 2, jetson 2/4) while
            # every normal port was sane. V's flip above stands; I
            # keeps the loop sign.
            r = gp.r_ohm / ETA0
            sr = np.sqrt(r)
            a = (V + I * r) / (2 * sr)
            b = (V - I * r) / (2 * sr)
            out["ports"][gp.number] = {"V": V, "I": I, "a": a, "b": b,
                                       "r_ohm": gp.r_ohm}
        out["excited"] = excite
        return out

    def source_steps(self):
        """Steps until the source pulse is over. A run shorter than
        this has not been driven yet and means nothing."""
        return int(6.0 / (0.45 * self.fmax_hz * self.t.dt_seconds))

    def make_excitation(self, nsteps):
        dt_s = self.t.dt_seconds
        tt = np.arange(nsteps)
        f0 = 0.55 * self.fmax_hz * dt_s
        bw = 0.45 * self.fmax_hz * dt_s
        t0 = 3.0 / bw
        return (np.sin(2 * np.pi * f0 * (tt - t0))
                * np.exp(-((tt - t0) * bw * 2.0) ** 2)).astype(np.float32)

    def _run_to_end(self, lib, pctx, src_p, nsteps, end_db):
        """Run until every port's V and I have rung down end_db below
        their own peak, or nsteps. Returns (steps, level_db).

        Looked at in windows of 3 / fmax (32 samples each), from the end
        of the source pulse on; two windows in a row must be quiet, so a
        beat null does not end the run. Splitting the run does not
        change the result: the DFT accumulates on the device."""
        nw = max(64, int(3.0 / (self.fmax_hz * self.t.dt_seconds)))
        sub = max(1, nw // 32)
        src_end = self.source_steps()
        lim = 10.0 ** (end_db / 20.0)
        buf, buf_p = _fp(np.zeros(len(self.ports) * 3))
        peak = np.zeros((len(self.ports), 2))
        done, quiet, level = 0, 0, 1.0
        while done < nsteps:
            win = np.zeros_like(peak)
            for _ in range(32):
                m = min(sub, nsteps - done)
                if m <= 0:
                    break
                wave = ctypes.cast(
                    ctypes.addressof(src_p.contents) + 4 * done,
                    ctypes.POINTER(ctypes.c_float))
                assert lib.ff_ports_run(pctx, m, wave) == 0
                done += m
                assert lib.ff_ports_last_vi(pctx, buf_p) == 0
                win = np.maximum(win, np.abs(buf.reshape(-1, 3)[:, :2]))
            peak = np.maximum(peak, win)
            # a port that barely hears the source rings relative to the
            # loudest one, not to its own noise
            ref = np.maximum(peak, 1e-3 * peak.max(axis=0))
            level = float(np.max(win / np.maximum(ref, 1e-30)))
            quiet = quiet + 1 if done > src_end and level < lim else 0
            if quiet >= 2:
                break
        return done, 20.0 * np.log10(max(level, 1e-12))

    def solve(self, excite: int, nsteps: int = 40000,
              conductor_sigma: float | None = None,
              edge_gamma: float = 3.35,
              dispersion: bool = False,
              end_db: float | None = None) -> dict:
        """end_db (e.g. -60): stop once the ports have rung down that
        far, nsteps being the cap; None = exactly nsteps. The result
        carries "steps" and, with end_db, "end_db" (level reached) and
        "rung_down". Lossless-PEC path only.

        conductor_sigma (S/m, e.g. 5.8e7 for Cu) enables SIBC
        conductor loss on every copper sheet: v1 thin-sheet pin + v2
        per-face Leontovich damping + v3 edge-column damping with the
        resonator-calibrated gamma. None = lossless PEC (prior
        behavior)."""
        lossy = conductor_sigma is not None or dispersion
        if end_db is not None and lossy:
            raise ValueError("end_db needs the lossless path")
        lib = self.lib
        t = self.t
        nx, ny, nz = len(self.lx), len(self.ly), len(self.lz)
        ctx = ctypes.c_void_p()
        assert lib.ff_yee3d_create(ctypes.byref(ctx), nx, ny, nz,
                                   ctypes.c_float(0.9), 0, 0, 0) == 0
        assert lib.ff_yee3d_set_dt(ctx, ctypes.c_float(t.dt_norm)) == 0
        keep = []
        arrs = [t.x.dual, t.y.dual, t.z.dual, t.x.primal, t.y.primal, t.z.primal]
        ptrs = []
        for a in arrs:
            a, p = _fp(a)
            keep.append(a)
            ptrs.append(p)
        assert lib.ff_yee3d_set_graded(ctx, *ptrs) == 0
        mat, eps, kap, port_cells = self._prepare()

        mflat = np.ascontiguousarray(
            mat.transpose(2, 1, 0).ravel())        # x-fastest layout
        e_arr, e_p = _fp(np.asarray(eps))
        k_arr, k_p = _fp(np.asarray(kap))
        assert lib.ff_yee3d_set_materials(
            ctx, mflat.ctypes.data_as(ctypes.c_char_p), e_p, k_p,
            len(eps)) == 0

        if not getattr(self, "sealed", False):
            # CPML on all faces - canonical physical-distance profiles
            # (pyff.cpml, validated on graded axes; my index-fraction
            # builder went NaN on the graded canonical grid - see
            # COORDINATION.md). sealed=True skips CPML entirely: PEC
            # outer boundaries, for shielded-box cross-checks (M3.2).
            from .cpml import CpmlParams, axis_cpml_tables

            d = self.cpml_depth
            params = CpmlParams.for_band(self.fmax_hz, t.scale_mm)
            tabs = []
            for ax in (t.x, t.y, t.z):
                for a in axis_cpml_tables(ax.primal, ax.dual,
                                          t.dt_norm, d, d, params):
                    a, p = _fp(a)
                    keep.append(a)
                    tabs.append(p)
            assert lib.ff_yee3d_set_cpml(ctx, d, d + 1, d, d + 1,
                                         d, d + 1, *tabs) == 0

        pctx, freq = self._attach_ports(lib, ctx, port_cells, excite,
                                        keep)
        src = self.make_excitation(nsteps)
        src_a, src_p = _fp(src)
        steps, level_db = nsteps, None
        if end_db is not None:
            steps, level_db = self._run_to_end(lib, pctx, src_p, nsteps,
                                               end_db)
        elif not lossy:
            assert lib.ff_ports_run(pctx, nsteps, src_p) == 0
        else:
            hooks = (self._make_sibc(ctx, mat, eps, conductor_sigma,
                                     edge_gamma)
                     if conductor_sigma is not None else None)
            debyes = (self._make_debye(ctx, mat, mflat, eps, kap)
                      if dispersion else [])
            lib.ff_ports_step_hook.restype = ctypes.c_int
            lib.ff_ports_step_hook.argtypes = [
                ctypes.c_void_p, ctypes.c_float, ctypes.c_int]
            for fn in ("ff_sibc_apply", "ff_sibc2_apply",
                       "ff_sibc3_apply"):
                getattr(lib, fn).restype = ctypes.c_int
            for q in range(nsteps):
                for d in debyes:
                    d.pre()
                assert lib.ff_yee3d_step(ctx, 1, -1, -1, -1, -1,
                                         None) == 0
                for d in debyes:
                    d.post()
                if hooks is not None:
                    assert lib.ff_sibc2_apply(hooks["damp"].ctx) == 0
                    assert lib.ff_sibc3_apply(hooks["edge"].ctx) == 0
                    assert lib.ff_sibc_apply(hooks["pin"].ctx) == 0
                assert lib.ff_ports_step_hook(
                    pctx, float(src[q]), 1) == 0
            if hooks is not None:
                for h in hooks.values():
                    h.close()
        out = self._extract(lib, pctx, freq, excite)
        out["steps"] = steps
        if end_db is not None:
            out["end_db"] = round(level_db, 1)
            out["rung_down"] = bool(level_db < end_db)
            out["source_done"] = bool(steps > self.source_steps())
        lib.ff_ports_destroy(pctx)
        lib.ff_yee3d_destroy(ctx)
        return out

    def _make_debye(self, ctx, mat, mflat, eps, kap):
        """DebyeGPU per lossy dielectric: its material's static eps ->
        eps_inf and kappa -> 0 on the device (the poles supply the rest,
        loss included), over every z where that material is: its own
        layer and the resin of the copper layers next to it.

        Until 2026-12-23 the eps_inf table was built and never pushed, so
        the poles came on top of the static eps and loss; and the resin
        of copper layers was left out of the slab. Nothing called the
        path. Still static: the free component of a copper sheet cell
        (sheet_eps), its own material."""
        from types import SimpleNamespace
        from .debye import fit_debye
        from .ffdtd_debye import DebyeGPU
        from .model import LayerRole
        sim = SimpleNamespace(lib=self.lib, ctx=ctx)
        eps2, kap2, out = list(eps), list(kap), []
        idx = 1        # _paint_dielectrics numbers the dielectrics 1..
        for layer in self.geometry.stackup.layers:
            if layer.role not in (LayerRole.DIELECTRIC_CORE,
                                  LayerRole.DIELECTRIC_PREPREG) \
                    or layer.thickness_nm <= 0:
                continue
            if (layer.loss_tangent or 0.0) > 0.0:
                ks = np.where((mat == idx).any(axis=(0, 1)))[0]
                if len(ks):
                    fit = fit_debye(2e8, 1.5 * self.fmax_hz,
                                    layer.epsilon_r or 4.3,
                                    layer.loss_tangent)
                    out.append(DebyeGPU(sim, self.t, fit, int(ks[0]),
                                        int(ks[-1] + 1), idx))
                    eps2[idx] = fit.eps_inf
                    kap2[idx] = 0.0
            idx += 1
        if out:
            _e, e_p = _fp(np.asarray(eps2))
            _k, k_p = _fp(np.asarray(kap2))
            assert self.lib.ff_yee3d_set_materials(
                ctx, mflat.ctypes.data_as(ctypes.c_char_p), e_p, k_p,
                len(eps2)) == 0
        return out

    def _make_sibc(self, ctx, mat, eps, sigma, edge_gamma,
                   edge_mask=None):
        """SIBC contexts over every copper SHEET cell (via barrels are
        vertical - excluded; the sheet model is z-normal).

        The mask is the copper itself (copper_cells). Until 2026-12-23 it
        was every metal cell, which since copper became sheet material
        took in the row and column past each sheet edge as well: the pin
        then held both edges of cells the sheet holds one of, and the
        damping ran a cell beyond the copper."""
        from types import SimpleNamespace
        from .ffdtd_sibc import Sibc2GPU, Sibc3GPU, SibcGPU
        from .sibc import fit_sibc
        t = self.t
        m3 = np.asarray(mat)
        NM = 1e6
        sheet_ks = sorted({
            min(int(np.argmin(np.abs(self.lz -
                self.geometry.stackup.copper_sheet_z_nm(c.layer_name)
                / NM))), len(self.lz) - 2)
            for c in self.geometry.copper})
        mask = np.zeros(m3.shape, bool)
        for k in sheet_ks:
            mask[:, :, k] = copper_cells(m3[:, :, k], eps)
        sim = SimpleNamespace(lib=self.lib, ctx=ctx, nx=m3.shape[0],
                              ny=m3.shape[1], nz=m3.shape[2])
        fit = fit_sibc(sigma, 5e8, 3e10, t.scale_mm, 8)
        # pin is ALWAYS the near-PEC sheet enforcement (canonical
        # instrument convention); loss comes from damp + edge only -
        # a lossy-fit pin inverted the control comparison (control Q
        # read BELOW lossy Q on the p22 gate)
        pin_fit = fit_sibc(sigma * 1e12, 5e8, 3e10, t.scale_mm, 8)
        return {"pin": SibcGPU(sim, t, pin_fit, mask),
                "damp": Sibc2GPU(sim, t, fit, mask),
                "edge": Sibc3GPU(sim, t, fit,
                                 mask if edge_mask is None
                                 else (mask & edge_mask),
                                 gamma=edge_gamma)}


def s_matrix(results: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """results[k] = solve with port k+1 excited -> (freq, S[f, i, j]).

    Rigorous multi-excitation extraction S = B A^-1: with N independent
    excitations the incident-wave matrix A is invertible even when the
    feed terminations are imperfect (a != 0 at passive ports is fine).
    """
    nport = len(results)
    freq = results[0]["freq_hz"]
    A = np.zeros((len(freq), nport, nport), dtype=complex)
    B = np.zeros((len(freq), nport, nport), dtype=complex)
    for k, res in enumerate(results):
        for i in range(1, nport + 1):
            A[:, i - 1, k] = res["ports"][i]["a"]
            B[:, i - 1, k] = res["ports"][i]["b"]
    s = np.einsum("fij,fjk->fik", B, np.linalg.inv(A))
    return freq, s
