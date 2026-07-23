# SPDX-License-Identifier: Apache-2.0
"""KiCad BoardGeometry -> shielded-MoM model (M3.2 bridge).

Maps the extraction result the KiCad IPC pathway produces onto the
box-modal solver: ONE routed copper layer becomes the rooftop metal
mask at a stack interface; every other copper layer must be a full
plane and becomes the box floor / cover. Geometry rules:

- Box floor plan = the board extent (outline bbox if extracted, else
  copper bbox). The PEC side walls ARE the board edge - the shielded
  -box caveat in docs/shielded_mom.md applies.
- Grid: dx = dy = w_min / cells_per_w (>= 8 recommended), where
  w_min is estimated per routed polygon as 2*Area/Perimeter (exact
  for long rectangles). nx, ny = round(extent/dx) and dx, dy are
  re-snapped to divide the extent exactly. Explicit dx_mm overrides.
- Cell is metal when its CENTER lies inside any routed polygon
  (even-odd, holes subtracted).
- Stack: dielectric spans between the floor sheet, the routed sheet
  and the cover sheet (top-down stackup flipped to bottom-up).
  Copper foil bodies collapse onto their sheet planes; their
  thickness is absorbed into the adjacent dielectric span (same
  sheet-plane convention as the FDTD board path).
- No cover plane -> synthetic air cover at cover_air_factor x the
  floor-to-routed height. No floor but a cover -> the board is
  mirrored in z. Any OTHER copper between floor and cover, or >1
  routed layer, or vias -> BridgeError (multi-level metal is M3.3).
- Ports: routed copper touching the x0/xa board edge becomes a wall
  gap. y-edge feeds are not supported (rotate the board).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rooftop import RooftopZ
from .shielded import Stack


class BridgeError(ValueError):
    pass


def _point_in_polys(xs, ys, polys):
    """Even-odd inside test for cell centers (xs, ys 1-D, mm) over a
    list of pyff Polygons (nm). Vectorized crossing count per edge."""
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    inside = np.zeros(gx.shape, bool)
    for poly in polys:
        cnt = np.zeros(gx.shape, np.int32)
        for ring in (poly.outline,) + tuple(poly.holes):
            v = np.asarray(ring, float) / 1e6      # nm -> mm
            x0, y0 = v[:, 0], v[:, 1]
            x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
            for e in range(len(v)):
                ya, yb = y0[e], y1[e]
                if ya == yb:
                    continue
                hit = ((gy >= min(ya, yb)) & (gy < max(ya, yb)))
                xcross = x0[e] + (gy - ya) * (x1[e] - x0[e]) / (yb - ya)
                cnt += (hit & (gx < xcross)).astype(np.int32)
        inside ^= (cnt % 2).astype(bool)
    return inside


def _est_min_width_mm(polys):
    """2*Area/Perimeter per polygon (thin-trace asymptote; exact for
    long rectangles), min over polygons."""
    ws = []
    for poly in polys:
        v = np.asarray(poly.outline, float) / 1e6
        x, y = v[:, 0], v[:, 1]
        a = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        p = float(np.sum(np.hypot(np.diff(np.r_[x, x[0]]),
                                  np.diff(np.r_[y, y[0]]))))
        if p > 0:
            ws.append(2.0 * a / p)
    if not ws:
        raise BridgeError("no routed polygons")
    return float(min(ws))


@dataclass
class MomBoardModel:
    rz: RooftopZ
    ports: list                    # [(side, net), ...] side in x0/xa
    meta: dict


def board_to_mom(geometry, routed_layer=None, cells_per_w=8,
                 dx_mm=None, cover_air_factor=8.0, km=8):
    """BoardGeometry -> MomBoardModel (RooftopZ + wall ports)."""
    if geometry.vias:
        raise BridgeError("vias present: multi-level metal is M3.3")
    st = geometry.stackup
    NM = 1e6
    # --- board extent (mm) ---
    if geometry.outline is not None:
        v = np.asarray(geometry.outline.outline, float) / NM
    else:
        v = np.concatenate([
            np.asarray(p.outline, float) / NM
            for cl in geometry.copper for p in cl.polygons])
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    a_mm, b_mm = x1 - x0, y1 - y0

    # --- classify copper: full planes vs the routed layer.
    # Extraction emits one CopperLayerGeometry PER NET per layer -
    # merge by layer name first (a layer = plane only when its merged
    # content is a single full-extent hole-free polygon). ---
    by_name = {}
    for cl in geometry.copper:
        by_name.setdefault(cl.layer_name, []).append(cl)
    routed, planes = [], []
    for name, cls in by_name.items():
        polys = [p for cl in cls for p in cl.polygons]
        bb = np.concatenate([np.asarray(p.outline, float) / NM
                             for p in polys])
        full = (abs(bb[:, 0].min() - x0) < 1e-6 * a_mm + 1e-9
                and abs(bb[:, 0].max() - x1) < 1e-6 * a_mm + 1e-9
                and abs(bb[:, 1].min() - y0) < 1e-6 * b_mm + 1e-9
                and abs(bb[:, 1].max() - y1) < 1e-6 * b_mm + 1e-9
                and len(polys) == 1 and not polys[0].holes)
        (planes if full and name != routed_layer else routed).append(
            name)
    if routed_layer is None:
        if len(routed) != 1:
            raise BridgeError(
                f"need exactly one routed layer, found {routed} "
                "(multi-level metal is M3.3; pass routed_layer= to "
                "override)")
        routed_layer = routed[0]
    elif routed_layer not in by_name:
        raise BridgeError(f"routed layer {routed_layer!r} not in "
                          f"{sorted(by_name)}")

    # --- z bookkeeping (stackup: z=0 top, +z INTO the board) ---
    z_r = st.copper_sheet_z_nm(routed_layer) / NM
    plane_z = {n: st.copper_sheet_z_nm(n) / NM for n in planes}
    below = {n: z for n, z in plane_z.items() if z > z_r}   # under
    above = {n: z for n, z in plane_z.items() if z < z_r}   # over
    flip = False
    if not below and above:
        flip = True         # routed under the only plane: mirror z
        below, above = {n: -z for n, z in above.items()}, \
            {n: -z for n, z in below.items()}
        z_r = -z_r
    if not below:
        raise BridgeError("no reference plane under the routed layer")
    n_floor = min(below, key=below.get)          # nearest under
    z_floor = below[n_floor]
    if above:
        # nearest plane over the routed sheet = LARGEST z in `above`
        n_cover = max(above, key=above.get)
        z_cover = above[n_cover]
    else:
        n_cover, z_cover = None, None
    extra = ([n for n in below if n != n_floor]
             + [n for n in above if n != n_cover])
    if extra:
        raise BridgeError(f"copper layers {extra} between/beyond the "
                          "floor and cover planes: multi-level metal "
                          "is M3.3")

    # --- dielectric spans (bottom-up MoM Stack) ---
    def eps_between(za, zb):
        """Dominant dielectric eps in stackup span (za, zb), za < zb,
        in (possibly flipped) sheet coordinates."""
        best, span = 1.0, 0.0
        for l in st.layers:
            if l.role.value not in ("core", "prepreg"):
                continue
            zt, zbot = st.z_span_nm(l.name)
            zt, zbot = zt / NM, zbot / NM
            if flip:
                zt, zbot = -zbot, -zt
            lo, hi = max(za, min(zt, zbot)), min(zb, max(zt, zbot))
            if hi - lo > span:
                span = hi - lo
                best = l.epsilon_r or 1.0
        return best
    h_below = z_floor - z_r                      # floor to routed
    layers = [(eps_between(z_r, z_floor), h_below * 1e-3)]
    if n_cover is not None:
        h_above = z_r - z_cover
        layers.append((eps_between(z_cover, z_r), h_above * 1e-3))
    else:
        layers.append((1.0, cover_air_factor * h_below * 1e-3))
    stack = Stack(tuple(layers), 1)

    # --- grid ---
    cls = by_name[routed_layer]
    all_polys = [p for cl in cls for p in cl.polygons]
    sig_polys = [p for cl in cls for p in cl.polygons
                 if cl.net not in ("", "GND")]
    net = next((cl.net for cl in cls if cl.net not in ("", "GND")),
               cls[0].net)
    w_min = _est_min_width_mm(sig_polys or all_polys)
    dx = dx_mm if dx_mm is not None else w_min / cells_per_w
    nx = max(2, int(round(a_mm / dx)))
    ny = max(2, int(round(b_mm / dx)))
    dxs, dys = a_mm / nx, b_mm / ny              # snapped
    xs = x0 + (np.arange(nx) + 0.5) * dxs
    ys = y0 + (np.arange(ny) + 0.5) * dys
    mask = _point_in_polys(xs, ys, all_polys)

    # --- ports: SIGNAL-net routed copper touching the x edges ---
    sig_mask = (mask if not sig_polys or len(sig_polys) ==
                len(all_polys)
                else _point_in_polys(xs, ys, sig_polys))
    ports = []
    if sig_mask[0, :].any():
        ports.append(("x0", net))
    if sig_mask[-1, :].any():
        ports.append(("xa", net))
    ytouch = mask[:, 0].any() or mask[:, -1].any()
    if ytouch:
        raise BridgeError("routed copper touches a y edge: y-wall "
                          "ports unsupported - rotate the board")
    if not ports:
        raise BridgeError("no routed copper reaches the board x "
                          "edges: no port sites")

    rz = RooftopZ(a_mm * 1e-3, b_mm * 1e-3, nx, ny, mask, stack,
                  km=km)
    meta = {"routed_layer": routed_layer, "floor": n_floor,
            "cover": n_cover or f"air x{cover_air_factor}",
            "flipped": flip, "w_min_mm": round(w_min, 4),
            "dx_mm": round(dxs, 6), "dy_mm": round(dys, 6),
            "nx": nx, "ny": ny, "stack": [(round(e, 3), round(t, 6))
                                          for e, t in layers]}
    return MomBoardModel(rz=rz, ports=ports, meta=meta)


def board_to_mom_ml(geometry, cells_per_w=8, dx_mm=None, km=8,
                    plane_cover=0.80):
    """Multi-level bridge (M3.3): several routed copper levels
    between a reference floor and cover. Reference planes may be
    GND POURS: a layer is a reference when its GND copper covers
    >= plane_cover of the board box (rasterized test). Signal vias
    between modeled levels become 'span' via DOFs; signal vias
    leaving the modeled stack (through a reference plane) become
    INTERIOR via-gap PORT sites; pad port sites (geometry.ports)
    become ground-via interior ports. Returns MomBoardModel with
    model.levels / model.vias / model.iports in meta."""
    from .rooftop import MultiRooftopZ
    NM = 1e6
    if geometry.outline is not None:
        v = np.asarray(geometry.outline.outline, float) / NM
    else:
        v = np.concatenate([
            np.asarray(p.outline, float) / NM
            for cl in geometry.copper for p in cl.polygons])
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    a_mm, b_mm = x1 - x0, y1 - y0
    st = geometry.stackup
    by_name = {}
    for cl in geometry.copper:
        by_name.setdefault(cl.layer_name, []).append(cl)
    # coarse raster for the coverage test
    xs = x0 + (np.arange(64) + 0.5) * (a_mm / 64)
    ys = y0 + (np.arange(64) + 0.5) * (b_mm / 64)
    # coverage is judged over the SIGNAL footprint (all layers,
    # dilated 1 cell): the reference must be solid UNDER the routed
    # net; far corners of the clip box are irrelevant
    all_sig = [p for cls in by_name.values() for cl in cls
               if cl.net not in ("", "GND") for p in cl.polygons]
    foot = _point_in_polys(xs, ys, all_sig)
    fd = foot.copy()
    fd[1:, :] |= foot[:-1, :]
    fd[:-1, :] |= foot[1:, :]
    fd[:, 1:] |= foot[:, :-1]
    fd[:, :-1] |= foot[:, 1:]
    refs, routed, truncated = [], [], []
    for name, cls in by_name.items():
        gnd = [p for cl in cls if cl.net in ("", "GND")
               for p in cl.polygons]
        gm = _point_in_polys(xs, ys, gnd) if gnd else \
            np.zeros_like(fd)
        cov = float(gm[fd].mean()) if fd.any() else 0.0
        sig = [p for cl in cls if cl.net not in ("", "GND")
               for p in cl.polygons]
        if cov >= plane_cover:
            # pour-covered reference; any signal routing on/beyond
            # it is TRUNCATED at the plane (the net continues through
            # a via, which becomes an interior port - the model is
            # the routed segment between reference points)
            refs.append(name)
            if sig:
                truncated.append(name)
        else:
            routed.append(name)
    if not refs:
        raise BridgeError("no reference layer (GND coverage >= "
                          f"{plane_cover}) found")
    z_of = {n: st.copper_sheet_z_nm(n) / NM
            for n in list(by_name)}
    # keep routed levels BETWEEN the top-most ref above none... pick
    # floor = ref with LARGEST z below the routed set that has at
    # least one routed layer above it; cover = nearest ref above,
    # else synthetic air
    routed_z = sorted((z_of[n], n) for n in routed)
    if not routed_z:
        raise BridgeError("no routed layers")
    ref_z = sorted((z_of[n], n) for n in refs)
    # floor = DEEPEST reference; routed layers below it are
    # truncated at the plane (segment model, like signal-on-ref)
    floor_z, floor = ref_z[-1]
    covers = [(z, n) for z, n in ref_z
              if any(z < zr for zr, _ in routed_z if zr < floor_z)
              and z < floor_z]
    covers = [(z, n) for z, n in ref_z if z < floor_z and
              any(z < zr < floor_z for zr, _ in routed_z)]
    cover_z, cover = (min(covers) if covers else (None, None))
    # drop routed layers outside floor..cover
    keep = [(z, n) for z, n in routed_z
            if z < floor_z and (cover_z is None or z > cover_z)]
    if not keep:
        raise BridgeError("no routed level inside the reference "
                          "sandwich")
    # ---- stack: bottom-up from floor; interfaces at each level ----
    def eps_at(zmid):
        for l in st.layers:
            if l.role.value in ("core", "prepreg"):
                zt, zb = st.z_span_nm(l.name)
                if zt / NM <= zmid <= zb / NM:
                    return l.epsilon_r or 1.0
        return 1.0
    zs_desc = [floor_z] + [z for z, n in sorted(keep, reverse=True)]
    layers = []
    for za, zb in zip(zs_desc[:-1], zs_desc[1:]):
        layers.append((eps_at((za + zb) / 2), (za - zb) * 1e-3))
    h_total = (floor_z - zs_desc[-1])
    if cover is not None:
        layers.append((eps_at((zs_desc[-1] + cover_z) / 2),
                       (zs_desc[-1] - cover_z) * 1e-3))
    else:
        layers.append((1.0, 8.0 * h_total * 1e-3))
    stack = Stack(tuple(layers), 1)
    # ---- grid + masks per level ----
    lv_names = [n for z, n in sorted(keep, reverse=True)]
    sig_polys_all = [p for n in lv_names for cl in by_name[n]
                     if cl.net not in ("", "GND")
                     for p in cl.polygons]
    w_min = _est_min_width_mm(sig_polys_all)
    dx = dx_mm if dx_mm is not None else w_min / cells_per_w
    nx = max(2, int(round(a_mm / dx)))
    ny = max(2, int(round(b_mm / dx)))
    xs = x0 + (np.arange(nx) + 0.5) * (a_mm / nx)
    ys = y0 + (np.arange(ny) + 0.5) * (b_mm / ny)
    levels = []
    pours_dropped = []
    for q, n in enumerate(lv_names):
        # SIGNAL copper only: coplanar GND pours are dropped (and
        # recorded) - they multiply DOFs by ~10x for a secondary
        # eps_eff effect; pour-aware masks are future work
        polys = [p for cl in by_name[n]
                 if cl.net not in ("", "GND") for p in cl.polygons]
        if any(cl.net in ("", "GND") for cl in by_name[n]):
            pours_dropped.append(n)
        levels.append((q + 1, _point_in_polys(xs, ys, polys)))
    ndof_est = sum(2 * int(m.sum()) for _, m in levels)
    if ndof_est > 9000:
        # auto-coarsen once (recorded); floors at 4 cells/w
        scale = max(np.sqrt(ndof_est / 9000.0), 1.0)
        dx2 = min(dx * scale, w_min / 4.0)
        if dx2 <= dx * 1.01:
            raise BridgeError(f"~{ndof_est} DOFs at dx="
                              f"{a_mm / nx:.4f} mm even at 4 "
                              "cells/w: too large for the dense "
                              "solver")
        nx = max(2, int(round(a_mm / dx2)))
        ny = max(2, int(round(b_mm / dx2)))
        xs = x0 + (np.arange(nx) + 0.5) * (a_mm / nx)
        ys = y0 + (np.arange(ny) + 0.5) * (b_mm / ny)
        levels = []
        for q, n in enumerate(lv_names):
            polys = [p for cl in by_name[n]
                     if cl.net not in ("", "GND")
                     for p in cl.polygons]
            levels.append((q + 1, _point_in_polys(xs, ys, polys)))
    # ---- vias ----
    lvl_of = {n: q + 1 for q, n in enumerate(lv_names)}
    span_vias, iports = [], []
    for via in geometry.vias:
        ic = int((via.x_nm / NM - x0) / (a_mm / nx))
        jc = int((via.y_nm / NM - y0) / (b_mm / ny))
        ic = min(max(ic, 0), nx - 1)
        jc = min(max(jc, 0), ny - 1)
        ends = {via.from_layer, via.to_layer}
        inside = ends & set(lv_names)
        if len(inside) == 2:
            la, lb = sorted(lvl_of[n] for n in inside)
            for li in range(la, lb):
                span_vias.append((li, ic, jc, 'span'))
        elif inside:
            # leaves the modeled stack: interior port site (ground
            # via with a series gap) at the lowest modeled level
            iports.append((0, ic, jc, 'ground'))
        # via entirely among reference layers: ignore
    for ps in geometry.ports:
        ic = int((ps.x_nm / NM - x0) / (a_mm / nx))
        jc = int((ps.y_nm / NM - y0) / (b_mm / ny))
        if 0 <= ic < nx and 0 <= jc < ny:
            iports.append((0, ic, jc, 'ground'))
    # sanitize: dedup; keep only sites UNDER routed metal on the
    # lowest level (the ground via must land on the strip); if fewer
    # than 2 remain, auto-place segment-end feeds at the extremal
    # metal cells of the lowest routed level (extraction PortSpec
    # coords are not clip-adjusted upstream - recorded caveat)
    m0 = levels[0][1]
    iports = [p for p in dict.fromkeys(iports) if m0[p[1], p[2]]]
    if len(iports) < 2:
        cells = np.argwhere(m0)
        lo = cells[np.argmin(cells[:, 0])]
        hi = cells[np.argmax(cells[:, 0])]
        iports = [(0, int(lo[0]), int(lo[1]), 'ground'),
                  (0, int(hi[0]), int(hi[1]), 'ground')]
        auto_ports = True
    else:
        auto_ports = False
    ml = MultiRooftopZ(a_mm * 1e-3, b_mm * 1e-3, nx, ny, levels,
                       stack, km=km)
    meta = {"levels": lv_names, "floor": floor,
            "cover": cover or "air", "vias": span_vias,
            "truncated_signal_on_refs": truncated,
            "pours_dropped": pours_dropped,
            "auto_end_ports": auto_ports,
            "iports": iports, "nx": nx, "ny": ny,
            "dx_mm": round(a_mm / nx, 5),
            "stack": [(round(e, 3), round(t, 6))
                      for e, t in layers]}
    return MomBoardModel(rz=ml, ports=iports, meta=meta)


def solve_iports(model, freq):
    """S-params of a multi-level bridge model at its interior ports
    (unit series V per via port). Returns (S, Y)."""
    from .via import extend_with_vias
    from .ports import s_from_y
    ml = model.rz
    vias = model.meta["vias"] + model.meta["iports"]
    np_ = len(model.meta["iports"])
    z = ml.assemble(freq)
    zz = extend_with_vias(ml, freq, z, vias)
    n0 = ml.n + len(model.meta["vias"])
    rhs = np.zeros((zz.shape[0], np_))
    for q in range(np_):
        rhs[n0 + q, q] = 1.0
    sol = np.linalg.solve(zz, rhs)
    y = sol[n0:n0 + np_, :]
    return s_from_y(np.asarray(y)), y
