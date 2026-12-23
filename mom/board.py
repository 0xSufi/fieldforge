# SPDX-License-Identifier: Apache-2.0
"""KiCad BoardGeometry -> shielded-MoM model (M3.2 bridge).

Maps the extraction result the KiCad IPC pathway produces onto the
box-modal solver: ONE routed copper layer becomes the rooftop metal
mask at a stack interface; every other copper layer must be a full
plane and becomes the box floor / cover. Geometry rules:

- Box floor plan = the board extent (outline bbox if extracted, else
  copper bbox). The PEC side walls ARE the board edge - the shielded
  -box caveat in docs/shielded_mom.md applies.
- Grid: dx = dy = w / cells_per_w (>= 8 recommended), where w is
  the narrowest routed polygon's width as drawn (_drawn_width_mm),
  so a trace is a whole number of cells wide. nx, ny =
  round(extent/dx) and dx, dy are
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


def _drawn_width_mm(polys):
    """Width of the narrowest polygon as DRAWN: the short side of the
    rectangle with its area and perimeter, (P - sqrt(P^2 - 16 A)) / 4.
    Exact for a rectangle of any length, where 2A/P reads w / (1 + w/L)
    - 2% low for a trace 50 widths long, a fraction of a cell at 4
    cells per width - drawn one cell narrower or wider depending on
    where it sits. The grid pitch comes from this width (since
    2026-12-23; 2A/P before)."""
    ws = []
    for poly in polys:
        v = np.asarray(poly.outline, float) / 1e6
        x, y = v[:, 0], v[:, 1]
        a = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        p = float(np.sum(np.hypot(np.diff(np.r_[x, x[0]]),
                                  np.diff(np.r_[y, y[0]]))))
        if p > 0:
            ws.append((p - np.sqrt(max(p * p - 16.0 * a, 0.0))) / 4.0)
    if not ws:
        raise BridgeError("no routed polygons")
    # the narrowest as drawn: picking by 2A/P instead took a square
    # pad (2A/P = side / 2) over a narrower trace
    return float(min(ws))


@dataclass
class MomBoardModel:
    rz: RooftopZ
    ports: list                    # [(side, net), ...] side in x0/xa
    meta: dict


def board_to_mom(geometry, routed_layer=None, cells_per_w=8,
                 dx_mm=None, cover_air_factor=8.0, km=8,
                 sigma=None, tan_d=None):
    """BoardGeometry -> MomBoardModel (RooftopZ + wall ports).
    sigma (S/m) turns on conductor loss, tan_d dielectric loss
    (M3.7)."""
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
    if tan_d:
        layers = [(e * (1 - 1j * tan_d) if np.real(e) != 1.0
                   else e, t) for e, t in layers]
    stack = Stack(tuple(layers), 1)

    # --- grid ---
    cls = by_name[routed_layer]
    all_polys = [p for cl in cls for p in cl.polygons]
    sig_polys = [p for cl in cls for p in cl.polygons
                 if cl.net not in ("", "GND")]
    net = next((cl.net for cl in cls if cl.net not in ("", "GND")),
               cls[0].net)
    w_min = _drawn_width_mm(sig_polys or all_polys)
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
                  km=km, sigma=sigma)
    meta = {"routed_layer": routed_layer, "floor": n_floor,
            "cover": n_cover or f"air x{cover_air_factor}",
            "flipped": flip, "w_min_mm": round(w_min, 4),
            "dx_mm": round(dxs, 6), "dy_mm": round(dys, 6),
            "sigma": sigma, "tan_d": tan_d,
            "nx": nx, "ny": ny,
            "stack": [(round(complex(e).real, 3), round(t, 6))
                      for e, t in layers]}
    return MomBoardModel(rz=rz, ports=ports, meta=meta)


# ---------------------------------------------------------------------------
# Multi-level bridge (M3.3, pours v3 in M3.4), in stages:
#
#   _frame            board window + copper grouped by layer
#   _plan_stack       which layers are references / modeled levels, the
#                     dielectric stack (sandwich or pour-as-metal)
#   _raster_levels    grid + per-level metal masks (auto-coarsening)
#   _place_vias       span DOFs, truncation ports, residual-stub records
#   _place_pad_ports  pad port sites; _finalize_ports dedups / auto-feeds
#   _thicken          optional multi-sheet thick metal
#
# board_to_mom_ml() runs them in that order and assembles the model.
# Gated bitwise against the pre-split function by
# validation/gen_golden_mom.py (tests/test_mom_golden.py).
# ---------------------------------------------------------------------------

_NM = 1e6
_GND_NETS = ("", "GND")


@dataclass
class _Frame:
    """Board window (mm) and its copper grouped by layer name."""
    geometry: object
    st: object                     # Stackup
    x0: float
    x1: float
    y0: float
    y1: float
    a_mm: float
    b_mm: float
    by_name: dict                  # layer name -> [CopperLayerGeometry]
    sig_nets: set

    def cell_of(self, x_nm, y_nm, nx, ny):
        """Unclamped (ic, jc) of a point."""
        return (int((x_nm / _NM - self.x0) / (self.a_mm / nx)),
                int((y_nm / _NM - self.y0) / (self.b_mm / ny)))

    def centers(self, nx, ny):
        return (self.x0 + (np.arange(nx) + 0.5) * (self.a_mm / nx),
                self.y0 + (np.arange(ny) + 0.5) * (self.b_mm / ny))


@dataclass
class _StackPlan:
    mode: str                      # "sandwich" | "pour_metal"
    flip: bool                     # z mirrored (outer routing)
    z_of: dict                     # layer -> sheet z (mm), mirrored if flip
    lv_names: list                 # modeled levels, floor side first
    floor: object                  # reference layer name | "air"
    cover: object                  # reference layer name | "air" | None
    layers: list                   # [(eps, thickness_m)], bottom-up
    truncated: list                # refs that also carry signal copper


@dataclass
class _Raster:
    nx: int
    ny: int
    levels: list                   # [(iface, mask)] incl. merged pours
    msig: list                     # signal-only mask per level
    pours_in_mask: list
    pours_dropped: list
    merge_pours: bool
    w_min: float
    aspect: dict = None            # anisotropic-grid record, None = square
    w_drawn: float = None          # narrowest trace as drawn (reporting)


def _frame(geometry):
    if geometry.outline is not None:
        v = np.asarray(geometry.outline.outline, float) / _NM
    else:
        v = np.concatenate([
            np.asarray(p.outline, float) / _NM
            for cl in geometry.copper for p in cl.polygons])
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    by_name = {}
    for cl in geometry.copper:
        by_name.setdefault(cl.layer_name, []).append(cl)
    sig_nets = {cl.net for cl in geometry.copper
                if cl.net not in _GND_NETS}
    return _Frame(geometry, geometry.stackup, x0, x1, y0, y1,
                  x1 - x0, y1 - y0, by_name, sig_nets)


def _eps_at(st, zmid):
    for l in st.layers:
        if l.role.value in ("core", "prepreg"):
            zt, zb = st.z_span_nm(l.name)
            if zt / _NM <= zmid <= zb / _NM:
                return l.epsilon_r or 1.0
    return 1.0


def _classify_layers(fr, plane_cover):
    """-> (refs, routed, truncated). A layer is a REFERENCE when its
    GND copper covers >= plane_cover of the dilated signal footprint."""
    # coarse raster for the coverage test
    xs = fr.x0 + (np.arange(64) + 0.5) * (fr.a_mm / 64)
    ys = fr.y0 + (np.arange(64) + 0.5) * (fr.b_mm / 64)
    # coverage is judged over the SIGNAL footprint (all layers,
    # dilated 1 cell): the reference must be solid UNDER the routed
    # net; far corners of the clip box are irrelevant
    all_sig = [p for cls in fr.by_name.values() for cl in cls
               if cl.net not in _GND_NETS for p in cl.polygons]
    foot = _point_in_polys(xs, ys, all_sig)
    fd = foot.copy()
    fd[1:, :] |= foot[:-1, :]
    fd[:-1, :] |= foot[1:, :]
    fd[:, 1:] |= foot[:, :-1]
    fd[:, :-1] |= foot[:, 1:]
    refs, routed, truncated = [], [], []
    for name, cls in fr.by_name.items():
        gnd = [p for cl in cls if cl.net in _GND_NETS
               for p in cl.polygons]
        gm = _point_in_polys(xs, ys, gnd) if gnd else \
            np.zeros_like(fd)
        cov = float(gm[fd].mean()) if fd.any() else 0.0
        sig = [p for cl in cls if cl.net not in _GND_NETS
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
    return refs, routed, truncated


def _signal_area(fr, names):
    tot = 0.0
    for n in names:
        for cl in fr.by_name[n]:
            if cl.net not in fr.sig_nets:
                continue
            for p in cl.polygons:
                v = np.asarray(p.outline, float) / _NM
                x, y = v[:, 0], v[:, 1]
                tot += 0.5 * abs(np.sum(
                    x * np.roll(y, -1) - np.roll(x, -1) * y))
    return tot


def _pick_group(fr, routed_z, ref_z, level_pick):
    """Partition the routed layers by the reference planes and choose
    the group to model. A group's floor = the NEAREST ref below it,
    cover = the nearest ref above (else air). Choice: the group sitting
    on the globally deepest ref when it exists (the M3.3 model,
    bit-compatible), else the group with the largest signal area."""
    bounds = [-np.inf] + [z for z, _ in ref_z] + [np.inf]
    groups = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        g = [(z, n) for z, n in routed_z if lo < z < hi]
        if not g:
            continue
        below = [(z, n) for z, n in ref_z if z > g[-1][0]]
        above = [(z, n) for z, n in ref_z if z < g[0][0]]
        fl = min(below) if below else None
        cv = max(above) if above else None
        area = _signal_area(fr, [n for _, n in g])
        if area > 0:        # pours alone are nothing to model
            groups.append({"g": g, "floor": fl, "cover": cv,
                           "area": area})
    deepest = ref_z[-1]
    prio = [gr for gr in groups if gr["floor"] == deepest]
    # "deepest" = the M3.3 bit-compatible default. "area" picks
    # the group with the most signal copper: a crumb of the net on
    # the deepest ref shadows the real route otherwise (TC1 DDR_CK_T:
    # 23 mm of F.Cu dropped for pads on In2/In3 -> |S11|=1 at every
    # frequency. Those pads were an extraction bug, fixed 2026-12.)
    best = max(groups, key=lambda gr: gr["area"], default=None)
    if level_pick == "area":
        pick = best
    else:
        pick = prio[0] if prio else best
        if (pick is not None and best is not None
                and best is not pick
                and best["area"] > 3.0 * pick["area"]):
            print(f"  level-pick warning: kept "
                  f"{[n for _, n in pick['g']]} "
                  f"({pick['area']:.3f} mm^2 signal) but "
                  f"{[n for _, n in best['g']]} holds "
                  f"{best['area']:.3f} mm^2 - consider "
                  f"level_pick='area'", flush=True)
    if pick is None or (pick["floor"] is None
                        and pick["cover"] is None):
        raise BridgeError("no routed level adjacent to a "
                          "reference plane")
    return pick


def _plan_sandwich(fr, refs, routed, truncated, z_of, level_pick):
    """Sandwich mode: reference floor (+ optional cover). A group with
    a ref only ABOVE it (outer routing, e.g. B.Cu under the deepest
    plane) is modeled by MIRRORING z - metal behind the new floor is
    shielded away and excluded."""
    routed_z = sorted((z_of[n], n) for n in routed)
    if not routed_z:
        raise BridgeError("no routed layers")
    ref_z = sorted((z_of[n], n) for n in refs)
    pick = _pick_group(fr, routed_z, ref_z, level_pick)
    flip = False
    if pick["floor"] is None:
        # outer routing: only a ref above the group - mirror z
        flip = True
        z_of = {n: -z for n, z in z_of.items()}
        keep = sorted((-z, n) for z, n in pick["g"])
        floor_z, floor = -pick["cover"][0], pick["cover"][1]
        cover_z, cover = None, None
    else:
        keep = pick["g"]
        floor_z, floor = pick["floor"]
        cover_z, cover = (pick["cover"] if pick["cover"]
                          else (None, None))
    lv_names = [n for z, n in sorted(keep, reverse=True)]
    zs_desc = [floor_z] + [z for z, n in
                           sorted(keep, reverse=True)]

    def eps_q(zmid):
        return _eps_at(fr.st, -zmid if flip else zmid)
    layers = []
    for za, zb in zip(zs_desc[:-1], zs_desc[1:]):
        layers.append((eps_q((za + zb) / 2), (za - zb) * 1e-3))
    h_total = (floor_z - zs_desc[-1])
    if cover is not None:
        layers.append((eps_q((zs_desc[-1] + cover_z) / 2),
                       (zs_desc[-1] - cover_z) * 1e-3))
    else:
        layers.append((1.0, 8.0 * h_total * 1e-3))
    return _StackPlan("sandwich", flip, z_of, lv_names, floor, cover,
                      layers, truncated)


def _plan_pour_metal(fr, truncated, z_of):
    """Pour-as-metal mode (M3.4): no layer qualifies as a reference.
    EVERY copper layer becomes a modeled level with signal + pour
    merged; the box floor/cover are synthetic air standoffs (8x the
    copper span, the cover_air convention). The pour is the return
    path: it grounds through its wall attach (the clip cut it at the
    box edge) and its GND stitching vias become span DOFs."""
    all_z = sorted((z_of[n], n) for n in fr.by_name)
    lv_names = [n for z, n in sorted(all_z, reverse=True)]
    span_mm = max(all_z[-1][0] - all_z[0][0], 0.2)
    zs_desc = [z for z, n in sorted(all_z, reverse=True)]
    layers = [(1.0, 8.0 * span_mm * 1e-3)]
    for za, zb in zip(zs_desc[:-1], zs_desc[1:]):
        layers.append((_eps_at(fr.st, (za + zb) / 2), (za - zb) * 1e-3))
    layers.append((1.0, 8.0 * span_mm * 1e-3))
    return _StackPlan("pour_metal", False, z_of, lv_names, "air", "air",
                      layers, truncated)


def _plan_stack(fr, plane_cover, level_pick, tan_d):
    refs, routed, truncated = _classify_layers(fr, plane_cover)
    # every copper layer, not only those with copper in the clip: a via
    # may end on an empty one
    z_of = {c.name: fr.st.copper_sheet_z_nm(c.name) / _NM
            for c in fr.st.copper_layers()}
    if refs:
        plan = _plan_sandwich(fr, refs, routed, truncated, z_of,
                              level_pick)
    else:
        plan = _plan_pour_metal(fr, truncated, z_of)
    if tan_d:
        # dielectric loss (M3.7): eps -> eps (1 - j tan_d) on the
        # DIELECTRIC layers only (air standoffs stay lossless);
        # eps'' > 0 under e^{+jwt} per mom.shielded
        plan.layers = [(e * (1 - 1j * tan_d) if np.real(e) != 1.0
                        else e, t) for e, t in plan.layers]
    return plan


# ---- p40 K4: residual through-stub descriptors for truncation iports.
# Works in ORIGINAL stackup coords (flip never touches st). A branch
# exists where the barrel continues beyond the floor (or cover)
# reference plane; a branch whose far-end layer carries same-net copper
# at the via site is the FEED, not a stub, and is skipped. Residual past
# a no-cover air standoff is out of v1 scope (no truncation plane
# there). ----

def _sheet_z_mm(st, name):
    try:
        return st.copper_sheet_z_nm(name) / _NM
    except Exception:                            # noqa: BLE001
        return None


def _stub_events(st, za, zb):
    """(kind, er, t_m) events walking the stack from z=za to z=zb (any
    order), sorted truncation-plane -> far end."""
    lo, hi = min(za, zb), max(za, zb)
    ev = []
    for l in st.layers:
        zt, zb2 = st.z_span_nm(l.name)
        zt, zb2 = zt / _NM, zb2 / _NM
        s0, s1 = max(lo, min(zt, zb2)), min(hi, max(zt, zb2))
        if s1 - s0 <= 1e-9:
            continue
        if l.role.value == "copper":
            er = _eps_at(st, s1 + 1e-4 if zb > za else s0 - 1e-4)
            ev.append((s0, "plane", float(er),
                       (s1 - s0) * 1e-3))
        elif l.role.value in ("core", "prepreg"):
            ev.append((s0, "diel", float(l.epsilon_r or 1.0),
                       (s1 - s0) * 1e-3))
    ev.sort(key=lambda e: e[0], reverse=(zb < za))
    return [e[1:] for e in ev]


def _via_stub(via, fr, plan, antipad_clear_mm):
    if plan.mode != "sandwich":
        return None
    st = fr.st
    z_from = _sheet_z_mm(st, via.from_layer)
    z_to = _sheet_z_mm(st, via.to_layer)
    if z_from is None or z_to is None:
        return None
    z_lo, z_hi = sorted((z_from, z_to))
    rz0 = _sheet_z_mm(st, plan.lv_names[0])
    vx, vy = via.x_nm / _NM, via.y_nm / _NM

    def _is_feed(end_layer):
        polys = [p for cl in fr.by_name.get(end_layer, [])
                 if cl.net == via.net and cl.net in fr.sig_nets
                 for p in cl.polygons]
        return bool(polys) and bool(_point_in_polys(
            np.array([vx]), np.array([vy]), polys)[0, 0])

    branches = []
    for ref in (plan.floor, plan.cover):
        if ref is None or ref == "air":
            continue
        pz = _sheet_z_mm(st, ref)
        if pz is None:
            continue
        s = 1.0 if pz > rz0 else -1.0           # outward direction
        z_far = z_hi if s > 0 else z_lo
        if (z_far - pz) * s <= 1e-6:
            continue                             # no residual
        end_layer = via.from_layer if \
            abs(z_from - z_far) < abs(z_to - z_far) \
            else via.to_layer
        if _is_feed(end_layer):
            continue
        branches.append(_stub_events(st, pz, z_far))
    if not branches:
        return None
    r_b = 0.5 * via.diameter_nm / _NM * 1e-3
    r_a = (0.5 * via.drill_nm / _NM + antipad_clear_mm) * 1e-3
    return {"branches": branches, "r_barrel_m": r_b,
            "r_anti_m": max(r_a, 1.15 * r_b)}


def _level_masks(fr, plan, merge_pours, nx, ny):
    """(iface, mask) per level + signal-only rasters (ports)."""
    xs, ys = fr.centers(nx, ny)
    lv, msig, pin, pdrop = [], [], [], []
    for q, n in enumerate(plan.lv_names):
        sigp = [p for cl in fr.by_name[n] if cl.net in fr.sig_nets
                for p in cl.polygons]
        gndp = [p for cl in fr.by_name[n]
                if cl.net in _GND_NETS for p in cl.polygons]
        if gndp:
            (pin if merge_pours else pdrop).append(n)
        polys = sigp + gndp if merge_pours else sigp
        lv.append((q + 1, _point_in_polys(xs, ys, polys)))
        msig.append(_point_in_polys(xs, ys, sigp) if gndp and
                    merge_pours else lv[-1][1])
    return lv, msig, pin, pdrop


# Fraction of signal-outline length that must run along one axis before
# the grid is allowed to stretch along it.
ROUTE_ALIGNED_MIN = 0.85
# Z0 reads high by about this many percent divided by the number of cells
# across the trace (measured against Cohn on coupled striplines:
# +4.4% at 2, +2.1% at 4, +1.0% at 8 - validation/reports/p41_width.json).
Z0_BIAS_PCT_PER_CELL = 8.6


def raster_widths_mm(w_mm, cells_across):
    """Widths a w_mm trace can come out as on a grid with cells_across
    cells per width. Masks sample cell centres, so a trace that is not
    a whole number of cells wide rasterizes to the count below OR above
    depending on where it sits: (0.10, 0.15) for 0.11 mm at 0.05 mm.
    One value when the width is a whole number of cells (within 5%)."""
    n = round(cells_across)
    if n >= 1 and abs(cells_across - n) <= 0.05:
        return (round(w_mm, 5),)
    pitch = w_mm / cells_across
    lo = int(np.floor(cells_across))
    return tuple(round(k * pitch, 5) for k in (lo, lo + 1) if k >= 1)


def _route_axis(fr, plan):
    """('x' | 'y', fraction): the axis the signal copper on the modeled
    levels runs along, weighted by outline length. A w x L rectangle
    along x scores L / (L + w); a 45-degree route scores 0.5."""
    sx = sy = 0.0
    for n in plan.lv_names:
        for cl in fr.by_name[n]:
            if cl.net not in fr.sig_nets:
                continue
            for p in cl.polygons:
                v = np.asarray(p.outline, float) / _NM
                d = np.abs(np.diff(np.vstack([v, v[:1]]), axis=0))
                sx += float(d[:, 0].sum())
                sy += float(d[:, 1].sum())
    tot = sx + sy
    if tot <= 0:
        return "x", 0.0
    return ("x", sx / tot) if sx >= sy else ("y", sy / tot)


def _raster_levels(fr, plan, cells_per_w, dx_mm, pour_mode, dense_cap,
                   aspect=1.0):
    """Grid + masks per level (signal + pour), auto-coarsened once when
    the DOF estimate exceeds dense_cap (floors at 4 cells/w).

    aspect > 1 asks for cells that many times longer ALONG the route
    than across it: the pitch across the trace stays w_min / cells_per_w
    (that is what sets the Z0 error, ~ +8.6%/N for N cells across) while
    the DOF count drops by the aspect. Line impedance is insensitive to
    the long pitch (within 0.4% from 0.25 w to 4 w at 4 cells across).
    Honored only when the signal copper is axis-aligned
    (ROUTE_ALIGNED_MIN); otherwise the grid stays square and the
    returned record says so."""
    sig_polys_all = [p for n in plan.lv_names for cl in fr.by_name[n]
                     if cl.net not in _GND_NETS
                     for p in cl.polygons]
    w_min = _est_min_width_mm(sig_polys_all)    # raises when empty
    w_drawn = _drawn_width_mm(sig_polys_all)
    dx = dx_mm if dx_mm is not None else w_drawn / cells_per_w
    merge_pours = (pour_mode == "mask") or plan.mode == "pour_metal"
    a_mm, b_mm = fr.a_mm, fr.b_mm
    px = py = dx                    # pitch along x / along y
    rec = None
    if aspect is not None and float(aspect) > 1.0:
        axis, frac = _route_axis(fr, plan)
        applied = frac >= ROUTE_ALIGNED_MIN
        rec = {"requested": float(aspect), "axis": axis,
               "aligned_frac": round(frac, 4), "applied": bool(applied)}
        if applied and axis == "x":
            px = dx * float(aspect)
        elif applied:
            py = dx * float(aspect)
        else:
            print(f"  aspect {aspect:g} not applied: only "
                  f"{100 * frac:.0f}% of the signal outline runs along "
                  f"{axis} (need {100 * ROUTE_ALIGNED_MIN:.0f}%) - "
                  "square cells kept", flush=True)
    nx = max(2, int(round(a_mm / px)))
    ny = max(2, int(round(b_mm / py)))
    levels, msig, pin, pdrop = _level_masks(fr, plan, merge_pours,
                                            nx, ny)
    ndof_est = sum(2 * int(m.sum()) for _, m in levels)
    if dense_cap is not None and ndof_est > dense_cap:
        # auto-coarsen once (recorded); floors at 4 cells/w
        scale = max(np.sqrt(ndof_est / dense_cap), 1.0)
        dx2 = min(dx * scale, w_drawn / 4.0)
        if dx2 <= dx * 1.01:
            raise BridgeError(f"~{ndof_est} DOFs at dx="
                              f"{a_mm / nx:.4f} mm even at 4 "
                              "cells/w: too large for the dense "
                              "solver")
        if px == py:
            px = py = dx2
        else:
            px, py = px * (dx2 / dx), py * (dx2 / dx)
        nx = max(2, int(round(a_mm / px)))
        ny = max(2, int(round(b_mm / py)))
        levels, msig, pin, pdrop = _level_masks(fr, plan, merge_pours,
                                                nx, ny)
        # the 4 cells/w floor may leave the model over the dense
        # cap (pour-heavy masks) - recorded, not hidden; solving
        # such a model is a solver-scale question, not a map error
    return _Raster(nx, ny, levels, msig, pin, pdrop, merge_pours, w_min,
                   rec, w_drawn)


def _count_floating_pours(fr, plan, merge_pours):
    """Floating pour islands (recorded, kept in the mask): a pour
    polygon not reaching the clip edge and stitched by no via -
    physically floating copper."""
    floating = 0
    if not merge_pours:
        return floating
    tolx = 1e-6 * fr.a_mm + 1e-9
    toly = 1e-6 * fr.b_mm + 1e-9
    vxy = [(v.x_nm / _NM, v.y_nm / _NM) for v in fr.geometry.vias]
    for n in plan.lv_names:
        for cl in fr.by_name[n]:
            if cl.net not in _GND_NETS:
                continue
            for p in cl.polygons:
                bb = np.asarray(p.outline, float) / _NM
                at_wall = (bb[:, 0].min() - fr.x0 < tolx
                           or fr.x1 - bb[:, 0].max() < tolx
                           or bb[:, 1].min() - fr.y0 < toly
                           or fr.y1 - bb[:, 1].max() < toly)
                if at_wall:
                    continue
                hit = any(_point_in_polys(
                    np.array([vx]), np.array([vy]), [p])[0, 0]
                    for vx, vy in vxy)
                if not hit:
                    floating += 1
    return floating


def _place_vias(fr, plan, ras, antipad_clear_mm):
    """-> (span_vias, iports, pnet, pstub, vias_skipped).
    Signal vias between modeled levels become 'span' via DOFs; vias
    leaving a reference sandwich become interior via-gap PORT sites."""
    nx, ny, lv_names, z_of = ras.nx, ras.ny, plan.lv_names, plan.z_of
    lvl_of = {n: q + 1 for q, n in enumerate(lv_names)}
    span_vias, iports, vias_skipped = [], [], 0
    pnet = {}         # iport tuple -> owning net (M3.10 mixed-mode)
    pstub = {}        # iport tuple -> residual stub (p40 K4)

    def truncation_port(via, ic, jc):
        iports.append((0, ic, jc, 'ground'))
        pnet.setdefault(iports[-1], via.net)
        sd = _via_stub(via, fr, plan, antipad_clear_mm)
        if sd is not None:
            pstub.setdefault(iports[-1], sd)

    for via in fr.geometry.vias:
        ic, jc = fr.cell_of(via.x_nm, via.y_nm, nx, ny)
        ic = min(max(ic, 0), nx - 1)
        jc = min(max(jc, 0), ny - 1)
        ends = {via.from_layer, via.to_layer}
        inside = ends & set(lv_names)
        if len(inside) == 2:
            la, lb = sorted(lvl_of[n] for n in inside)
            for li in range(la, lb):
                span_vias.append((li, ic, jc, 'span'))
        elif inside and plan.mode == "sandwich":
            # leaves the modeled stack: interior port site (ground
            # via with a series gap) at the lowest modeled level
            truncation_port(via, ic, jc)
        elif inside:
            vias_skipped += 1     # pour-metal: no plane to leave to
        elif plan.mode == "sandwich":
            # NEITHER endpoint modeled: a through-via barrel still
            # connects every layer it passes (TC1 PS_CK: F.Cu->B.Cu
            # drill carries the In2 route to the F.Cu feed). Tie the
            # modeled levels inside the drill span; the barrel also
            # reaches the reference planes -> truncation port.
            za, zb = sorted((z_of.get(via.from_layer, 0.0),
                             z_of.get(via.to_layer, 0.0)))
            thru = sorted(lvl_of[n] for n in lv_names
                          if za <= z_of.get(n, np.inf) <= zb)
            if thru:
                for la, lb in zip(thru[:-1], thru[1:]):
                    for li in range(la, lb):
                        span_vias.append((li, ic, jc, 'span'))
                truncation_port(via, ic, jc)
            else:
                vias_skipped += 1
    return span_vias, iports, pnet, pstub, vias_skipped


# a site sits up to 1.5 w back from its trace end and up to 8 w further
# in (pyff.extract: walk_to_port_site, refine_port_sites)
SITE_REACH_W = 10.0


def _via_ends_trace_behind(ps, vias):
    """True when one of the truncating vias is the end this site was
    walked in from: same net, behind it along its direction, on its
    axis. The via port already feeds that end; a second one a few cells
    away would load the line in its middle (bridge3090 NV12 pair)."""
    w, d = getattr(ps, "width_nm", None), getattr(ps, "direction", None)
    if not w or not d:
        return False
    ux, uy = {"+x": (1, 0), "-x": (-1, 0),
              "+y": (0, 1), "-y": (0, -1)}[d]
    for v in vias:
        dx, dy = ps.x_nm - v.x_nm, ps.y_nm - v.y_nm
        if (v.net == ps.net and abs(dx * uy - dy * ux) <= w
                and -w <= dx * ux + dy * uy <= SITE_REACH_W * w):
            return True
    return False


def _port_cell(fr, ps, nx, ny, metal):
    """(ic, jc) for a pad port site: its own cell, or where that cell's
    centre is off the copper - a site near a trace end, the end in the
    cell - the nearest cell of the site's net within one cell. Long
    cells along a route (aspect) make that common: a site 0.25 mm in
    from a trace end, in a cell whose centre is past the end, was
    dropped, and with all four of a pair's sites gone the auto end
    ports landed on one trace. None: no such cell.
    metal: (ic, jc) -> bool, the mask the port has to land on."""
    ic, jc = fr.cell_of(ps.x_nm, ps.y_nm, nx, ny)
    if not (0 <= ic < nx and 0 <= jc < ny):
        return None
    if metal(ic, jc):
        return ic, jc
    net = getattr(ps, "net", None)
    polys = [p for cls in fr.by_name.values() for cl in cls
             if net is not None and cl.net == net for p in cl.polygons]
    xs, ys = fr.centers(nx, ny)
    x, y = ps.x_nm / _NM, ps.y_nm / _NM
    best = None
    for i in range(max(ic - 1, 0), min(ic + 2, nx)):
        for j in range(max(jc - 1, 0), min(jc + 2, ny)):
            if not metal(i, j):
                continue
            if polys and not _point_in_polys(
                    xs[i:i + 1], ys[j:j + 1], polys)[0, 0]:
                continue                    # another net's copper
            d = (xs[i] - x) ** 2 + (ys[j] - y) ** 2
            if best is None or d < best[0]:
                best = (d, i, j)
    return None if best is None else best[1:]


def _place_pad_ports(fr, plan, ras, iports, pnet):
    """Pad port sites (net-filtered; clip_geometry keeps only in-window
    sites since M3.4), appended to iports / pnet in place. Sandwich mode:
    only sites on a modeled layer - the rest of the net leaves through
    its vias, which have their own ports."""
    nx, ny = ras.nx, ras.ny
    lvl_of = {n: q + 1 for q, n in enumerate(plan.lv_names)}
    cut = {p[1:3] for p in iports if p[3] == "ground"}
    cut_vias = [v for v in fr.geometry.vias
                if fr.cell_of(v.x_nm, v.y_nm, nx, ny) in cut]
    for ps in fr.geometry.ports:
        if getattr(ps, "net", None) is not None and \
                ps.net not in fr.sig_nets:
            continue
        if plan.mode == "sandwich":
            on = getattr(ps, "layer_name", None)
            if (on is not None and on not in lvl_of) or \
                    _via_ends_trace_behind(ps, cut_vias):
                continue
            # _finalize_ports keeps a ground port on level-0 signal
            # metal only
            cell = _port_cell(fr, ps, nx, ny,
                              lambda i, j: bool(ras.msig[0][i, j]))
            if cell is None:
                continue
            ic, jc = cell
            iports.append((0, ic, jc, 'ground'))
            pnet.setdefault(iports[-1], getattr(ps, "net", None))
        else:
            # pour-metal: series-V span via between the signal cell
            # on the port's own level and the FACING metal cell on
            # the adjacent level (the physical jack: tip = trace,
            # sleeve = pour)
            q = lvl_of.get(getattr(ps, "layer_name", None))
            if q is None:
                continue
            q -= 1                              # 0-based level idx
            cell = _port_cell(fr, ps, nx, ny,
                              lambda i, j: bool(ras.msig[q][i, j]))
            if cell is None:
                continue
            ic, jc = cell
            for r in ([q - 1, q + 1] if q > 0 else [q + 1]):
                if 0 <= r < len(ras.levels) and \
                        ras.levels[r][1][ic, jc] and \
                        ras.msig[q][ic, jc]:
                    iports.append((min(q, r) + 1, ic, jc, 'span'))
                    pnet.setdefault(iports[-1],
                                    getattr(ps, "net", None))
                    break


def _finalize_ports(plan, ras, span_vias, iports):
    """-> (iports, auto_ports). Sanitize: dedup; ground iports must
    land on SIGNAL metal of the lowest level (the via must feed the
    strip, not a pour cell); span iports were metal-checked at creation
    and must not coincide with a real span via (two identical DOFs ->
    singular). Fewer than two ports left -> auto segment-end feeds at
    the extremal signal cells."""
    msig, levels = ras.msig, ras.levels
    taken = {(li, ic, jc) for li, ic, jc, _ in span_vias}
    iports = [p for p in dict.fromkeys(iports)
              if (msig[0][p[1], p[2]] if p[3] == 'ground'
                  else p[:3] not in taken)]
    if len(iports) >= 2:
        return iports, False
    qb = int(np.argmax([m.sum() for m in msig]))
    cells = np.argwhere(msig[qb])
    lo = cells[np.argmin(cells[:, 0])]
    hi = cells[np.argmax(cells[:, 0])]
    if plan.mode == "sandwich":
        iports = [(0, int(lo[0]), int(lo[1]), 'ground'),
                  (0, int(hi[0]), int(hi[1]), 'ground')]
    else:
        iports = []
        for cell in (lo, hi):
            ic, jc = int(cell[0]), int(cell[1])
            for r in ([qb - 1, qb + 1] if qb > 0 else [qb + 1]):
                if 0 <= r < len(levels) and \
                        levels[r][1][ic, jc]:
                    iports.append((min(qb, r) + 1, ic, jc,
                                   'span'))
                    break
        if len(iports) < 2:
            raise BridgeError("pour-metal mode: no pad site "
                              "with facing pour metal - cannot "
                              "place differential ports")
    return iports, True


def _thicken(fr, plan, ras, span_vias, iports, thickness_um):
    """Thick metal (M3.9 item 2, M3.8 multi-sheet model) ->
    (layers, levels, span_vias, t_um). The routed level becomes faces
    at z and z+t plus TWO edge-column sheets at t/3 and 2t/3 (side
    walls carry x-directed current at intermediate height - p37). v1
    scope: ONE routed level in a reference sandwich, ground via ports
    only (splitting the stack renumbers every interface above the
    metal; span-via remap is deferred)."""
    layers, lv_names = plan.layers, plan.lv_names
    if plan.mode != "sandwich" or len(lv_names) != 1 or span_vias \
            or any(p[3] != 'ground' for p in iports):
        raise BridgeError(
            "thick metal v1: single routed level in a "
            "reference sandwich with ground-via ports only")
    if thickness_um == "stackup":
        cu = {l.name: l.thickness_nm
              for l in fr.st.layers if l.role.value == "copper"}
        t_um = (cu.get(lv_names[0]) or 35000) / 1000.0
    else:
        t_um = float(thickness_um)
    t_m = t_um * 1e-6
    e1, d1 = layers[1]
    if t_m >= d1:
        raise BridgeError(
            f"copper t={t_um} um >= dielectric above "
            f"({d1 * 1e6:.0f} um)")
    layers = [layers[0]] + [(e1, t_m / 3)] * 3 \
        + [(e1, d1 - t_m)] + list(layers[2:])
    mask = ras.levels[0][1]
    lower = mask.copy()
    lower[:, 1:] &= ~mask[:, :-1]
    upper = mask.copy()
    upper[:, :-1] &= ~mask[:, 1:]
    levels = [(1, mask), (2, lower | upper),
              (3, lower | upper), (4, mask)]
    # a real conductor's faces are connected EVERYWHERE:
    # stacked span vias tie them galvanically at each port
    # barrel (the via drills through the trace) AND on a
    # coarse stitch grid along the metal. Convicted in two
    # steps: no ties = top face floats, 11% of the Wheeler
    # shift, eps_eff +1.6% (energy parked in the 35 um gap);
    # port-only ties = 80% shift but eps_eff still +1.4%
    # (a slow inter-face mode survives between ports)
    # stitch along the EDGE columns: the mid-edge sheets are
    # what floats (narrow strips the full line length -
    # interior stitching left eps_eff +1.5%: the barrels
    # passed through interfaces where the edge sheets have no
    # metal, so the side-wall sheets stayed galvanically
    # disconnected and slow-wave loaded the line)
    tie_at = {(ic, jc) for _li, ic, jc, _k in iports}
    step = 4
    emask = levels[1][1]
    tie_at |= {(ic, jc)
               for ic in range(0, ras.nx, step)
               for jc in range(ras.ny)
               if emask[ic, jc]}
    new_ties = [(lay, ic, jc, 'span')
                for ic, jc in sorted(tie_at)
                for lay in (1, 2, 3)]
    return layers, levels, span_vias + new_ties, t_um


def board_to_mom_ml(geometry, cells_per_w=8, dx_mm=None, km=8,
                    plane_cover=0.80, pour_mode="mask",
                    dense_cap=9000, sigma=None, tan_d=None,
                    thickness_um=None, level_pick="deepest",
                    antipad_clear_mm=0.25, aspect=1.0):
    """Multi-level bridge (M3.3, pours v3 in M3.4): several routed
    copper levels between a reference floor and cover. Reference
    planes may be GND POURS: a layer is a reference when its GND
    copper covers >= plane_cover of the dilated signal footprint.
    Coplanar pours on modeled levels JOIN the mask as metal
    (pour_mode="mask"; "drop" restores the M3.3 signal-only masks).
    When NO layer qualifies as a reference (sparse-pour 2-layer
    boards) the bridge falls back to POUR-AS-METAL mode: every
    copper layer becomes a modeled level (signal + pour merged),
    the box floor/cover are synthetic air standoffs, pours ground
    through their wall attach (the clip cuts them at the box edge)
    and their GND stitching vias (span DOFs), and pad ports become
    SERIES-V SPAN vias between the signal cell and the facing pour
    cell - a floor ground-via would be an unphysical stub through
    the air standoff. Signal vias between modeled levels become
    'span' via DOFs; signal vias leaving a reference sandwich become
    INTERIOR via-gap PORT sites; pad port sites (geometry.ports,
    net-filtered) become interior ports. Returns MomBoardModel with
    model.levels / model.vias / model.iports in meta.

    aspect > 1: cells that many times longer along an axis-aligned
    route than across it (see _raster_levels). meta["cells_across_w"]
    always records how many cells span the narrowest trace."""
    from .rooftop import MultiRooftopZ
    fr = _frame(geometry)
    plan = _plan_stack(fr, plane_cover, level_pick, tan_d)
    ras = _raster_levels(fr, plan, cells_per_w, dx_mm, pour_mode,
                         dense_cap, aspect)
    floating = _count_floating_pours(fr, plan, ras.merge_pours)
    span_vias, iports, pnet, pstub, vias_skipped = _place_vias(
        fr, plan, ras, antipad_clear_mm)
    _place_pad_ports(fr, plan, ras, iports, pnet)
    iports, auto_ports = _finalize_ports(plan, ras, span_vias, iports)
    layers, levels, t_um = plan.layers, ras.levels, None
    if thickness_um:
        layers, levels, span_vias, t_um = _thicken(
            fr, plan, ras, span_vias, iports, thickness_um)
    stack = Stack(tuple(layers), 1)
    nx, ny = ras.nx, ras.ny
    ml = MultiRooftopZ(fr.a_mm * 1e-3, fr.b_mm * 1e-3, nx, ny, levels,
                       stack, km=km, sigma=sigma)
    sig_nets = fr.sig_nets
    meta = {"levels": plan.lv_names, "floor": plan.floor,
            "cover": plan.cover or "air", "vias": span_vias,
            "mode": plan.mode, "flipped": plan.flip,
            "truncated_signal_on_refs": plan.truncated,
            "pours_in_mask": ras.pours_in_mask,
            "pours_dropped": ras.pours_dropped,
            "floating_pours": floating,
            "vias_skipped": vias_skipped,
            "auto_end_ports": auto_ports,
            "over_dense_cap": ml.n > 9000,
            "iports": iports, "nx": nx, "ny": ny,
            # per-iport owning net (None where unknown, e.g. auto
            # end feeds on multi-net models) - M3.10 mixed-mode
            "iport_nets": [
                pnet.get(p, (next(iter(sig_nets))
                             if len(sig_nets) == 1 else None))
                for p in iports],
            # p40 K4: residual through-stub past the truncation
            # plane, None where absent; antipad clearance is a
            # DECLARED ASSUMPTION (KiCad zone rules not extracted)
            "iport_stubs": [pstub.get(p) for p in iports],
            "antipad_clear_mm": antipad_clear_mm,
            "thickness_um": t_um,
            "dx_mm": round(fr.a_mm / nx, 5),
            "sigma": sigma, "tan_d": tan_d,
            "stack": [(round(complex(e).real, 3), round(t, 6))
                      for e, t in layers]}
    # cells spanning the narrowest signal trace, across the route when
    # its direction is known (anisotropic), else at the coarser pitch
    px, py = fr.a_mm / nx, fr.b_mm / ny
    across = max(px, py)
    if ras.aspect is not None:
        meta["aspect"] = ras.aspect
        if ras.aspect["applied"]:
            # dy_mm exists only on anisotropic grids: square-cell
            # models keep the meta they always had
            meta["dy_mm"] = round(py, 5)
            across = py if ras.aspect["axis"] == "x" else px
    meta["cells_across_w"] = round(ras.w_drawn / across, 2)
    meta["w_min_mm"] = round(ras.w_drawn, 5)
    return MomBoardModel(rz=ml, ports=iports, meta=meta)


def solve_iports(model, freq, edge=False):
    """S-params of a multi-level bridge model at its interior ports
    (unit series V per via port). Returns (S, Y). FF_MOM_GPU=1
    routes fill + LU through cupy (mixed-precision refined LU, see
    mom.gpu); the CPU path is the numpy default, bit-identical to
    M3.4. edge=True augments the strip basis with the M3.8
    edge-singular half-rooftops (single-level models, CPU)."""
    from .gpu import get_cupy, solve_mixed, want_gpu
    from .ports import s_from_y
    from .via import extend_with_vias, via_blocks
    ml = model.rz
    vias = model.meta["vias"] + model.meta["iports"]
    np_ = len(model.meta["iports"])
    from .rooftop import _free_pool
    xp = get_cupy() if want_gpu() else np
    if edge:
        # CONVICTED (p39_diff.json edge_product): the M3.8 edge
        # augmentation was validated with WALL-GAP ports that
        # excite/measure the full augmented column; interior via
        # ports couple through junction charge built on STRIP
        # divergence only, so the port sees a fraction of the
        # line current and reads as an open (|S11|=1.000 / 0.9996
        # at 3 / 8 cells per width vs plain 0.53 / 0.03; Tikhonov
        # to 0.5x diag leaves |S21|<=0.06). Fix = edge-subspace
        # via-junction columns + edge current in the measurement.
        # edge="unsafe" runs anyway for research/repro.
        if edge != "unsafe":
            raise BridgeError(
                "edge basis does not compose with interior via "
                "ports yet - see p39_diff.json edge_product "
                "(edge='unsafe' to reproduce)")
        if len(ml.rz) != 1:
            raise BridgeError("edge basis v1: single-level "
                              "models only")
        from .edgebasis import assemble_with_edges
        zz_e, edges = assemble_with_edges(ml.rz[0], freq, xp=xp)
        n, ne, nv = ml.n, len(edges), len(vias)
        zz = np.zeros((n + ne + nv, n + ne + nv), complex)
        zz[:n + ne, :n + ne] = zz_e
        del zz_e
        cols, dvv = via_blocks(ml, freq, vias, np)
        zz[:n, n + ne:] = cols
        zz[n + ne:, :n] = cols.T
        zz[n + ne:, n + ne:] = dvv
        n0 = n + ne + len(model.meta["vias"])
        rhs = np.zeros((zz.shape[0], np_))
        for q in range(np_):
            rhs[n0 + q, q] = 1.0
        sol = np.linalg.solve(zz, rhs)
        y = sol[n0:n0 + np_, :]
        return s_from_y(np.asarray(y)), y
    nt = ml.n + len(vias)
    zz = xp.zeros((nt, nt), complex)
    ml.assemble(freq, xp=xp, out=zz[:ml.n, :ml.n])
    _free_pool(xp)
    extend_with_vias(ml, freq, None, vias, xp=xp, out=zz)
    _free_pool(xp)
    n0 = ml.n + len(model.meta["vias"])
    rhs = xp.zeros((zz.shape[0], np_))
    for q in range(np_):
        rhs[n0 + q, q] = 1.0
    if xp is np:
        sol = np.linalg.solve(zz, rhs)
    else:
        sol, _, _ = solve_mixed(zz, rhs, xp)
    y = sol[n0:n0 + np_, :]
    if xp is not np:
        y = xp.asnumpy(y)
    return s_from_y(np.asarray(y)), y
