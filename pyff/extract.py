# SPDX-License-Identifier: Apache-2.0
"""pyff-extract: selected nets -> BoardGeometry via the KiCad IPC API.

Board-access patterns adapted from OrthoRoute (MIT, (c) 2025 bbenchoff).

Pipeline per net:
  tracks/arcs -> shapely buffers (round caps), zones -> filled polygons,
  pads -> KiCad-computed pad polygons, all unioned per copper layer.
Stackup comes from IPC with per-field provenance; gaps are filled from the
.kicad_pcb s-expression parser (pyff.kicad_pcb_parser) and finally from
conservative FR4 defaults, every substitution recorded in the report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from shapely.geometry import LineString
from shapely.geometry import Polygon as ShpPolygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .model import (
    BoardGeometry,
    CopperLayerGeometry,
    LayerRole,
    Polygon,
    PortSpec,
    Stackup,
    StackupLayer,
    Via,
)

# KiCad BoardStackupLayerType values (board.proto)
_BST_COPPER = 1
_BST_DIELECTRIC = 2
_BST_SILKSCREEN = 3
_BST_SOLDERMASK = 4
_BST_SOLDERPASTE = 5

# conservative defaults when neither IPC nor the file provide values
DEFAULT_ER = 4.5
DEFAULT_TAND = 0.02
DEFAULT_COPPER_NM = 35_000
DEFAULT_BOARD_NM = 1_600_000

ARC_SEG_PER_QUARTER = 8  # arc sampling density (segments per 90 degrees)


@dataclass
class ExtractionReport:
    """Provenance + diagnostics for one extraction (not part of the geometry)."""

    stackup_source: str = "ipc"          # ipc | sexpr | assumed | mixed
    assumed_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    def assume(self, what: str) -> None:
        self.assumed_fields.append(what)


# ---------------------------------------------------------------------------
# stackup
# ---------------------------------------------------------------------------

def _copper_name(bl_value: int, user_name: str) -> str:
    if user_name:
        return user_name
    from kipy.board_types import BoardLayer

    n = BoardLayer.Name(bl_value)          # e.g. "BL_F_Cu"
    return n.removeprefix("BL_").replace("_", ".")


def extract_stackup(board, report: ExtractionReport,
                    board_path: Optional[str] = None) -> Stackup:
    """IPC stackup -> pyff Stackup, with s-expr fallback for dielectric data."""
    ipc = board.get_stackup()
    layers: list[StackupLayer] = []
    dielectric_idx = 0

    file_stackup = None  # lazy s-expr fallback

    def sexpr_dielectric(idx: int) -> Optional[dict]:
        nonlocal file_stackup
        if board_path is None:
            return None
        if file_stackup is None:
            from .kicad_pcb_parser import parse_stackup

            try:
                file_stackup = parse_stackup(board_path)
            except Exception as e:  # noqa: BLE001
                report.warnings.append(f"s-expr stackup parse failed: {e}")
                file_stackup = {"dielectrics": []}
        ds = file_stackup.get("dielectrics", [])
        return ds[idx] if idx < len(ds) else None

    for l in ipc.layers:
        t = l.type
        if t == _BST_COPPER:
            name = _copper_name(l.layer, l.user_name)
            thickness = l.thickness
            if thickness <= 0:
                thickness = DEFAULT_COPPER_NM
                report.assume(f"{name}.thickness={DEFAULT_COPPER_NM}nm")
            layers.append(StackupLayer(name, LayerRole.COPPER, thickness,
                                       kicad_layer=int(l.layer)))
        elif t == _BST_DIELECTRIC:
            sub = list(l.dielectric.layers) if l.dielectric else []
            fallback = sexpr_dielectric(dielectric_idx)
            if not sub:
                er = tand = None
                thickness = l.thickness
                material = l.material_name
                if fallback:
                    er = fallback.get("epsilon_r")
                    tand = fallback.get("loss_tangent")
                    material = material or fallback.get("material", "")
                    thickness = thickness or fallback.get("thickness_nm", 0)
                name = f"dielectric {dielectric_idx + 1}"
                if er is None:
                    er = DEFAULT_ER
                    report.assume(f"{name}.epsilon_r={DEFAULT_ER}")
                if tand is None:
                    tand = DEFAULT_TAND
                    report.assume(f"{name}.loss_tangent={DEFAULT_TAND}")
                layers.append(StackupLayer(
                    name, LayerRole.DIELECTRIC_CORE, thickness,
                    epsilon_r=er, loss_tangent=tand, material=material))
            else:
                for j, d in enumerate(sub):
                    name = f"dielectric {dielectric_idx + 1}" + (f".{j + 1}" if len(sub) > 1 else "")
                    er = d.epsilon_r
                    tand = d.loss_tangent
                    if not er:
                        fb = fallback or {}
                        er = fb.get("epsilon_r") or DEFAULT_ER
                        report.assume(f"{name}.epsilon_r={er}")
                    if tand is None or tand == 0.0:
                        fb = fallback or {}
                        tand = fb.get("loss_tangent")
                        if tand is None:
                            tand = DEFAULT_TAND
                            report.assume(f"{name}.loss_tangent={DEFAULT_TAND}")
                    layers.append(StackupLayer(
                        name, LayerRole.DIELECTRIC_CORE, d.thickness,
                        epsilon_r=er, loss_tangent=tand, material=d.material_name))
            dielectric_idx += 1
        elif t == _BST_SOLDERMASK:
            name = l.user_name or "mask"
            layers.append(StackupLayer(name, LayerRole.SOLDERMASK,
                                       max(l.thickness, 0), epsilon_r=3.3))
        # silkscreen / paste: no EM relevance in v0, skipped

    if report.assumed_fields:
        report.stackup_source = "mixed"

    # Sanity: dielectric total should roughly match nominal board thickness
    total = sum(x.thickness_nm for x in layers
                if x.role in (LayerRole.COPPER, LayerRole.DIELECTRIC_CORE,
                              LayerRole.DIELECTRIC_PREPREG))
    if total < 200_000:
        report.warnings.append(
            f"stackup total {total}nm implausible; check board file stackup section")

    return Stackup(layers=tuple(layers))


# ---------------------------------------------------------------------------
# copper geometry
# ---------------------------------------------------------------------------

def _arc_points(arc, seg_per_quarter: int = ARC_SEG_PER_QUARTER) -> list[tuple[float, float]]:
    """Sample an ArcTrack (start/mid/end) into a polyline, endpoints exact."""
    c = arc.center()
    if c is None:
        return [(arc.start.x, arc.start.y), (arc.end.x, arc.end.y)]
    r = arc.radius()
    a0 = math.atan2(arc.start.y - c.y, arc.start.x - c.x)
    a_mid = math.atan2(arc.mid.y - c.y, arc.mid.x - c.x)
    a1 = math.atan2(arc.end.y - c.y, arc.end.x - c.x)

    # choose sweep direction that passes through mid
    def sweep(from_a, to_a, ccw):
        d = (to_a - from_a) % (2 * math.pi)
        return d if ccw else d - 2 * math.pi

    def contains(from_a, delta, a):
        steps = 64
        for i in range(steps + 1):
            if abs(((from_a + delta * i / steps) - a + math.pi) % (2 * math.pi) - math.pi) < 0.05:
                return True
        return False

    d_ccw = sweep(a0, a1, True)
    delta = d_ccw if contains(a0, d_ccw, a_mid) else sweep(a0, a1, False)
    n = max(2, int(abs(delta) / (math.pi / 2) * seg_per_quarter) + 1)
    pts = [(c.x + r * math.cos(a0 + delta * i / n),
            c.y + r * math.sin(a0 + delta * i / n)) for i in range(n + 1)]
    pts[0] = (arc.start.x, arc.start.y)
    pts[-1] = (arc.end.x, arc.end.y)
    return pts


def _poly_with_holes_to_shapely(p) -> Optional[ShpPolygon]:
    """kipy PolygonWithHoles -> shapely (arcs in nodes sampled)."""

    def ring(polyline) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for node in polyline.nodes:
            if node.has_point:
                v = node.point
                pts.append((v.x, v.y))
            elif node.has_arc:
                a = node.arc
                pts.extend(_sample_smes(a))
        return pts

    outline = ring(p.outline)
    if len(outline) < 3:
        return None
    holes = [ring(h) for h in p.holes]
    return ShpPolygon(outline, [h for h in holes if len(h) >= 3])


def _sample_smes(a, seg_per_quarter: int = ARC_SEG_PER_QUARTER) -> list[tuple[float, float]]:
    """Sample a kipy ArcStartMidEnd into points."""
    from kipy.geometry import arc_center, arc_radius

    c = arc_center(a.start, a.mid, a.end)
    if c is None:
        return [(a.start.x, a.start.y), (a.end.x, a.end.y)]
    r = arc_radius(a.start, a.mid, a.end)
    a0 = math.atan2(a.start.y - c.y, a.start.x - c.x)
    a_mid = math.atan2(a.mid.y - c.y, a.mid.x - c.x)
    a1 = math.atan2(a.end.y - c.y, a.end.x - c.x)
    d_ccw = (a1 - a0) % (2 * math.pi)

    def on(from_a, delta, ang):
        for i in range(65):
            if abs(((from_a + delta * i / 64) - ang + math.pi) % (2 * math.pi) - math.pi) < 0.05:
                return True
        return False

    delta = d_ccw if on(a0, d_ccw, a_mid) else d_ccw - 2 * math.pi
    n = max(2, int(abs(delta) / (math.pi / 2) * seg_per_quarter) + 1)
    return [(c.x + r * math.cos(a0 + delta * i / n),
             c.y + r * math.sin(a0 + delta * i / n)) for i in range(n + 1)]


def _shapely_to_model(geom) -> tuple[Polygon, ...]:
    """shapely (Multi)Polygon -> model Polygons (CCW outlines, int nm)."""
    polys = []
    parts = getattr(geom, "geoms", [geom])
    for g in parts:
        if g.is_empty or g.area == 0:
            continue
        g = orient(g, sign=1.0)  # CCW exterior, CW holes

        def to_int_ring(coords):
            ring = [(int(round(x)), int(round(y))) for x, y in coords]
            if ring and ring[0] == ring[-1]:
                ring = ring[:-1]
            return tuple(ring)

        outline = to_int_ring(g.exterior.coords)
        holes = tuple(to_int_ring(h.coords) for h in g.interiors)
        if len(outline) >= 3:
            polys.append(Polygon(outline=outline, holes=holes))
    return tuple(polys)


def _layer_names_by_id(stackup: Stackup) -> dict[int, str]:
    return {l.kicad_layer: l.name for l in stackup.copper_layers()}


def extract_copper(board, nets: Sequence[str], stackup: Stackup,
                   report: ExtractionReport) -> tuple[CopperLayerGeometry, ...]:
    by_id = _layer_names_by_id(stackup)
    net_set = set(nets)

    # (layer_name, net) -> list of shapely geoms
    buckets: dict[tuple[str, str], list] = {}

    def add(layer_id: int, net: str, geom) -> None:
        if geom is None or geom.is_empty:
            return
        name = by_id.get(layer_id)
        if name is None:
            return  # non-copper or unmapped layer
        buckets.setdefault((name, net), []).append(geom)

    tracks = board.get_tracks()
    n_tracks = 0
    for t in tracks:
        net = t.net.name
        if net not in net_set:
            continue
        n_tracks += 1
        w = t.width
        if hasattr(t, "mid"):  # ArcTrack
            line = LineString(_arc_points(t))
        else:
            line = LineString([(t.start.x, t.start.y), (t.end.x, t.end.y)])
        add(t.layer, net, line.buffer(w / 2.0, quad_segs=ARC_SEG_PER_QUARTER))

    n_zone_polys = 0
    for z in board.get_zones():
        znet = z.net
        zname = znet.name if znet is not None else ""
        if zname not in net_set:
            continue
        fp = z.filled_polygons
        if callable(fp):
            fp = fp()
        for layer_id, polys in fp.items():
            for p in polys:
                sp = _poly_with_holes_to_shapely(p)
                if sp is not None:
                    n_zone_polys += 1
                    add(layer_id, zname, sp)

    n_pads = 0
    pads = [p for p in board.get_pads() if p.net.name in net_set]
    for layer_id, on_layer in _pads_by_layer(board, pads, by_id).items():
        for pad in on_layer:
            # one at a time: the list form leaves out pads without a
            # shape, which pairs every later shape with the wrong pad
            shp = board.get_pad_shapes_as_polygons(pad, layer_id)
            if shp is None:
                continue
            sp = _poly_with_holes_to_shapely(shp)
            if sp is not None:
                n_pads += 1
                add(layer_id, pad.net.name, sp)

    report.counts.update(tracks=n_tracks, zone_polygons=n_zone_polys, pad_shapes=n_pads)

    out = []
    merged_by_key = {}
    for (layer_name, net), geoms in sorted(buckets.items()):
        merged = unary_union(geoms)
        merged_by_key[(layer_name, net)] = merged
        out.append(CopperLayerGeometry(
            layer_name=layer_name, polygons=_shapely_to_model(merged), net=net))

    # copper consistency audit: different-net copper overlapping on one
    # layer means the model will FUSE those nets the moment it is meshed
    # - no solver or mesh downstream can un-short it. (StickHub's overlaps,
    # long put down to its board data, were this module drawing every SMD
    # pad on every layer - see _pads_by_layer.)
    NM2 = 1e12   # nm^2 per mm^2
    layers = sorted({k[0] for k in merged_by_key})
    for layer_name in layers:
        nets_here = [n for (l, n) in merged_by_key if l == layer_name]
        for i, a in enumerate(nets_here):
            for b in nets_here[i + 1:]:
                inter = merged_by_key[(layer_name, a)].intersection(
                    merged_by_key[(layer_name, b)])
                if inter.area > 1e6:   # > 0.001 mm^2
                    c = inter.centroid
                    report.warnings.append(
                        f"copper-overlap: {a} and {b} share "
                        f"{inter.area / NM2:.4f} mm^2 on {layer_name} near "
                        f"({c.x / 1e6:.2f},{c.y / 1e6:.2f}) mm - nets WILL "
                        f"fuse in the model (stale zone fill or DRC "
                        f"violation in the board data)")
    return tuple(out)


def _pads_by_layer(board, pads, layer_ids) -> dict[int, list]:
    """{layer_id: pads that have copper there}.

    get_pad_shapes_as_polygons returns a pad's shape for ANY layer asked,
    present or not. Taking that at face value (until 2026-12) drew every
    SMD pad on every copper layer: phantom copper that shorted whatever
    was routed on the other side (StickHub: U1 on B.Cu tied /U1D+ to
    /U1D- on F.Cu)."""
    layer_ids = list(layer_ids)
    if not pads:
        return {}
    present = None
    check = getattr(board, "check_padstack_presence_on_layers", None)
    if check is not None:
        try:
            present = {item.id.value: where
                       for item, where in check(pads, layer_ids).items()}
        except Exception:               # KiCad before 9.0.3
            present = None

    def has(pad, lid):
        if present is not None:
            return present.get(pad.id.value, {}).get(lid, False)
        return lid in list(pad.padstack.layers)

    return {lid: [p for p in pads if has(p, lid)] for lid in layer_ids}


def extract_vias(board, nets: Sequence[str], stackup: Stackup,
                 report: ExtractionReport) -> tuple[Via, ...]:
    by_id = _layer_names_by_id(stackup)
    net_set = set(nets)
    copper_names = [l.name for l in stackup.copper_layers()]
    out = []
    for v in board.get_vias():
        net = v.net.name
        if net not in net_set:
            continue
        drill = v.drill_diameter
        dia = v.diameter
        start = by_id.get(v.padstack.drill.start_layer, copper_names[0])
        end = by_id.get(v.padstack.drill.end_layer, copper_names[-1])
        try:
            out.append(Via(x_nm=v.position.x, y_nm=v.position.y,
                           drill_nm=drill, diameter_nm=dia,
                           from_layer=start, to_layer=end, net=net))
        except ValueError as e:
            report.warnings.append(f"via at ({v.position.x},{v.position.y}) skipped: {e}")
    return tuple(out)


# ---------------------------------------------------------------------------
# ports: degree-1 endpoints of the net's track graph
# ---------------------------------------------------------------------------

class _Seg:
    """Minimal track view used by the port-site walker (unit-testable)."""

    __slots__ = ("sx", "sy", "ex", "ey", "layer", "width")

    def __init__(self, sx, sy, ex, ey, layer, width):
        self.sx, self.sy, self.ex, self.ey = sx, sy, ex, ey
        self.layer, self.width = layer, width


def _axis_dir(dx: float, dy: float, ratio: float = 20.0):
    """Axis-snapped unit direction, or None for oblique segments."""
    if abs(dx) >= ratio * max(abs(dy), 1e-9):
        return ("+x", 1, 0) if dx > 0 else ("-x", -1, 0)
    if abs(dy) >= ratio * max(abs(dx), 1e-9):
        return ("+y", 0, 1) if dy > 0 else ("-y", 0, -1)
    return None


# Segments an endpoint walk may cross. Not a distance: one KiCad arc or
# teardrop is a dozen segments of 0.04 mm (StickHub's clean run is 25 in).
MAX_HOPS = 64
FAR_WALK_NM = 2_000_000         # mention walks longer than this


def walk_to_port_site(segs: list, start_xy: tuple, tol_nm: int,
                      max_hops: int = MAX_HOPS):
    """From a degree-1 endpoint, walk inward along the track chain to the
    first axis-aligned segment long enough to host an in-line port cleanly.

    Port length adapts to trace width: max(3w, 250um) capped at 500um; the
    hosting segment must offer port_len + 3w of straight run, and the port
    is set back 1.5w from the chain-near end (clear of the pad/joint).

    Returns (site_x, site_y, direction, width_nm, port_len_nm, setback_nm)
    or None when no clean site exists within max_hops (caller warns).
    """
    found = _walk(segs, start_xy, tol_nm, max_hops)
    return found[0] if found else None


# A track that runs near an axis without being on it: 1 in 8 is 7 degrees.
# Accepted only before the walk would go through a via (see _walk).
NEAR_AXIS_RATIO = 8.0


def _walk(segs, start_xy, tol_nm, max_hops=MAX_HOPS):
    """walk_to_port_site's result, the segment that hosts the port and
    the length walked to reach it; None when there is no site.

    A port stays on the layer its track end is on when it can: first an
    axis-aligned run there, then one within NEAR_AXIS_RATIO of an axis
    (the port points along the axis). Only with neither does the walk
    go on through a via. A port past a via has the via and the track
    behind it hanging off its feed, half cleared: on bridge3090 the
    capacitor-end ports of NV12_L0L0 sat 0.4 mm past their vias, behind
    a 1-in-12 track the strict rule refused, and the pair read 6 %
    non-reciprocal; on that track it is 0.1 % (validation/reports/
    p48_pair_fdtd.json)."""
    start = _walk_on(segs, start_xy, tol_nm, max_hops, one_layer=True)
    if start is None:
        start = _walk_on(segs, start_xy, tol_nm, max_hops, one_layer=True,
                         ratio=NEAR_AXIS_RATIO)
    return start if start is not None else _walk_on(
        segs, start_xy, tol_nm, max_hops)


def _walk_on(segs, start_xy, tol_nm, max_hops, one_layer=False,
             ratio=20.0):
    """One walk: through vias unless one_layer, hosting the port on the
    first segment within ratio of an axis that is long enough."""
    import math

    def near(ax, ay, bx, by):
        return abs(ax - bx) <= tol_nm and abs(ay - by) <= tol_nm

    cur = start_xy
    prev = None
    walked = 0.0
    for _ in range(max_hops):
        seg = None
        for s in segs:
            if s is prev:
                continue
            if near(s.sx, s.sy, *cur) or near(s.ex, s.ey, *cur):
                seg = s
                break
        if seg is None:
            return None
        if one_layer and prev is not None and seg.layer != prev.layer:
            return None
        if near(seg.sx, seg.sy, *cur):
            fx, fy = seg.ex, seg.ey
        else:
            fx, fy = seg.sx, seg.sy
        dx, dy = fx - cur[0], fy - cur[1]
        seg_len = math.hypot(dx, dy)
        w = seg.width
        port_len = min(500_000.0, max(3.0 * w, 250_000.0))
        setback = 1.5 * w
        ad = _axis_dir(dx, dy, ratio)
        if ad is not None and seg_len >= port_len + 3.0 * w:
            direction, ux, uy = ad
            site = (int(round(cur[0] + ux * setback)),
                    int(round(cur[1] + uy * setback)))
            return ((site[0], site[1], direction, int(w),
                     int(port_len), int(setback)), seg, walked)
        walked += seg_len
        prev = seg
        cur = (fx, fy)
    return None


def raw_site_direction(segs, start_xy, into, width_nm, tol_nm):
    """Direction of a port left at a raw track end: where the track has
    got to after 3 widths (0.5 mm at least), not where its last segment
    points. Tracks end in jogs onto their pads - 36 um on HackRF
    marzipan - and a port along the jog points across the net."""
    import math

    def near(ax, ay, bx, by):
        return abs(ax - bx) <= tol_nm and abs(ay - by) <= tol_nm

    reach = max(3.0 * width_nm, 500_000.0)
    cur, prev, walked = start_xy, None, 0.0
    while walked < reach:
        seg = next((s for s in segs if s is not prev and (
            near(s.sx, s.sy, *cur) or near(s.ex, s.ey, *cur))), None)
        if seg is None:
            break
        far = (seg.ex, seg.ey) if near(seg.sx, seg.sy, *cur) \
            else (seg.sx, seg.sy)
        step = math.hypot(far[0] - cur[0], far[1] - cur[1])
        if walked + step > reach and step > 0:      # stop at the reach
            t = (reach - walked) / step
            far = (cur[0] + t * (far[0] - cur[0]),
                   cur[1] + t * (far[1] - cur[1]))
            step = reach - walked
        walked += step
        prev, cur = seg, far
    dx, dy = cur[0] - start_xy[0], cur[1] - start_xy[1]
    if dx == 0 and dy == 0:
        dx, dy = into
    if abs(dx) >= abs(dy):
        return "+x" if dx >= 0 else "-x"
    return "+y" if dy >= 0 else "-y"


def extract_bridges(board, nets, stackup, report=None):
    """2-pad passives touching the selected nets -> Bridge records
    (P2 component bridging v0). Layer resolution v0: the first copper
    layer (SMD passives on outer layers; refined when the pad API
    exposes per-pad layers)."""
    from .model import Bridge
    net_set = set(nets)
    coppers = [l.name for l in stackup.copper_layers()]
    out = []
    for fp in board.get_footprints():
        try:
            pads = list(fp.definition.pads)
        except Exception:
            continue
        if len(pads) != 2:
            continue
        pnets = [p.net.name if p.net else "" for p in pads]
        if not (set(pnets) & net_set):
            continue
        try:
            ref = fp.reference_field.text.value
            val = fp.value_field.text.value
        except Exception:
            ref, val = "?", "?"
        kind = ref[0].upper() if ref and ref[0].upper() in "CRL" else "?"
        out.append(Bridge(
            ref=ref, value_str=val, kind=kind,
            x0_nm=pads[0].position.x, y0_nm=pads[0].position.y,
            x1_nm=pads[1].position.x, y1_nm=pads[1].position.y,
            layer_name=coppers[0], net_a=pnets[0], net_b=pnets[1]))
        if report is not None and kind not in ("C", "R"):
            report.warnings.append(
                f"bridge {ref} ({val}) kind {kind}: recorded, not "
                f"electrically bridged in v0")
    return tuple(out)


def find_net_endpoints(board, net: str, stackup: Stackup,
                       tol_nm: int = 1000,
                       warnings: Optional[list] = None) -> list[PortSpec]:
    """Port sites for a net: degree-1 track endpoints, each walked back
    onto a clean straight trace run (P1.2 port calibration - ports that
    sit ON pads/branches measure garbage V/I; see docs/p0-status.md).

    Falls back to the raw endpoint (with a warning) when no straight run
    exists within the walk budget.
    """
    by_id = _layer_names_by_id(stackup)
    segs_by_layer: dict[int, list[_Seg]] = {}
    pts: list[tuple[int, int, int, tuple[float, float], int]] = []
    for t in board.get_tracks():
        if t.net.name != net:
            continue
        s, e = t.start, t.end
        segs_by_layer.setdefault(t.layer, []).append(
            _Seg(s.x, s.y, e.x, e.y, t.layer, t.width))
        pts.append((s.x, s.y, t.layer, (e.x - s.x, e.y - s.y), t.width))
        pts.append((e.x, e.y, t.layer, (s.x - e.x, s.y - e.y), t.width))

    all_segs = [s for ss in segs_by_layer.values() for s in ss]
    ports = []
    used = [False] * len(pts)
    for i, (x, y, lid, into, width) in enumerate(pts):
        if used[i]:
            continue
        degree = 0
        for j, (x2, y2, _l2, _d2, _w2) in enumerate(pts):
            if i != j and abs(x - x2) <= tol_nm and abs(y - y2) <= tol_nm:
                degree += 1
                used[j] = True
        if degree != 0:
            continue
        name = by_id.get(lid)
        if name is None:
            continue
        found = _walk(all_segs, (x, y), tol_nm)
        if found is not None:
            (sx, sy, direction, w, _plen, _sb), host, walked = found
            # the walk may cross a via: the port is on the layer of the
            # track it landed on, not of the endpoint it started from
            name = by_id.get(host.layer, name)
            if walked > FAR_WALK_NM and warnings is not None:
                warnings.append(
                    f"{net}: port P{len(ports) + 1} sits on {name} "
                    f"{walked / 1e6:.1f} mm in from the track end at "
                    f"({x / 1e6:.2f},{y / 1e6:.2f}) mm - the first "
                    "straight run; what lies before it is not simulated")
            ports.append(PortSpec(
                name=f"P{len(ports) + 1}", x_nm=sx, y_nm=sy,
                layer_name=name, net=net, direction=direction, width_nm=w,
                site_kind="trace_end"))
        else:
            direction = raw_site_direction(
                segs_by_layer[lid], (x, y), into, width, tol_nm)
            if warnings is not None:
                warnings.append(
                    f"{net}: no straight run near endpoint ({x},{y}); "
                    f"port at raw endpoint - calibration unreliable")
            ports.append(PortSpec(
                name=f"P{len(ports) + 1}", x_nm=x, y_nm=y,
                layer_name=name, net=net, direction=direction, width_nm=width,
                site_kind="raw"))
    return ports


def refine_port_sites(ports: list, copper, stackup: Stackup,
                      report: ExtractionReport,
                      max_slide_widths: int = 8) -> list:
    """Slide each port site along its direction until the port footprint
    (a) clears same-layer foreign copper by >=1 width on each side and
    (b) sits over a return on a reference layer (nearest first): one
    piece of ANOTHER net's copper under all of the footprint and most of
    the strip a trace width to each side - a trace crossing underneath is not a return (StickHub
    P4 referred /U1D- to /U1D+),
    never leaving its own net's copper: a slide is along an axis, the
    trace need not be (StickHub P2 ended up 0.9 mm beside a diagonal).

    Root causes this kills (measured on StickHub, see P1.2 notes): a port
    box within ~1w of a coplanar pour shorts through its own added metal
    (Z0 ~ 2 ohm); a reference layer with no copper over the column reads
    open (Z0 ~ 600 ohm). Failures keep the original site and warn - the
    run_board audit then flags the port.
    """
    from dataclasses import replace as _replace

    from shapely.geometry import Polygon as ShpPolygon
    from shapely.geometry import box as shp_box

    import collections

    per_layer: dict[str, list[tuple[str, ShpPolygon]]] = {}
    for c in copper:
        for poly in c.polygons:
            per_layer.setdefault(c.layer_name, []).append(
                (c.net, ShpPolygon(poly.outline, poly.holes)))

    coppers = stackup.copper_layers()
    dirs = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
    relief: dict = collections.defaultdict(list)
    unsited: dict = collections.defaultdict(list)

    out = []
    for p in ports:
        if p.direction is None or not p.width_nm:
            out.append(p)
            continue
        # note: the second-chance loop below reuses foot/clear construction
        w = float(p.width_nm)
        plen = min(500_000.0, max(3.0 * w, 250_000.0))
        ux, uy = dirs[p.direction]
        z_p = stackup.copper_sheet_z_nm(p.layer_name)
        candidates = sorted((c.name for c in coppers if c.name != p.layer_name),
                            key=lambda n: abs(stackup.copper_sheet_z_nm(n) - z_p))

        own = [poly for net, poly in per_layer.get(p.layer_name, [])
               if net == p.net]

        def on_trace(foot):
            mid = foot.buffer(-0.25 * w)
            return any(poly.contains(mid) for poly in own)

        def return_under(foot):
            # the strip around the footprint may be nibbled by via
            # clearances (marzipan: 98 %); a trace crossing fills ~1/3
            core = foot.buffer(-min(1000.0, w / 10))
            strip = foot.buffer(w, join_style=2)
            return next((name for name in candidates
                         if any(net != p.net and poly.contains(core)
                                and poly.intersection(strip).area
                                >= 0.6 * strip.area
                                for net, poly in per_layer.get(name, []))),
                        None)

        def off_the_pad(foot):
            # a bare track fills a third of the strip a width to each
            # side of the footprint; a pad, a T or a pour fills more
            strip = foot.buffer(w, join_style=2)
            mine = sum(poly.intersection(strip).area for poly in own)
            return mine <= 1.15 * strip.area / 3.0

        def boxes(sx, sy):
            if ux:  # x-directed
                return (shp_box(min(sx, sx + ux * plen), sy - w / 2,
                                max(sx, sx + ux * plen), sy + w / 2),
                        shp_box(min(sx, sx + ux * plen), sy - 1.5 * w,
                                max(sx, sx + ux * plen), sy + 1.5 * w))
            return (shp_box(sx - w / 2, min(sy, sy + uy * plen),
                            sx + w / 2, max(sy, sy + uy * plen)),
                    shp_box(sx - 1.5 * w, min(sy, sy + uy * plen),
                            sx + 1.5 * w, max(sy, sy + uy * plen)))

        def recentred(sx, sy):
            # a track a few degrees off the axis drifts across a slide
            # that follows the axis (bridge3090 NV12 capacitor end: 1 in
            # 12, 0.7 of a width by the time the slide leaves the pad):
            # back onto the middle of the track - where the cut across
            # the copper is a bare track's, and a width away at most
            from shapely.geometry import LineString
            mx, my = sx + ux * plen / 2, sy + uy * plen / 2
            span = 4 * w
            cut = (LineString([(mx, my - span), (mx, my + span)]) if ux
                   else LineString([(mx - span, my), (mx + span, my)]))
            for poly in own:
                piece = poly.intersection(cut)
                for seg in getattr(piece, "geoms", [piece]):
                    if seg.is_empty or seg.length > 2 * w:
                        continue
                    c = seg.centroid
                    d = (c.y - my) if ux else (c.x - mx)
                    if abs(d) <= w and seg.distance(
                            cut.interpolate(0.5, normalized=True)) <= w:
                        return (sx, sy + d) if ux else (sx + d, sy)
            return None

        chosen = on_pad = None
        for k in range(max_slide_widths + 1):
            sx = p.x_nm + ux * k * w
            sy = p.y_nm + uy * k * w
            foot, clear = boxes(sx, sy)
            if not on_trace(foot):
                moved = recentred(sx, sy)
                if moved is None:
                    continue
                sx, sy = moved
                foot, clear = boxes(sx, sy)
            foreign = any(
                poly.intersects(clear)
                for net, poly in per_layer.get(p.layer_name, [])
                if net != p.net)
            if foreign or not on_trace(foot):
                continue
            ref = return_under(foot)
            if ref is None:
                continue
            here = (int(round(sx)), int(round(sy)), ref)
            # the first site clear of the net's own pad, when the slide
            # reaches one: on the pad there is no line to measure on
            # (bridge3090 NV12 pair, ports on 0.5 mm capacitor pads:
            # |S21| 1.11 one way, 0.71 the other). Otherwise the first
            # site, as before.
            if off_the_pad(foot):
                chosen = here
                break
            on_pad = on_pad or here
        chosen = chosen or on_pad
        if chosen is None:
            # No clearance anywhere (CPW-like trace between pour): fall back
            # to any slide position with verified REFERENCE coverage and
            # punch a local relief window in the same-layer foreign copper
            # over the port clear-box (standard port de-embedding move;
            # recorded in the report).
            for k in range(max_slide_widths + 1):
                sx = p.x_nm + ux * k * w
                sy = p.y_nm + uy * k * w
                if ux:
                    foot = shp_box(min(sx, sx + ux * plen), sy - w / 2,
                                   max(sx, sx + ux * plen), sy + w / 2)
                    clear = shp_box(min(sx, sx + ux * plen) - w, sy - 1.5 * w,
                                    max(sx, sx + ux * plen) + w, sy + 1.5 * w)
                else:
                    foot = shp_box(sx - w / 2, min(sy, sy + uy * plen),
                                   sx + w / 2, max(sy, sy + uy * plen))
                    clear = shp_box(sx - 1.5 * w, min(sy, sy + uy * plen) - w,
                                    sx + 1.5 * w, max(sy, sy + uy * plen) + w)
                ref = return_under(foot)
                if ref is None or not on_trace(foot):
                    continue
                relief[(p.layer_name, p.net)].append(clear)
                report.warnings.append(
                    f"{p.net} {p.name}: pour relief punched on "
                    f"{p.layer_name} over the port footprint (CPW-like "
                    f"environment; no clean site within {max_slide_widths}w)")
                chosen = (int(round(sx)), int(round(sy)), ref)
                break
        if chosen is None:
            unsited[p.net].append(p.name)
            out.append(p)
        else:
            out.append(_replace(p, x_nm=chosen[0], y_nm=chosen[1],
                                ref_layer=chosen[2]))

    for net, names in unsited.items():
        # a plane net is its own reference and has a stub end at every
        # pad: one line for it, not one per stub (Jetson GND: 587)
        if len(names) > 4:
            report.warnings.append(
                f"{net}: {len(names)} port sites have no site with "
                f"reference coverage within {max_slide_widths}w slide - "
                "not usable as ports")
            continue
        report.warnings.extend(
            f"{net} {name}: no site with reference coverage within "
            f"{max_slide_widths}w slide - port calibration unreliable"
            for name in names)

    if any(relief.values()):
        from shapely.ops import unary_union

        from .model import CopperLayerGeometry

        new_copper = []
        for c in copper:
            cuts = [b for (lname, net), boxes in relief.items()
                    for b in boxes if lname == c.layer_name and net != c.net]
            if not cuts:
                new_copper.append(c)
                continue
            cutter = unary_union(cuts)
            polys = []
            for poly in c.polygons:
                g = ShpPolygon(poly.outline, poly.holes).difference(cutter)
                polys.extend(_shapely_to_model(g))
            new_copper.append(CopperLayerGeometry(
                layer_name=c.layer_name, polygons=tuple(polys), net=c.net))
        copper = new_copper
    return out, tuple(copper)


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------

def extract_geometry(board, nets: Sequence[str],
                     board_path: Optional[str] = None,
                     with_ports: bool = True) -> tuple[BoardGeometry, ExtractionReport]:
    """Extract the given nets from a connected KiCad board document."""
    report = ExtractionReport()
    stackup = extract_stackup(board, report, board_path=board_path)
    copper = extract_copper(board, nets, stackup, report)
    vias = extract_vias(board, nets, stackup, report)
    bridges = extract_bridges(board, nets, stackup, report)
    ports: list[PortSpec] = []
    if with_ports:
        from dataclasses import replace as _replace

        for net in nets:
            ports.extend(find_net_endpoints(board, net, stackup,
                                            warnings=report.warnings))
        # unique names across nets, all other fields preserved
        ports = [_replace(p, name=f"P{i + 1}") for i, p in enumerate(ports)]
        ports, copper = refine_port_sites(ports, copper, stackup, report)

    geometry = BoardGeometry(
        source=board_path or board.name,
        stackup=stackup,
        copper=copper,
        vias=vias,
        bridges=bridges,
        ports=tuple(ports),
        nets=tuple(nets),
    )
    return geometry, report
