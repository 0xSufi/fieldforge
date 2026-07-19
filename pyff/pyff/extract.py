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
from typing import Iterable, Optional, Sequence

from shapely.geometry import LineString, Point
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
    for layer_id, layer_name in by_id.items():
        if not pads:
            break
        shapes = board.get_pad_shapes_as_polygons(pads, layer_id)
        for pad, shp in zip(pads, shapes if isinstance(shapes, list) else [shapes]):
            if shp is None:
                continue
            sp = _poly_with_holes_to_shapely(shp)
            if sp is not None:
                n_pads += 1
                add(layer_id, pad.net.name, sp)

    report.counts.update(tracks=n_tracks, zone_polygons=n_zone_polys, pad_shapes=n_pads)

    out = []
    for (layer_name, net), geoms in sorted(buckets.items()):
        merged = unary_union(geoms)
        out.append(CopperLayerGeometry(
            layer_name=layer_name, polygons=_shapely_to_model(merged), net=net))
    return tuple(out)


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

def find_net_endpoints(board, net: str, stackup: Stackup,
                       tol_nm: int = 1000) -> list[PortSpec]:
    """Endpoints touched by exactly one track = natural port locations.

    Each port records the direction INTO its track (axis-snapped) and the
    local track width, so port synthesis downstream is fully automatic.
    """
    by_id = _layer_names_by_id(stackup)
    # x, y, layer_id, (dx, dy) into the track, width
    pts: list[tuple[int, int, int, tuple[float, float], int]] = []
    for t in board.get_tracks():
        if t.net.name != net:
            continue
        s, e = t.start, t.end
        pts.append((s.x, s.y, t.layer, (e.x - s.x, e.y - s.y), t.width))
        pts.append((e.x, e.y, t.layer, (s.x - e.x, s.y - e.y), t.width))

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
        if degree == 0:
            name = by_id.get(lid)
            if name is not None:
                dx, dy = into
                if abs(dx) >= abs(dy):
                    direction = "+x" if dx >= 0 else "-x"
                else:
                    direction = "+y" if dy >= 0 else "-y"
                ports.append(PortSpec(
                    name=f"P{len(ports) + 1}", x_nm=x, y_nm=y,
                    layer_name=name, net=net,
                    direction=direction, width_nm=width))
    return ports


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
    ports: list[PortSpec] = []
    if with_ports:
        for net in nets:
            ports.extend(find_net_endpoints(board, net, stackup))
        # unique names across nets
        ports = [PortSpec(name=f"P{i + 1}", x_nm=p.x_nm, y_nm=p.y_nm,
                          layer_name=p.layer_name, net=p.net) for i, p in enumerate(ports)]

    geometry = BoardGeometry(
        source=board_path or board.name,
        stackup=stackup,
        copper=copper,
        vias=vias,
        ports=tuple(ports),
        nets=tuple(nets),
    )
    return geometry, report
