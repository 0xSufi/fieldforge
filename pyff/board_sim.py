# SPDX-License-Identifier: Apache-2.0
"""BoardGeometry -> SimSpec for real-board S-parameter runs.

Ports are gerber2ems-style in-line MSL ports with resistive feed: a short
section of the trace (width x length) excited vertically against the
reference plane through Feed_R. One SimSpec per excited port; N runs
assemble an N-port Touchstone (pyff.touchstone).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import GridBuilder, GridSpec, smooth_mesh_lines
from .model import BoardGeometry, LayerRole
from .simspec import LumpedPort, MslPort, SimSpec

NM = 1e6
C0_MM = 299_792_458_000.0

_DIRS = {"+x", "-x", "+y", "-y"}


@dataclass(frozen=True)
class BoardPort:
    """An in-line port at a trace end (mm, KiCad board coordinates)."""

    number: int
    x_mm: float
    y_mm: float
    direction: str            # port extends this way INTO the trace
    layer: str                # trace copper layer name
    ref_layer: str            # reference plane copper layer name
    width_mm: float           # trace width
    length_mm: float = 0.5
    impedance_ohm: float = 50.0

    def __post_init__(self):
        if self.direction not in _DIRS:
            raise ValueError(f"direction must be one of {_DIRS}")


def _msl_port(p: BoardPort, geometry: BoardGeometry, excite: bool) -> MslPort:
    z_trace = geometry.stackup.copper_sheet_z_nm(p.layer) / NM
    z_ref = geometry.stackup.copper_sheet_z_nm(p.ref_layer) / NM
    w2 = p.width_mm / 2
    x0, y0 = p.x_mm, p.y_mm
    if p.direction in ("+x", "-x"):
        sign = 1 if p.direction == "+x" else -1
        box_min = (x0, y0 - w2, z_trace)
        box_max = (x0 + sign * p.length_mm, y0 + w2, z_ref)
        prop = "x"
    else:
        sign = 1 if p.direction == "+y" else -1
        box_min = (x0 - w2, y0, z_trace)
        box_max = (x0 + w2, y0 + sign * p.length_mm, z_ref)
        prop = "y"
    return MslPort(number=p.number, box_min=box_min, box_max=box_max,
                   prop_dir=prop, exc_dir="z", excite=excite,
                   feed_r_ohm=p.impedance_ohm)


def ports_from_geometry(geometry: BoardGeometry, ref_layer: str | None = None,
                        nets: list[str] | None = None,
                        length_mm: float = 0.5,
                        impedance_ohm: float = 50.0,
                        max_ports_per_net: int | None = None,
                        joined_nets: list[list[str]] | None = None
                        ) -> list[BoardPort]:
    """BoardPort list from the extraction's PortSpec sites (schema v2 ports
    carry direction and local width; sites missing either are skipped).
    `nets` restricts port synthesis to signal nets - plane nets like GND have
    scores of stub endpoints that must never become ports.

    ref_layer=None (recommended) picks the nearest OTHER copper layer per
    port. Forcing a far reference on a multilayer board makes the vertical
    port column cross intervening planes and short out (found on the
    8-layer Jetson Orin: F.Cu->B.Cu ports measured Z0 ~ 0.4 ohm)."""
    coppers = geometry.stackup.copper_layers()

    def ref_for(layer_name: str) -> str:
        z = geometry.stackup.copper_sheet_z_nm(layer_name)
        others = [c for c in coppers if c.name != layer_name]
        nearest = min(others,
                      key=lambda c: abs(geometry.stackup.copper_sheet_z_nm(c.name) - z)).name
        if ref_layer is None or ref_layer == layer_name:
            return nearest
        return ref_layer

    def plen(width_nm: int) -> float:
        # adaptive in-line port length, matching extract.walk_to_port_site:
        # >=3 trace widths, floor 0.25 mm, cap 0.5 mm
        return min(0.5, max(3.0 * width_nm / NM, 0.25))

    usable = [p for p in geometry.ports
              if p.direction is not None and p.width_nm
              and (nets is None or p.net in nets)]
    # bridged nets are ONE galvanic island: alias them for capping and
    # the overlap guard (P2 item 3)
    alias = {}
    for group in (joined_nets or []):
        key = group[0]
        for n in group:
            alias[n] = key

    def _net(p):
        return alias.get(p.net, p.net)

    # site-kind preference (P2 item 2): when a net has >= 2 walked-clean
    # sites, raw fallbacks ("calibration unreliable") are dropped. Nets
    # with ONLY raw sites keep them - gauntlet data: marzipan/neapolitan
    # are raw-only yet converge with sane S; walk failure alone does not
    # predict port quality.
    for net in {_net(p) for p in usable}:
        clean = [p for p in usable if _net(p) == net
                 and p.site_kind == "trace_end"]
        if len(clean) >= 2:
            usable = [p for p in usable
                      if _net(p) != net or p.site_kind == "trace_end"]
    if max_ports_per_net:
        # branch nets sprout a port per stub endpoint; a 6-port B*A^-1
        # over stub columns is near-singular (gauntlet cp_main_pitch:
        # |S| to 7.3). Keep the through path: the farthest-apart sites.
        kept = []
        for net in {_net(p) for p in usable}:
            sites = [p for p in usable if _net(p) == net]
            while len(sites) > max_ports_per_net:
                # drop the site closest to the centroid of the rest
                def spread(drop):
                    rest = [q for q in sites if q is not drop]
                    return sum((a.x_nm - b.x_nm) ** 2 + (a.y_nm - b.y_nm) ** 2
                               for i, a in enumerate(rest)
                               for b in rest[i + 1:])
                sites.remove(min(sites, key=lambda d: -spread(d)))
            kept.extend(sites)
        usable = [p for p in usable if p in kept]
    # overlap check: two port structures (in-line feed + setback +
    # measurement plane, ~length_mm each) need clear line between them.
    # LNA915 Net-(C1-Pad1): sep 0.94 mm vs 1.0 mm of structures ->
    # non-passive garbage; healthy nets measure >= 3x the structure sum.
    by_net: dict[str, list] = {}
    for p in usable:
        by_net.setdefault(_net(p), []).append(p)
    for net, sites in by_net.items():
        for qa in range(len(sites)):
            for qb in range(qa + 1, len(sites)):
                a, b = sites[qa], sites[qb]
                sep = ((a.x_nm - b.x_nm) ** 2
                       + (a.y_nm - b.y_nm) ** 2) ** 0.5 / NM
                need = 1.25 * (plen(a.width_nm) + plen(b.width_nm))
                if sep < need:
                    raise ValueError(
                        f"net {net}: ports {sep:.2f} mm apart but the "
                        f"port structures need {need:.2f} mm of clear "
                        f"line - net too short to port (bridge the "
                        f"series component or choose a longer net)")
    return [BoardPort(
        number=i, x_mm=p.x_nm / NM, y_mm=p.y_nm / NM,
        direction=p.direction, layer=p.layer_name,
        # a validated reference from site refinement wins over heuristics
        ref_layer=p.ref_layer or ref_for(p.layer_name),
        width_mm=p.width_nm / NM, length_mm=plen(p.width_nm),
        impedance_ohm=impedance_ohm)
        for i, p in enumerate(usable, start=1)]


def require_port_returns(geometry: BoardGeometry, ports: list[BoardPort],
                         nets: list[str]) -> None:
    """Raise ValueError naming every port without a return under it: the
    port is a column from the trace to its reference layer, and where
    that layer is bare, or carries one of the simulated nets, whatever
    the solver returns is not an S-parameter of this board (StickHub
    /U1D+-: S41 = -116 dB, S14 = -57 dB)."""
    from shapely.geometry import Point
    from shapely.geometry import Polygon as ShpPolygon

    bad = []
    for p in ports:
        at = Point(p.x_mm * NM, p.y_mm * NM)
        under = {c.net for c in geometry.copper if c.layer_name == p.ref_layer
                 for q in c.polygons
                 if ShpPolygon(q.outline, q.holes).buffer(0).contains(at)}
        if not under - set(nets):
            what = (f"is the simulated net {', '.join(sorted(under))}"
                    if under else "there is no copper")
            bad.append(f"port {p.number} at ({p.x_mm:.2f}, {p.y_mm:.2f}) mm "
                       f"on {p.layer}: below it on {p.ref_layer} {what}")
    if bad:
        raise ValueError(
            "no return path for " + "; ".join(bad) + ". These ports need a "
            "ground plane under the trace end; ground beside the trace on "
            "its own layer (coplanar) is not supported")


def clip_geometry(geometry: BoardGeometry, nets: list[str],
                  margin_mm: float = 3.0) -> BoardGeometry:
    """Isolated-net cutout (Antmicro-style): clip all copper (esp. plane
    pours) to the signal nets' bounding box + margin. Keeps simulation
    domains tractable - a whole-board GND pour otherwise forces tens of
    Mcells for a centimeter-scale pair."""
    from dataclasses import replace

    from shapely.geometry import Polygon as ShpPolygon
    from shapely.geometry import box

    from .extract import _shapely_to_model

    sig = [v for c in geometry.copper if c.net in nets
           for p in c.polygons for v in p.outline]
    sig += [(p.x_nm, p.y_nm) for p in geometry.ports if p.net in nets]
    if not sig:
        return geometry
    m = margin_mm * NM
    x0 = min(v[0] for v in sig) - m
    x1 = max(v[0] for v in sig) + m
    y0 = min(v[1] for v in sig) - m
    y1 = max(v[1] for v in sig) + m
    window = box(x0, y0, x1, y1)

    clipped = []
    for c in geometry.copper:
        shp = [ShpPolygon(p.outline, p.holes) for p in c.polygons]
        inter = [s.intersection(window) for s in shp]
        polys = tuple(mp for g in inter for mp in _shapely_to_model(g))
        if polys:
            clipped.append(replace(c, polygons=polys))
    vias = tuple(v for v in geometry.vias
                 if x0 <= v.x_nm <= x1 and y0 <= v.y_nm <= y1)
    ports = tuple(p for p in geometry.ports
                  if x0 <= p.x_nm <= x1 and y0 <= p.y_nm <= y1)
    return replace(geometry, copper=tuple(clipped), vias=vias,
                   ports=ports,
                   cutout=tuple(int(round(v)) for v in (x0, y0, x1, y1)))


def _refine_xy(gb: GridBuilder, geometry: BoardGeometry, metal_res: float,
               min_w: float, refine_nets, max_polygon_edges: int):
    """Copper polygons drive the xy grid; returns every outline x and y
    (for the domain bbox). 1/3-2/3 edge refinement applies to the signal
    conductors (refine_nets), while pours/planes only pin their bounding
    lines - refining every jagged pour edge explodes the grid."""
    n_edges = 0
    xs_all: list[float] = []
    ys_all: list[float] = []
    # diagonal thin segments need corridor refinement: on a lambda/N mesh a
    # 45-degree 0.15 mm trace ribbon can cross whole cells without any edge
    # midpoint falling inside it -> the engine silently drops the segment
    # and the trace BREAKS (Jetson CSI0: port drove an isolated island via
    # a ~0.3 pF series gap; PEC-dump connectivity audit, 2026-07-20).
    # Pitch = metal_res (w/6), not just enough to connect: the staircase
    # slows the wave, and by how much depends on the step. A 150 um trace
    # with 5.7 mm of 45 degrees, against the same length run straight:
    # +5.1 ps at w/2, +3.2 at w/3, +1.3 at w/6 (docs/quality-plan.md).
    diag_pitch = metal_res

    def diagonal(xa, ya, xb, yb):
        """Soft lines along a diagonal edge (no-op for axis-aligned)."""
        dx, dy = abs(xb - xa), abs(ya - yb)
        if dx > 4 * metal_res and dy > 4 * metal_res:
            n = max(2, int(max(dx, dy) / diag_pitch))
            for t in range(1, n):
                f = t / n
                gb.add_soft(0, xa + f * (xb - xa))
                gb.add_soft(1, ya + f * (yb - ya))

    sig_boxes = []      # inflated signal-polygon bboxes (proximity gate)
    for c in geometry.copper:
        if refine_nets is None or c.net in refine_nets:
            for poly in c.polygons:
                xs = [v[0] / NM for v in poly.outline]
                ys = [v[1] / NM for v in poly.outline]
                m = 3.0 * min_w
                sig_boxes.append((min(xs) - m, min(ys) - m,
                                  max(xs) + m, max(ys) + m))

    def near_signal(xa, ya, xb, yb):
        lo_x, hi_x = min(xa, xb), max(xa, xb)
        lo_y, hi_y = min(ya, yb), max(ya, yb)
        return any(hi_x >= b[0] and lo_x <= b[2]
                   and hi_y >= b[1] and lo_y <= b[3] for b in sig_boxes)

    for c in geometry.copper:
        refine = refine_nets is None or c.net in refine_nets
        for poly in c.polygons:
            pts = [(v[0] / NM, v[1] / NM) for v in poly.outline]
            xs_all.extend(p[0] for p in pts)
            ys_all.extend(p[1] for p in pts)
            edges = list(zip(pts, pts[1:] + pts[:1]))
            if refine and n_edges < max_polygon_edges:
                gb.add_polygon(pts)
                n_edges += len(pts)
                for (xa, ya), (xb, yb) in edges:
                    diagonal(xa, ya, xb, yb)
            elif not refine:
                # pours only pin bounding lines, so their STAIRCASE can
                # extend a whole coarse cell into the trace clearance and
                # bridge to the signal (StickHub). Soft-refine any pour
                # edge that passes near a signal polygon: axis-aligned
                # edges pin their coordinate; diagonal edges get the
                # corridor treatment.
                for (xa, ya), (xb, yb) in edges:
                    if not near_signal(xa, ya, xb, yb):
                        continue
                    dx, dy = abs(xb - xa), abs(ya - yb)
                    if dx <= 4 * metal_res:
                        gb.add_soft(0, 0.5 * (xa + xb))
                    if dy <= 4 * metal_res:
                        gb.add_soft(1, 0.5 * (ya + yb))
                    diagonal(xa, ya, xb, yb)
    return xs_all, ys_all


def _fix_port_lines(gb: GridBuilder, ports: list[BoardPort]) -> None:
    """The port box of _msl_port on grid lines: feed plane and far end
    always, both edges unless the trace's edges get their 1/3-2/3 lines
    (GridBuilder.add_edge_line). (Until 2026-12 a port along y got its
    centre line, and two lines w apart on the wrong axis, instead.)"""
    for p in ports:
        along, across = (0, 1) if p.direction[1] == "x" else (1, 0)
        at = (p.x_mm, p.y_mm)
        sign = 1 if p.direction[0] == "+" else -1
        gb.add_fixed(along, at[along], at[along] + sign * p.length_mm)
        gb.add_edge_line(across, at[across] - p.width_mm / 2,
                         at[across] + p.width_mm / 2)


MIN_GAP_CELLS = 8   # between a port's trace and its return plane
Z_GRADE = 1.3       # growth of the z cells away from a trace


def _toward(a: float, b: float, c0: float, cmax: float, ratio: float):
    """Lines inside the layer from a to b (either order): cells of c0 at
    a growing by ratio to cmax, stretched to end on b. Returns the lines
    and the size of the cell that touches b."""
    span = abs(b - a)
    cells, c, tot = [], c0, 0.0
    while tot + c < span - 1e-12:
        cells.append(c)
        tot += c
        c = min(c * ratio, cmax)
    if not cells:
        return [], span
    if span - tot > 0.6 * c:
        cells.append(span - tot)
    cells = np.asarray(cells) * span / sum(cells)
    at = a + np.sign(b - a) * np.cumsum(cells)[:-1]
    return [round(float(v), 9) for v in at], float(cells[-1])


def _gap_lines(geometry: BoardGeometry, ports, z_planes, stack_lines,
               cells_per_w: float, ratio: float):
    """Stack z lines with the layers around each port's trace meshed for
    the trace: cells of w / cells_per_w at its sheet, as across it,
    growing to an eighth of its height above the return plane; the same
    on the other side of the trace (a stripline's second plane).
    Returns (lines, floor): floor is 0 when nothing was added.

    The stack is otherwise meshed at an eighth of the BOARD's thickness,
    graded from the copper layers: 44 um cells next to a 0.11 mm trace,
    and 4 of them down to the plane on bridge3090's 0.19 mm layers. Such
    a stripline read 7.7 % low in impedance; 3.4 % with 18 um cells at
    the sheet, the wave speed right both times
    (validation/reports/p47_sheets.json). A trace that already has the
    cells gets no line from this."""
    st = geometry.stackup
    zs = sorted(set(z_planes))
    lines = np.asarray(sorted(stack_lines))
    grade = min(Z_GRADE, ratio)
    made: dict[tuple[float, float], list[float]] = {}
    cmaxes = []
    for p in ports:
        if not getattr(p, "ref_layer", None):
            continue
        z_t = st.copper_sheet_z_nm(p.layer) / NM
        z_r = st.copper_sheet_z_nm(p.ref_layer) / NM
        h = abs(z_t - z_r)
        if h <= 0:
            continue
        cmax = h / MIN_GAP_CELLS
        c0 = min(cmax, p.width_mm / cells_per_w)
        at = int(np.argmin(np.abs(lines - z_t)))
        beside = [lines[at + 1] - lines[at]] if at + 1 < len(lines) else []
        if at > 0:
            beside.append(lines[at] - lines[at - 1])
        between = (lines > min(z_t, z_r) + 1e-9) & (lines < max(z_t, z_r) - 1e-9)
        if int(between.sum()) + 1 >= MIN_GAP_CELLS \
                and max(beside) <= 1.05 * c0:
            continue
        cmaxes.append(cmax)
        q = zs.index(min(zs, key=lambda v: abs(v - z_t)))
        for step in (-1, 1):
            c, n = c0, q
            while 0 <= n + step < len(zs):
                a, b = zs[n], zs[n + step]
                lo, hi = min(a, b), max(a, b)
                # layers that lie mostly within h of the trace
                if min(hi, z_t + h) - max(lo, z_t - h) <= 0.5 * (hi - lo):
                    break
                new, last = _toward(a, b, c, cmax, grade)
                if len(new) > len(made.get((lo, hi), [])) \
                        or (lo, hi) not in made:
                    made[(lo, hi)] = new
                c = min(last * grade, cmax)
                n += step
    if not made:
        return list(stack_lines), 0.0
    keep = [float(v) for v in lines
            if not any(lo + 1e-9 < v < hi - 1e-9 for lo, hi in made)]
    out = sorted(set(keep) | {v for new in made.values() for v in new})
    return out, 0.8 * min(cmaxes)


def _z_lines(gb: GridBuilder, geometry: BoardGeometry, spec: GridSpec,
             air_factor: float, ports=(),
             cells_per_w: float = 6.0) -> list[float]:
    """z: every stackup interface fixed; fine inside the stack,
    geometrically graded out into the air margins above and below."""
    thick = geometry.stackup.board_thickness_nm() / NM
    z_planes: list[float] = []
    for layer in geometry.stackup.layers:
        if layer.role in (LayerRole.COPPER, LayerRole.DIELECTRIC_CORE,
                          LayerRole.DIELECTRIC_PREPREG):
            zt, zb = geometry.stackup.z_span_nm(layer.name)
            z_planes.extend((zt / NM, zb / NM))
    z_min = min(z_planes) - air_factor * thick
    z_max = max(z_planes) + air_factor * thick
    for z in z_planes + [z_min, z_max]:
        gb.add_fixed(2, z)
    z_res = min(thick / 8.0, spec.max_res)
    stack_lines = smooth_mesh_lines(z_planes, max_res=z_res, ratio=spec.ratio)
    # floor: the cells made around a trace are not to be halved again to
    # grade them against a 35 um copper layer next door
    stack_lines, floor = _gap_lines(geometry, ports, z_planes, stack_lines,
                                    cells_per_w, spec.ratio)
    return list(smooth_mesh_lines(list(stack_lines) + [z_min, z_max],
                                  max_res=spec.max_res, ratio=spec.ratio,
                                  floor=floor))


def _sim_ports(geometry: BoardGeometry, ports: list[BoardPort],
               excite_port: int, terminate_only) -> list:
    sim_ports = []
    for p in ports:
        if terminate_only and p.number in terminate_only:
            # degraded site (raw endpoint / CPW relief pocket): the MSL
            # port's own metal-plane rectangle bridges neighboring copper
            # there (StickHub P1/P3 fused P+N+pour - pec_preflight).
            # A plain lumped R across the gap adds NO metal and NO probes:
            # it terminates the line and stays out of the S-matrix.
            z_trace = geometry.stackup.copper_sheet_z_nm(p.layer) / NM
            z_ref = geometry.stackup.copper_sheet_z_nm(p.ref_layer) / NM
            w2 = p.width_mm / 2
            sim_ports.append(LumpedPort(
                number=p.number,
                box_min=(p.x_mm - w2, p.y_mm - w2, z_trace),
                box_max=(p.x_mm + w2, p.y_mm + w2, z_ref),
                exc_dir="z", impedance_ohm=p.impedance_ohm, excite=False))
        else:
            sim_ports.append(_msl_port(p, geometry,
                                       excite=(p.number == excite_port)))
    return sim_ports


def build_board_simspec(
    geometry: BoardGeometry,
    ports: list[BoardPort],
    excite_port: int,
    fmax_hz: float = 20e9,
    name: str = "board",
    margin_xy_mm: float = 3.0,
    air_factor: float = 4.0,
    metal_cells_per_w: float = 6.0,
    lambda_cells: float = 20.0,
    max_polygon_edges: int = 2000,
    refine_nets: list[str] | None = None,
    terminate_only: set[int] | None = None,
    pin_edges: bool = True,
) -> SimSpec:
    """One single-excitation SimSpec. Call once per port for full S-params.
    pin_edges: GridSpec.pin_edges - False for the GPU FDTD."""
    eps_max = max((l.epsilon_r or 1.0) for l in geometry.stackup.layers
                  if l.role in (LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG))
    lam_min = C0_MM / (fmax_hz * eps_max ** 0.5)
    min_w = min(p.width_mm for p in ports)
    spec = GridSpec(metal_res=min_w / metal_cells_per_w,
                    max_res=lam_min / lambda_cells, floor_factor=0.33,
                    pin_edges=pin_edges)
    gb = GridBuilder(spec)

    xs_all, ys_all = _refine_xy(gb, geometry, spec.metal_res, min_w,
                                refine_nets, max_polygon_edges)
    # domain bbox + margins
    x0, x1 = min(xs_all) - margin_xy_mm, max(xs_all) + margin_xy_mm
    y0, y1 = min(ys_all) - margin_xy_mm, max(ys_all) + margin_xy_mm
    gb.add_fixed(0, x0, x1)
    gb.add_fixed(1, y0, y1)
    _fix_port_lines(gb, ports)
    gz = _z_lines(gb, geometry, spec, air_factor, ports,
                  metal_cells_per_w)
    gx = list(gb.bake_axis(0))
    gy = list(gb.bake_axis(1))

    return SimSpec(
        name=f"{name}_exc{excite_port}",
        geometry=geometry,
        grid_x=gx, grid_y=gy, grid_z=gz,
        ports=_sim_ports(geometry, ports, excite_port, terminate_only),
        fmax_hz=fmax_hz,
        f0_hz=0.55 * fmax_hz,   # DC-free (see canonical.py)
        boundaries=("PML_8",) * 6,
    )
