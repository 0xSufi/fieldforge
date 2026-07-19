# SPDX-License-Identifier: Apache-2.0
"""BoardGeometry -> SimSpec for real-board S-parameter runs.

Ports are gerber2ems-style in-line MSL ports with resistive feed: a short
section of the trace (width x length) excited vertically against the
reference plane through Feed_R. One SimSpec per excited port; N runs
assemble an N-port Touchstone (pyff.touchstone).
"""

from __future__ import annotations

from dataclasses import dataclass

from .mesh import GridBuilder, GridSpec, smooth_mesh_lines
from .model import BoardGeometry, LayerRole
from .simspec import MslPort, SimSpec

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


def ports_from_geometry(geometry: BoardGeometry, ref_layer: str,
                        nets: list[str] | None = None,
                        length_mm: float = 0.5,
                        impedance_ohm: float = 50.0) -> list[BoardPort]:
    """BoardPort list from the extraction's PortSpec sites (schema v2 ports
    carry direction and local width; sites missing either are skipped).
    `nets` restricts port synthesis to signal nets - plane nets like GND have
    scores of stub endpoints that must never become ports."""
    usable = [p for p in geometry.ports
              if p.direction is not None and p.width_nm
              and (nets is None or p.net in nets)]
    return [BoardPort(
        number=i, x_mm=p.x_nm / NM, y_mm=p.y_nm / NM,
        direction=p.direction, layer=p.layer_name, ref_layer=ref_layer,
        width_mm=p.width_nm / NM, length_mm=length_mm,
        impedance_ohm=impedance_ohm)
        for i, p in enumerate(usable, start=1)]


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
) -> SimSpec:
    """One single-excitation SimSpec. Call once per port for full S-params."""
    eps_max = max((l.epsilon_r or 1.0) for l in geometry.stackup.layers
                  if l.role in (LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG))
    lam_min = C0_MM / (fmax_hz * eps_max ** 0.5)
    min_w = min(p.width_mm for p in ports)
    spec = GridSpec(metal_res=min_w / metal_cells_per_w,
                    max_res=lam_min / lambda_cells)
    gb = GridBuilder(spec)

    # copper polygons drive the xy grid (1/3-2/3 at axis-aligned edges)
    n_edges = 0
    xs_all: list[float] = []
    ys_all: list[float] = []
    for c in geometry.copper:
        for poly in c.polygons:
            pts = [(v[0] / NM, v[1] / NM) for v in poly.outline]
            xs_all.extend(p[0] for p in pts)
            ys_all.extend(p[1] for p in pts)
            if n_edges < max_polygon_edges:
                gb.add_polygon(pts)
                n_edges += len(pts)

    # domain bbox + margins
    x0, x1 = min(xs_all) - margin_xy_mm, max(xs_all) + margin_xy_mm
    y0, y1 = min(ys_all) - margin_xy_mm, max(ys_all) + margin_xy_mm
    gb.add_fixed(0, x0, x1)
    gb.add_fixed(1, y0, y1)

    # port edges must be grid-snapped
    for p in ports:
        gb.add_fixed(0, p.x_mm)
        gb.add_fixed(1, p.y_mm - p.width_mm / 2, p.y_mm + p.width_mm / 2)
        if p.direction in ("+x", "-x"):
            gb.add_fixed(0, p.x_mm + (p.length_mm if p.direction == "+x" else -p.length_mm))
        else:
            gb.add_fixed(1, p.y_mm + (p.length_mm if p.direction == "+y" else -p.length_mm))

    # z: every stackup interface fixed; air margins above and below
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

    gx = list(gb.bake_axis(0))
    gy = list(gb.bake_axis(1))
    # z: fine inside the stack, geometrically graded out into the air
    z_res = min(thick / 8.0, spec.max_res)
    stack_lines = smooth_mesh_lines(z_planes, max_res=z_res, ratio=spec.ratio)
    gz = list(smooth_mesh_lines(list(stack_lines) + [z_min, z_max],
                                max_res=spec.max_res, ratio=spec.ratio))

    msl_ports = [_msl_port(p, geometry, excite=(p.number == excite_port))
                 for p in ports]

    return SimSpec(
        name=f"{name}_exc{excite_port}",
        geometry=geometry,
        grid_x=gx, grid_y=gy, grid_z=gz,
        ports=msl_ports,
        fmax_hz=fmax_hz,
        f0_hz=0.55 * fmax_hz,   # DC-free (see canonical.py)
        boundaries=("PML_8",) * 6,
    )
