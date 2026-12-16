# SPDX-License-Identifier: Apache-2.0
"""Canonical validation structures (V0 gates): microstrip and stripline.

Builders return a complete SimSpec whose Z0 is known analytically
(pyff.analytic). These are the structures every solver backend must
reproduce within tolerance before any real-board result is trusted
(ROADMAP §2: gate for every solver change).

Conventions (match pyff.model): z=0 at top copper top surface, +z into the
board. Copper is modeled as zero-thickness sheets at the copper-dielectric
interface, so the analytic h is preserved exactly. Lines run along +x and
extend into the PML at both x ends; port 1 (excited) sits near x-min with
its measurement plane shifted into the line.
"""

from __future__ import annotations

from dataclasses import dataclass

from .mesh import GridBuilder, GridSpec
from .model import (
    BoardGeometry,
    CopperLayerGeometry,
    LayerRole,
    Polygon,
    Stackup,
    StackupLayer,
)
from .simspec import MslPort, SimSpec

NM = 1_000_000  # nm per mm
C0_MM = 299_792_458_000.0  # mm/s


@dataclass
class LineSpec:
    """Parameters for a canonical transmission-line study (mm units)."""

    w_mm: float                 # strip width
    h_mm: float                 # dielectric height (per side for stripline)
    eps_r: float
    length_mm: float = 40.0
    fmax_hz: float = 6e9
    metal_cells_per_w: float = 6.0   # edge resolution = w / this
    lambda_cells: float = 20.0       # background resolution = lambda_min / this


def _grid_for_line(spec: LineSpec, y_half: float, z_top_air: float,
                   z_bot: float, z_fixed: list[float],
                   strip_half: float) -> tuple[list[float], list[float], list[float]]:
    """Bake x/y/z grids for a strip running the full x extent."""
    lam_min = C0_MM / (spec.fmax_hz * spec.eps_r ** 0.5)
    metal_res = spec.w_mm / spec.metal_cells_per_w
    gspec = GridSpec(metal_res=metal_res, max_res=lam_min / spec.lambda_cells)

    gb = GridBuilder(gspec)
    L = spec.length_mm
    # strip polygon in x-y (full length; y centered on 0)
    gb.add_polygon([(-L / 2, -strip_half), (L / 2, -strip_half),
                    (L / 2, strip_half), (-L / 2, strip_half)])
    gb.add_fixed(1, -y_half, y_half)
    gb.add_fixed(0, -L / 2, L / 2)
    # x needs no metal-edge refinement (line is uniform): drop x edges
    gb.edges[0].clear()

    # z axis: dielectric interfaces fixed + fine lines near the strip plane
    for z in z_fixed:
        gb.add_fixed(2, z)
    gb.add_fixed(2, z_top_air, z_bot)
    # refine vertically around every conductor plane: h/N cells
    z_res = min(spec.h_mm / 8.0, gspec.max_res)
    x, y, z = (
        gb.bake_axis(0),
        gb.bake_axis(1),
        list(gb.bake_axis(2)),
    )
    from .mesh import smooth_mesh_lines

    z = smooth_mesh_lines(z, max_res=z_res, ratio=gspec.ratio)
    # cap x at lambda/N but no finer (uniform line): keep as baked
    return list(x), list(y), list(z)


def microstrip_spec(spec: LineSpec, name: str = "microstrip") -> SimSpec:
    """Microstrip over ground: strip sheet at z=h above the plane.

    Stackup (top-down): F.Cu foil, dielectric h, B.Cu ground. Sheets at the
    interfaces: strip at z_strip, ground at z_gnd = z_strip + h.
    """
    t_cu = 0.035
    stackup = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=3),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, int(spec.h_mm * NM),
                     epsilon_r=spec.eps_r, loss_tangent=0.0, material="gate"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=34),
    ))
    z_strip = t_cu                      # bottom of F.Cu = top of dielectric
    z_gnd = t_cu + spec.h_mm            # top of B.Cu = bottom of dielectric

    L, w = spec.length_mm, spec.w_mm
    y_half = max(6 * spec.h_mm, 5 * w)
    air = 4 * spec.h_mm

    strip = Polygon(outline=(
        (int(-L / 2 * NM), int(-w / 2 * NM)), (int(L / 2 * NM), int(-w / 2 * NM)),
        (int(L / 2 * NM), int(w / 2 * NM)), (int(-L / 2 * NM), int(w / 2 * NM))))
    gnd = Polygon(outline=(
        (int(-L / 2 * NM), int(-y_half * NM)), (int(L / 2 * NM), int(-y_half * NM)),
        (int(L / 2 * NM), int(y_half * NM)), (int(-L / 2 * NM), int(y_half * NM))))

    geometry = BoardGeometry(
        source=f"canonical://microstrip/w{w}_h{spec.h_mm}_er{spec.eps_r}",
        stackup=stackup,
        copper=(
            CopperLayerGeometry("F.Cu", (strip,), net="SIG"),
            CopperLayerGeometry("B.Cu", (gnd,), net="GND"),
        ),
        nets=("SIG", "GND"),
    )

    gx, gy, gz = _grid_for_line(
        spec, y_half, z_top_air=z_strip - air, z_bot=z_gnd,
        z_fixed=[z_strip, z_gnd], strip_half=w / 2)

    # MSL port spanning the feed half-line (openEMS tutorial pattern):
    # excitation plane (FeedShift) sits just past the 8-cell x-min PML,
    # measurement plane at L/3 - far from both launch and PML.
    dx = gx[1] - gx[0]
    port = MslPort(
        number=1,
        box_min=(-L / 2, -w / 2, z_strip),
        box_max=(0.0, w / 2, z_gnd),
        prop_dir="x", exc_dir="z", excite=True,
        feed_shift_mm=10 * dx,
        meas_shift_mm=L / 3,
    )

    return SimSpec(
        name=name, geometry=geometry,
        grid_x=gx, grid_y=gy, grid_z=gz,
        ports=[port], fmax_hz=spec.fmax_hz,
        # DC-free excitation: a Gaussian containing DC statically charges the
        # line (nothing discharges it) and the energy end-criteria never fires
        f0_hz=0.55 * spec.fmax_hz,
        # x ends absorb the travelling wave; PEC floor under ground plane
        boundaries=("PML_8", "PML_8", "PML_8", "PML_8", "PML_8", "PEC"),
    )


def stripline_spec(spec: LineSpec, name: str = "stripline") -> SimSpec:
    """Symmetric stripline: strip centered between two planes, spacing b = 2h.

    h_mm is interpreted as the strip-to-plane distance per side, so the
    analytic reference is stripline_z0(w / (2*h), eps_r).
    """
    t_cu = 0.035
    b = 2 * spec.h_mm
    stackup = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=3),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, int(spec.h_mm * NM),
                     epsilon_r=spec.eps_r, loss_tangent=0.0, material="gate"),
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=5),
        StackupLayer("core2", LayerRole.DIELECTRIC_CORE, int(spec.h_mm * NM),
                     epsilon_r=spec.eps_r, loss_tangent=0.0, material="gate"),
        StackupLayer("B.Cu", LayerRole.COPPER, int(t_cu * NM), kicad_layer=34),
    ))
    z_top = t_cu                # top plane sheet (bottom of F.Cu)
    z_strip = t_cu + spec.h_mm  # strip sheet (zero-thickness In1.Cu)
    z_bot = t_cu + b            # bottom plane sheet

    L, w = spec.length_mm, spec.w_mm
    y_half = max(6 * b, 5 * w)

    strip = Polygon(outline=(
        (int(-L / 2 * NM), int(-w / 2 * NM)), (int(L / 2 * NM), int(-w / 2 * NM)),
        (int(L / 2 * NM), int(w / 2 * NM)), (int(-L / 2 * NM), int(w / 2 * NM))))
    plane = Polygon(outline=(
        (int(-L / 2 * NM), int(-y_half * NM)), (int(L / 2 * NM), int(-y_half * NM)),
        (int(L / 2 * NM), int(y_half * NM)), (int(-L / 2 * NM), int(y_half * NM))))

    geometry = BoardGeometry(
        source=f"canonical://stripline/w{w}_b{b}_er{spec.eps_r}",
        stackup=stackup,
        copper=(
            CopperLayerGeometry("F.Cu", (plane,), net="GND"),
            CopperLayerGeometry("In1.Cu", (strip,), net="SIG"),
            CopperLayerGeometry("B.Cu", (plane,), net="GND"),
        ),
        nets=("SIG", "GND"),
    )

    gx, gy, gz = _grid_for_line(
        spec, y_half, z_top_air=z_top, z_bot=z_bot,
        z_fixed=[z_top, z_strip, z_bot], strip_half=w / 2)

    dx = gx[1] - gx[0]
    port = MslPort(
        number=1,
        box_min=(-L / 2, -w / 2, z_strip),
        box_max=(0.0, w / 2, z_bot),   # excite strip->bottom plane
        prop_dir="x", exc_dir="z", excite=True,
        feed_shift_mm=10 * dx,
        meas_shift_mm=L / 3,
    )

    return SimSpec(
        name=name, geometry=geometry,
        grid_x=gx, grid_y=gy, grid_z=gz,
        ports=[port], fmax_hz=spec.fmax_hz,
        f0_hz=0.55 * spec.fmax_hz,  # DC-free (see microstrip_spec)
        # y walls absorb the parallel-plate mode the one-sided launch spills
        # (PMC there makes a lossless cavity and the run never converges);
        # PEC caps top/bottom coincide with the ground planes.
        boundaries=("PML_8", "PML_8", "PML_8", "PML_8", "PEC", "PEC"),
    )
