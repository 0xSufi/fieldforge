# SPDX-License-Identifier: Apache-2.0
"""Golden outputs for the refactor-sensitive product path (quality plan,
phase 3): the board bridge (mom.board.board_to_mom_ml), the product CLI
(python -m mom), the FDTD material rasterizer and the board mesh-spec
builder (pyff.board_sim.build_board_simspec). Error paths are banked too:
the message each rejected input produces.

The case list was extended until the goldens execute the targets almost
line for line (measured with coverage: bridge 312 of 320 lines, rasterizer
203/204, mesh spec all, CLI solve all but GPU/plot/corrupt-cache lines).

  python validation/gen_golden_mom.py --bank    # (re)write the goldens
  python validation/gen_golden_mom.py --check   # compare, exit 1 on drift

The banked file (validation/golden/mom_goldens.npz) was generated from
commit 9336ec5 - the tree BEFORE the quality-plan refactors - so the
check proves the split bridge/CLI/rasterizer compute what the monoliths
did.

Re-banked on purpose since: "simspec" (2026-12-17), when the board mesh
got a smallest-cell floor and sparser guide lines (docs/quality-plan.md).
"simspec/board_vertical" again on 2026-12-20: a port along y now has
its own box on the grid; the x-directed board did not change.

Two comparison modes:
  strict   (default for --check; FF_GOLDEN_STRICT=1 in the test)
           masks/meta/reports exact, numeric arrays to 1e-12. This is
           the refactor gate. It holds on the box + environment that
           banked the file: the original code is bitwise reproducible
           run to run there.
  portable (--portable; the test's default) numeric arrays to 1e-8
           (looser for the two iterative cases, see ITERATIVE),
           report floats to 1e-9 abs + 1e-4 rel, everything else exact.
           A different numpy/BLAS build moves S by ~1e-11 and the
           noise-floor report fields (recip ~1e-12) by more than their
           own size, so strict is not a cross-machine property.

tests/test_mom_golden.py runs the comparison in the mom tier.
Everything here is CPU and deterministic (--gpu off, fixed geometry).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

GOLDEN = ROOT / "validation" / "golden" / "mom_goldens.npz"
S_TOL = 1e-12                 # strict: the refactor gate
S_TOL_PORTABLE = 1e-8         # across numpy/BLAS builds
JSON_ATOL, JSON_RTOL = 1e-9, 1e-4
# Portable mode only: two CLI cases end in an ITERATION, so rounding
# picks where they stop. Bounds per case, from 40 runs each with
# rounding-level noise injected (largest deviation seen in brackets):
#   cli_fit       vector fitting; 1e-11 noise on the solved S
#                 [S 3.2e-6, recip 1.9e-6, disagree_db 2.1e-4]
#   cli_spectral  FGMRES to relres < 1e-7; 6e-8 noise on the c64
#                 operator [S 7.8e-5, recip 1.4e-4, 137-254 iterations]
#                 - the error depends on how far below the tolerance it
#                 stops. The sharp portable check of this solver is
#                 test_spectral_converges_to_the_dense_golden.
# "s" is the bound on the S array, the rest are report fields, each
# (abs, rel). Strict mode has no exceptions.
ITERATIVE = {
    "cli/cli_fit/": {"s": 1e-5, "recip": (1e-5, 0.0),
                     "disagree_db": (1e-3, 0.0)},
    "cli/cli_spectral/": {"s": 3e-4, "recip": (5e-4, 0.0),
                          "relres": (1e-7, 0.0), "iters": (0.0, 1.0)},
}


def _iterative(key):
    """Portable bounds of the case a golden key / report path is in."""
    return next((v for k, v in ITERATIVE.items() if key.startswith(k)),
                {})


# report fields that legitimately vary run to run
VOLATILE = ("wall_s", "solve_walls_s")
# Fields ADDED to model meta / report validity after the goldens were
# banked (quality plan phase 4). They did not exist at 9336ec5, so the
# comparison ignores them when they appear only in the current output;
# every field that did exist must still match exactly.
ADDED_SINCE_BANK = ("cells_across_w", "z0_bias_pct_est", "w_min_mm",
                    "raster_w_mm")


# ---------------------------------------------------------------- geometry

def _rect(xa, ya, xb, yb):
    from pyff.model import Polygon
    nm = 1_000_000
    return Polygon(outline=(
        (int(xa * nm), int(ya * nm)), (int(xb * nm), int(ya * nm)),
        (int(xb * nm), int(yb * nm)), (int(xa * nm), int(yb * nm))))


def microstrip_geom(a_mm=16.0, b_mm=8.4, w=(3.6, 4.8), pour_gap=None):
    """B.Cu plane + In1.Cu strip (the tests/test_mom_pours fixture)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Stackup, StackupLayer)
    st = Stackup(layers=(
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    copper = [
        CopperLayerGeometry("In1.Cu", (_rect(0, w[0], a_mm, w[1]),),
                            net="SIG"),
        CopperLayerGeometry("B.Cu", (_rect(0, 0, a_mm, b_mm),),
                            net="GND")]
    if pour_gap is not None:
        copper.append(CopperLayerGeometry(
            "In1.Cu", (_rect(0, 0, a_mm, pour_gap[0]),
                       _rect(0, pour_gap[1], a_mm, b_mm)), net="GND"))
    return BoardGeometry(
        source="synthetic://m34", stackup=st,
        outline=_rect(0, 0, a_mm, b_mm),
        copper=tuple(copper), nets=("SIG", "GND"))


def padstack_geom():
    """The TC1 pad-stack trap (tests/test_mom_cli level_pick fixture)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Stackup, StackupLayer)
    die = [StackupLayer(f"core{i}", LayerRole.DIELECTRIC_CORE,
                        1_000_000, epsilon_r=4.0) for i in (1, 2, 3)]
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 0, kicad_layer=3), die[0],
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1), die[1],
        StackupLayer("In2.Cu", LayerRole.COPPER, 0, kicad_layer=2), die[2],
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    gnd = _rect(0, 0, 30.0, 24.0)
    return BoardGeometry(
        source="synthetic://padstack-trap", stackup=st,
        copper=(
            CopperLayerGeometry("F.Cu", (_rect(6, 11, 24, 13),),
                                net="SIG"),
            CopperLayerGeometry("In1.Cu", (gnd,), net="GND"),
            CopperLayerGeometry("In2.Cu", (_rect(6, 11.5, 7, 12.5),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu", (gnd,), net="GND")),
        nets=("SIG", "GND"))


def fdtd_geom():
    """4-layer line with a holed plane and a via (tests/test_model)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Polygon, PortSpec, Stackup,
                            StackupLayer, Via)
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
        StackupLayer("prepreg 1", LayerRole.DIELECTRIC_PREPREG, 200_000,
                     epsilon_r=4.4, loss_tangent=0.02),
        StackupLayer("In1.Cu", LayerRole.COPPER, 35_000, kicad_layer=1),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, 1_065_000,
                     epsilon_r=4.6, loss_tangent=0.015),
        StackupLayer("In2.Cu", LayerRole.COPPER, 35_000, kicad_layer=2),
        StackupLayer("prepreg 2", LayerRole.DIELECTRIC_PREPREG, 200_000,
                     epsilon_r=4.4, loss_tangent=0.02),
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34)))
    trace = Polygon(outline=((0, 0), (10_000_000, 0),
                             (10_000_000, 300_000), (0, 300_000)))
    plane = Polygon(
        outline=((-1_000_000, -1_000_000), (11_000_000, -1_000_000),
                 (11_000_000, 1_300_000), (-1_000_000, 1_300_000)),
        holes=(((4_000_000, 100_000), (4_600_000, 100_000),
                (4_600_000, 500_000), (4_000_000, 500_000)),))
    return BoardGeometry(
        source="synthetic://four-layer-msl", stackup=st,
        copper=(CopperLayerGeometry("F.Cu", (trace,), net="SIG"),
                CopperLayerGeometry("In1.Cu", (plane,), net="GND")),
        vias=(Via(x_nm=500_000, y_nm=150_000, drill_nm=300_000,
                  diameter_nm=600_000, from_layer="F.Cu",
                  to_layer="In1.Cu", net="GND"),),
        ports=(PortSpec("P1", 0, 150_000, "F.Cu", "SIG"),),
        nets=("SIG", "GND"))


def mirrored_geom(a_mm=16.0, b_mm=8.4):
    """Plane on top, strip on the bottom: the z-mirrored outer-routing
    case (tests/test_mom_pours flip fixture)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Stackup, StackupLayer)
    st = Stackup(layers=(
        StackupLayer("In1.Cu", LayerRole.COPPER, 0, kicad_layer=1),
        StackupLayer("core1", LayerRole.DIELECTRIC_CORE, 1_000_000,
                     epsilon_r=2.2),
        StackupLayer("B.Cu", LayerRole.COPPER, 0, kicad_layer=34)))
    return BoardGeometry(
        source="synthetic://m34-flip", stackup=st,
        outline=_rect(0, 0, a_mm, b_mm),
        copper=(CopperLayerGeometry("In1.Cu", (_rect(0, 0, a_mm, b_mm),),
                                    net="GND"),
                CopperLayerGeometry("B.Cu", (_rect(0, 3.6, a_mm, 4.8),),
                                    net="SIG")),
        nets=("SIG", "GND"))


def pour_metal_geom(ports=True):
    """Coplanar pours + plane, bridged with plane_cover > 1 so NO layer
    qualifies as a reference: every layer becomes modeled metal
    (pour-as-metal mode). With `ports`, pad sites become series-V span
    ports; without, the bridge places auto end feeds. One stitching via
    (span DOF) and one via to a copperless layer (skipped)."""
    from dataclasses import replace

    from pyff.model import PortSpec, Via
    nm = 1_000_000
    g = microstrip_geom(pour_gap=(2.4, 6.0))
    vias = (Via(x_nm=8 * nm, y_nm=int(1.2 * nm), drill_nm=300_000,
                diameter_nm=600_000, from_layer="In1.Cu",
                to_layer="B.Cu", net="GND"),
            Via(x_nm=4 * nm, y_nm=int(7.2 * nm), drill_nm=300_000,
                diameter_nm=600_000, from_layer="F.Cu",
                to_layer="In1.Cu", net="GND"))
    pp = (PortSpec("P1", int(0.6 * nm), int(4.2 * nm), "In1.Cu", "SIG"),
          PortSpec("P2", int(15.4 * nm), int(4.2 * nm), "In1.Cu", "SIG"),
          PortSpec("PX", int(8 * nm), int(4.2 * nm), "F.Cu", "SIG")
          ) if ports else ()
    return replace(g, vias=vias, ports=pp)


def vias_geom():
    """Two routed levels in a reference sandwich with every via kind the
    bridge distinguishes (35 um copper so plane crossings have length):

      span        In1->In2 signal via between modeled levels
      stub        In2->B.Cu leaves the stack, nothing on B.Cu: residual
                  barrel past the floor plane (iport + stub descriptor)
      feed        In2->B.Cu landing on same-net B.Cu copper (iport, no
                  stub: that branch is the feed)
      through     F.Cu->B.Cu, neither end modeled: ties the levels it
                  passes, truncation iport, stub
      stitch      GND F.Cu->In3 through a pour island on In1
      below       GND In3->B.Cu, passes no modeled level (skipped)

    plus signal copper on a reference layer (truncated), pour islands on
    a modeled level (one floating, one stitched, one at the wall), and
    pad sites that are kept / off-net / outside the window / on a cell
    with no signal metal at the port level."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, PortSpec, Stackup, StackupLayer,
                            Via)
    nm = 1_000_000
    cu = 35_000

    def die(name, t_mm):
        return StackupLayer(name, LayerRole.DIELECTRIC_CORE,
                            int(t_mm * nm), epsilon_r=4.0,
                            loss_tangent=0.02)
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, cu, kicad_layer=3),
        die("core1", 0.2),
        StackupLayer("In1.Cu", LayerRole.COPPER, cu, kicad_layer=1),
        die("core2", 0.2),
        StackupLayer("In2.Cu", LayerRole.COPPER, cu, kicad_layer=2),
        die("core3", 0.2),
        StackupLayer("In3.Cu", LayerRole.COPPER, cu, kicad_layer=4),
        die("core4", 0.4),
        StackupLayer("B.Cu", LayerRole.COPPER, cu, kicad_layer=34)))
    full = _rect(0, 0, 12, 8)

    def via(x, y, a, b, net="SIG"):
        return Via(x_nm=int(x * nm), y_nm=int(y * nm), drill_nm=300_000,
                   diameter_nm=600_000, from_layer=a, to_layer=b, net=net)

    def port(name, x, y, layer, net="SIG"):
        return PortSpec(name, int(x * nm), int(y * nm), layer, net)
    return BoardGeometry(
        source="synthetic://golden-vias", stackup=st, outline=full,
        copper=(
            CopperLayerGeometry("F.Cu", (full,), net="GND"),
            CopperLayerGeometry("In1.Cu", (_rect(1, 3.6, 6, 4.4),),
                                net="SIG"),
            CopperLayerGeometry("In1.Cu", (_rect(8, 6, 10, 7.5),
                                           _rect(1, 6, 3, 7.5),
                                           _rect(0, 0.2, 3, 1.2)),
                                net="GND"),
            CopperLayerGeometry("In2.Cu", (_rect(5, 3.6, 11, 4.4),),
                                net="SIG"),
            CopperLayerGeometry("In3.Cu", (full,), net="GND"),
            CopperLayerGeometry("In3.Cu", (_rect(8.7, 3.7, 9.3, 4.3),),
                                net="SIG"),
            CopperLayerGeometry("B.Cu", (_rect(10.2, 3.6, 11, 4.4),),
                                net="SIG")),
        vias=(via(5.3, 4.0, "In1.Cu", "In2.Cu"),
              via(9.0, 4.0, "In2.Cu", "B.Cu"),
              via(10.6, 4.0, "In2.Cu", "B.Cu"),
              via(5.8, 4.0, "F.Cu", "B.Cu"),
              via(2.0, 6.7, "F.Cu", "In3.Cu", net="GND"),
              via(6.0, 1.0, "In3.Cu", "B.Cu", net="GND")),
        ports=(port("P1", 1.2, 4.0, "In1.Cu"),
               port("P2", 7.0, 4.0, "In2.Cu"),
               port("PG", 2.0, 0.7, "In1.Cu", net="GND"),
               port("PO", 20.0, 4.0, "In2.Cu")),
        nets=("SIG", "GND"))


def bridged_fdtd_geom():
    """Two nets joined by a C bridge (plus an R, which the rasterizer
    skips), a pour hugging both, a polygon outside the grid and a via
    thinner than a cell - the rasterizer branches fdtd_geom misses."""
    from dataclasses import replace

    from pyff.model import Bridge, CopperLayerGeometry, Polygon, Via
    g = fdtd_geom()
    a = Polygon(outline=((0, 0), (4_000_000, 0), (4_000_000, 300_000),
                         (0, 300_000)))
    b = Polygon(outline=((5_000_000, 0), (10_000_000, 0),
                         (10_000_000, 300_000), (5_000_000, 300_000)))
    pour = Polygon(outline=((-1_000_000, 500_000), (11_000_000, 500_000),
                            (11_000_000, 1_300_000),
                            (-1_000_000, 1_300_000)))
    far = Polygon(outline=((100_000_000, 0), (101_000_000, 0),
                           (101_000_000, 300_000), (100_000_000, 300_000)))
    copper = (CopperLayerGeometry("F.Cu", (a,), net="A"),
              CopperLayerGeometry("F.Cu", (b,), net="B"),
              CopperLayerGeometry("F.Cu", (pour,), net="GND"),
              CopperLayerGeometry("F.Cu", (far,), net="FAR"),
              g.copper[1])
    bridges = (Bridge("C1", "100pF", "C", 4_000_000, 150_000,
                      5_000_000, 150_000, "F.Cu", "A", "B"),
               Bridge("R1", "50", "R", 2_000_000, 150_000,
                      2_000_000, 900_000, "F.Cu", "A", "GND"))
    vias = g.vias + (Via(x_nm=9_130_000, y_nm=870_000, drill_nm=50_000,
                         diameter_nm=80_000, from_layer="F.Cu",
                         to_layer="In1.Cu", net="GND"),)
    return replace(g, copper=copper, bridges=bridges, vias=vias,
                   nets=("A", "B", "GND", "FAR"))


def simspec_board(vertical=False):
    """Microstrip with end ports, a diagonal jog, a pour near the signal
    and one far from it - drives every grid rule of
    build_board_simspec. `vertical` swaps x and y (y-directed ports)."""
    from pyff.model import (BoardGeometry, CopperLayerGeometry,
                            LayerRole, Polygon, PortSpec, Stackup,
                            StackupLayer)
    nm = 1_000_000

    def poly(*pts):
        if vertical:
            pts = [(y, x) for x, y in pts]
        return Polygon(outline=tuple((int(x * nm), int(y * nm))
                                     for x, y in pts))

    def port(name, x, y, d):
        if vertical:
            x, y, d = y, x, d.replace("x", "y")
        return PortSpec(name, int(x * nm), int(y * nm), "F.Cu", "SIG",
                        direction=d, width_nm=int(w * nm))
    st = Stackup(layers=(
        StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=0),
        StackupLayer("core", LayerRole.DIELECTRIC_CORE, 1_600_000,
                     epsilon_r=4.3, loss_tangent=0.02),
        StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34)))
    w = 3.0
    sig = (poly((0, -1.5), (8, -1.5), (8, 1.5), (0, 1.5)),
           poly((8, -1.5), (14, 4.5), (14, 7.5), (8, 1.5)),
           poly((14, 4.5), (22, 4.5), (22, 7.5), (14, 7.5)))
    pours = (poly((0, 4), (6, 4), (9, 7), (9, 12), (0, 12)),
             poly((0, -20), (22, -20), (22, -15), (0, -15)))
    return BoardGeometry(
        source="synthetic://golden-simspec", stackup=st,
        copper=(CopperLayerGeometry("F.Cu", sig, net="SIG"),
                CopperLayerGeometry("F.Cu", pours, net="GND"),
                CopperLayerGeometry("B.Cu", (poly((-6, -24), (28, -24),
                                                  (28, 16), (-6, 16)),),
                                    net="GND")),
        ports=(port("P1", 0, 0, "+x"), port("P2", 22, 6, "-x")),
        nets=("SIG", "GND"))


# ---------------------------------------------------------------- cases

def bridge_cases():
    """name -> (geometry, board_to_mom_ml kwargs, solve freq or None)."""
    import gen_p38_thick_board as tb
    import gen_p39_diff as gd
    thru = tb.thru_geom(12.0)
    return {
        "thru_pec": (thru, dict(cells_per_w=4), 2e9),
        "thru_lossy": (thru, dict(cells_per_w=4, sigma=5.8e7,
                                  tan_d=0.02), 2e9),
        "thru_thick35": (thru, dict(cells_per_w=4, thickness_um=35.0),
                         2e9),
        "thru_thick_stackup": (thru, dict(cells_per_w=4,
                                          thickness_um="stackup"), None),
        "msl_mask": (microstrip_geom(), dict(dx_mm=0.3), None),
        "msl_pour_mask": (microstrip_geom(pour_gap=(2.4, 6.0)),
                          dict(dx_mm=0.3), None),
        "msl_pour_drop": (microstrip_geom(pour_gap=(2.4, 6.0)),
                          dict(dx_mm=0.3, pour_mode="drop"), None),
        "padstack_deepest": (padstack_geom(), dict(cells_per_w=4), None),
        "padstack_area": (padstack_geom(), dict(cells_per_w=4,
                                                level_pick="area"), 2e9),
        "pair": (gd.coupled_geom(10.0), dict(cells_per_w=4), 2e9),
        "pair_lossy_thick": (gd.coupled_geom(10.0),
                             dict(cells_per_w=4, sigma=5.8e7, tan_d=0.02,
                                  thickness_um="stackup"), 2e9),
        # ---- added before the bridge split: branches the cases above
        # never reach (measured with coverage) ----
        "flip": (mirrored_geom(), dict(dx_mm=0.3), 2e9),
        "pour_metal_ports": (pour_metal_geom(True),
                             dict(dx_mm=0.3, plane_cover=1.01), 2e9),
        "pour_metal_auto": (pour_metal_geom(False),
                            dict(dx_mm=0.3, plane_cover=1.01), None),
        "vias": (vias_geom(), dict(cells_per_w=4), 2e9),
        "vias_lossy": (vias_geom(), dict(cells_per_w=4, sigma=5.8e7,
                                         tan_d=0.02,
                                         antipad_clear_mm=0.4), None),
        "vias_drop": (vias_geom(), dict(cells_per_w=4, pour_mode="drop"),
                      None),
        "coarsened": (thru, dict(cells_per_w=8, dense_cap=400), None),
    }


def bridge_error_cases():
    """name -> (geometry, kwargs): each must raise BridgeError; the
    message is the golden."""
    from dataclasses import replace

    import gen_p38_thick_board as tb
    thru = tb.thru_geom(12.0)
    strip_only = microstrip_geom()
    strip_only = replace(strip_only, copper=strip_only.copper[:1])
    planes = microstrip_geom()
    planes = replace(planes, copper=(
        replace(planes.copper[0], net="GND",
                polygons=(_rect(0, 0, 16.0, 8.4),)),
        planes.copper[1],
        replace(planes.copper[0], polygons=(_rect(4, 3.6, 5, 4.8),))))
    return {
        "no_routed": (planes, dict(dx_mm=0.3)),
        "too_dense": (thru, dict(cells_per_w=4, dense_cap=100)),
        "thick_multilevel": (vias_geom(), dict(cells_per_w=4,
                                               thickness_um=35.0)),
        "thick_too_thick": (thru, dict(cells_per_w=4,
                                       thickness_um=5000.0)),
        "pour_metal_no_facing": (strip_only, dict(dx_mm=0.3)),
    }


def cli_cases():
    """name -> (geometry key, entry name, extra argv)."""
    return {
        "cli_single": ("thru", "tiny", ["--band", "2:2"]),
        "cli_single_pec": ("thru", "tiny", ["--band", "2:2",
                                            "--loss", "off"]),
        "cli_thick": ("thru", "tiny", ["--band", "2:2", "--thick"]),
        "cli_linear": ("thru", "tiny", ["--band", "1:3", "--sweep",
                                        "linear", "--points", "3"]),
        "cli_band": ("thru", "tiny", ["--band", "1:3", "--points", "5",
                                      "--grid", "11"]),
        "cli_materials": ("thru", "tiny", [
            "--band", "2:2", "--debye", "--roughness", "hammerstad:1.0"]),
        "cli_diff": ("pair", "pair", ["--band", "2:2", "--diff",
                                      "SIGP,SIGN"]),
        "cli_area": ("padstack", "trap", ["--band", "2:2",
                                          "--level-pick", "area"]),
        # ---- added before the solve_geometry split ----
        "cli_fit": ("thru", "tiny", ["--band", "1:3", "--points", "12",
                                     "--grid", "11"]),
        "cli_wide": ("thru", "tiny", ["--band", "10:40", "--sweep",
                                      "linear", "--points", "2"]),
        "cli_stub": ("vias", "vias", ["--band", "2:2", "--via-stub",
                                      "on"]),
        "cli_stub_debye": ("vias", "vias", ["--band", "20:20",
                                            "--via-stub", "on",
                                            "--debye"]),
        "cli_stub_off": ("vias", "vias", ["--band", "20:20"]),
        "cli_spectral": ("thru", "tiny", ["--band", "2:2", "--solver",
                                          "spectral"]),
        "cli_cached": ("thru", "tiny", ["--band", "2:2"]),
    }


# cases run twice into the same --out: the second run must hit the bridge
# cache and write the same answer
CLI_REPEAT = ("cli_cached",)


def cli_error_cases():
    """name -> (geometry key, entry name, argv): each must exit with a
    message; the message is the golden."""
    return {
        "rough_needs_loss": ("thru", "tiny", ["--loss", "off",
                                              "--roughness",
                                              "hammerstad:1.0"]),
        "debye_needs_tand": ("thru", "tiny", ["--loss", "5.8e7",
                                              "--debye"]),
        "edge_blocked": ("thru", "tiny", ["--edge"]),
        "diff_arity": ("pair", "pair", ["--diff", "SIGP"]),
        "bridge_error_propagates": ("thru", "tiny", ["--dense-cap",
                                                     "100"]),
    }


# ---------------------------------------------------------------- runners

def _jsonable(o):
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    return o


def _write_cache(path, name, g):
    from pyff.geomcache import save_geometry_cache
    return save_geometry_cache(path.with_suffix(".ffgeo.json"), {name: g})


def run_bridge(out):
    from mom.board import board_to_mom_ml, solve_iports
    for key, (g, kw, f) in bridge_cases().items():
        m = board_to_mom_ml(g, **kw)
        for i, r in enumerate(m.rz.rz):
            out[f"bridge/{key}/mask_{i}"] = np.asarray(r.mask, bool)
        doc = {"n": int(m.rz.n), "ifaces": list(m.rz.ifaces),
               "ports": _jsonable(m.ports), "meta": _jsonable(m.meta)}
        out[f"bridge/{key}/json"] = np.array(
            json.dumps(doc, sort_keys=True))
        if f is not None:
            s, y = solve_iports(m, f)
            out[f"bridge/{key}/s"] = np.asarray(s, complex)
            out[f"bridge/{key}/y"] = np.asarray(y, complex)
    from mom.board import BridgeError
    for key, (g, kw) in bridge_error_cases().items():
        try:
            board_to_mom_ml(g, **kw)
            msg = "NO ERROR"
        except BridgeError as e:
            msg = str(e)
        out[f"bridge_err/{key}/json"] = np.array(json.dumps(msg))


def run_cli(out):
    import gen_p38_thick_board as tb
    import gen_p39_diff as gd
    from mom.cli import main as cli_main
    from mom.touchstone import read_touchstone
    geoms = {"thru": tb.thru_geom(12.0), "pair": gd.coupled_geom(10.0),
             "padstack": padstack_geom(), "vias": vias_geom()}
    for key, (gk, name, extra) in cli_error_cases().items():
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cache = _write_cache(td / "in", name, geoms[gk])
            argv = [str(cache), "--name", name, "--gpu", "off",
                    "--cells-per-w", "4", "--band", "2:2",
                    "--out", str(td / "o")] + extra
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    cli_main(argv)
                msg = "NO ERROR"
            except SystemExit as e:
                msg = f"SystemExit: {e.code}"
            except Exception as e:              # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
        out[f"cli_err/{key}/json"] = np.array(json.dumps(msg))
    for key, (gk, name, extra) in cli_cases().items():
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cache = _write_cache(td / "in", name, geoms[gk])
            argv = [str(cache), "--name", name, "--gpu", "off",
                    "--cells-per-w", "4", "--out", str(td / "o")] + extra
            for _rep in range(2 if key in CLI_REPEAT else 1):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(argv)
                assert rc == 0, key
            if key in CLI_REPEAT:
                assert "bridge cache hit" in buf.getvalue(), key
            rep = json.loads((td / "o" / f"{name}.report.json").read_text())
            for k in VOLATILE:
                rep.pop(k, None)
            n = rep["n_ports"]
            f, s = read_touchstone(td / "o" / rep["touchstone"], n)
            out[f"cli/{key}/f"] = f
            out[f"cli/{key}/s"] = s
            if rep.get("diff"):
                fm, sm = read_touchstone(
                    td / "o" / rep["diff"]["mm_touchstone"], n)
                out[f"cli/{key}/s_mm"] = sm
            out[f"cli/{key}/json"] = np.array(
                json.dumps(rep, sort_keys=True))


def run_raster(out):
    from pyff.canonical import LineSpec, microstrip_spec
    from pyff.ffdtd_driver import grid_tables_from_lines
    from pyff.ffdtd_solver import rasterize_materials
    g = fdtd_geom()
    lx = list(np.linspace(-1.0, 11.0, 41))
    ly = list(np.linspace(-1.0, 1.3, 13))
    lz = list(np.linspace(-0.3, 1.9, 23))
    spec = microstrip_spec(LineSpec(w_mm=2.8, h_mm=1.51, eps_r=4.5,
                                    length_mm=30, fmax_hz=6e9))
    cases = {
        "via_line": (g, lx, ly, lz, None),
        "via_line_lossy": (g, lx, ly, lz, 3e9),
        "bridged": (bridged_fdtd_geom(), lx, ly, lz, 3e9),
        "bridged_coarse": (bridged_fdtd_geom(),
                           list(np.linspace(-1.0, 11.0, 17)),
                           list(np.linspace(-1.0, 1.3, 7)), lz, None),
        "coupon": (spec.geometry, list(spec.grid_x), list(spec.grid_y),
                   list(spec.grid_z), None),
    }
    for key, (geo, x, y, z, f0) in cases.items():
        t = grid_tables_from_lines(x, y, z)
        mat, eps, kap = rasterize_materials(geo, t, x, y, z,
                                            loss_f0_hz=f0)
        out[f"raster/{key}/mat"] = np.asarray(mat)
        out[f"raster/{key}/eps"] = np.asarray(eps, float)
        out[f"raster/{key}/kap"] = np.asarray(kap, float)


def run_simspec(out):
    """build_board_simspec: the whole SimSpec (grid lines, ports,
    excitation) as its own JSON."""
    from pyff.board_sim import build_board_simspec, ports_from_geometry
    board = simspec_board()
    cases = {
        "board_all": (board, dict(fmax_hz=6e9)),
        "board_refined": (board, dict(fmax_hz=6e9, refine_nets=["SIG"])),
        "board_term": (board, dict(fmax_hz=10e9, refine_nets=["SIG"],
                                   terminate_only={2},
                                   metal_cells_per_w=4.0)),
        "board_capped": (board, dict(fmax_hz=6e9, max_polygon_edges=6)),
        "board_vertical": (simspec_board(vertical=True),
                           dict(fmax_hz=6e9, refine_nets=["SIG"])),
    }
    for key, (geo, kw) in cases.items():
        ports = ports_from_geometry(geo)
        for exc in (ports[0].number, ports[-1].number):
            spec = build_board_simspec(geo, ports, excite_port=exc,
                                       name=key, **kw)
            doc = json.loads(spec.to_json())
            doc.pop("geometry")
            out[f"simspec/{key}_exc{exc}/json"] = np.array(
                json.dumps(doc, sort_keys=True))
            for ax in "xyz":
                out[f"simspec/{key}_exc{exc}/grid_{ax}"] = np.asarray(
                    getattr(spec, f"grid_{ax}"), float)


PARTS = ("bridge", "cli", "raster", "simspec")


def compute(parts=PARTS):
    out = {}
    if "bridge" in parts:
        run_bridge(out)
    if "cli" in parts:
        run_cli(out)
    if "raster" in parts:
        run_raster(out)
    if "simspec" in parts:
        run_simspec(out)
    return out


# ---------------------------------------------------------------- compare

def _json_diff(a, b, path="", strict=True):
    if type(a) is not type(b) and not (
            isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return [f"{path}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        d = []
        for k in sorted(set(a) | set(b)):
            if k not in a and k in ADDED_SINCE_BANK:
                continue
            if k not in a or k not in b:
                d.append(f"{path}.{k}: only in "
                         f"{'golden' if k in a else 'current'}")
            else:
                d += _json_diff(a[k], b[k], f"{path}.{k}", strict)
        return d
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} != {len(b)}"]
        d = []
        for i, (x, y) in enumerate(zip(a, b)):
            d += _json_diff(x, y, f"{path}[{i}]", strict)
        return d
    if a == b:
        return []
    if (not strict and isinstance(a, float) and isinstance(b, float)
            and abs(a - b) <= JSON_ATOL + JSON_RTOL * abs(a)):
        return []
    if not strict:
        field = path.rsplit(".", 1)[-1].split("[")[0]
        atol, rtol = _iterative(path).get(field, (0.0, 0.0))
        if (atol or rtol) and abs(a - b) <= atol + rtol * abs(a):
            return []
    return [f"{path}: {a!r} != {b!r}"]


def compare(golden, current, strict=True):
    """-> (problems, stats). See the module docstring for the modes."""
    tol = S_TOL if strict else S_TOL_PORTABLE
    problems, worst, bitwise, n_num = [], 0.0, 0, 0
    for k in sorted(set(golden) | set(current)):
        if k not in golden or k not in current:
            problems.append(f"{k}: only in "
                            f"{'golden' if k in golden else 'current'}")
            continue
        a, b = np.asarray(golden[k]), np.asarray(current[k])
        if k.endswith("/json"):
            for d in _json_diff(json.loads(str(a[()])),
                                json.loads(str(b[()])), k, strict)[:8]:
                problems.append(d)
            continue
        if a.shape != b.shape:
            problems.append(f"{k}: shape {a.shape} != {b.shape}")
            continue
        if a.dtype.kind in "bui":
            if not np.array_equal(a, b):
                problems.append(f"{k}: {int(np.sum(a != b))} cells differ")
            continue
        n_num += 1
        if np.array_equal(a, b):
            bitwise += 1
            continue
        err = float(np.max(np.abs(a - b)))
        worst = max(worst, err)
        lim = tol if strict else _iterative(k).get("s", tol)
        if not err <= lim:
            problems.append(f"{k}: max |d| {err:.3e} > {lim:g}")
    return problems, {"mode": "strict" if strict else "portable",
                      "numeric_arrays": n_num, "bitwise_equal": bitwise,
                      "worst_abs_diff": worst}


def load(path=GOLDEN):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bank", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--file", type=Path, default=GOLDEN)
    ap.add_argument("--part", choices=PARTS, default=None,
                    help="with --bank: replace only this part's entries, "
                         "for a change that is meant to alter it")
    ap.add_argument("--portable", action="store_true",
                    help="cross-machine tolerances instead of strict")
    args = ap.parse_args(argv)
    if args.part and not args.bank:
        ap.error("--part goes with --bank")
    if args.part:
        new = compute(parts=(args.part,))
        groups = {k.split("/")[0] for k in new}
        keep = {k: v for k, v in load(args.file).items()
                if k.split("/")[0] not in groups}
        np.savez_compressed(args.file, **keep, **new)
        print(f"re-banked {args.part}: {len(new)} arrays, kept "
              f"{len(keep)} -> {args.file}")
        return 0
    cur = compute()
    if args.bank:
        args.file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.file, **cur)
        print(f"banked {len(cur)} arrays -> {args.file}")
        return 0
    problems, stats = compare(load(args.file), cur,
                              strict=not args.portable)
    print(json.dumps(stats))
    for p in problems:
        print("DRIFT", p)
    print("GOLDEN MATCH" if not problems else
          f"GOLDEN MISMATCH ({len(problems)})")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
