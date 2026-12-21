# SPDX-License-Identifier: Apache-2.0
"""Geometry model unit tests: validation, z-spans, serialization round-trip,
and golden-file stability (schema v1 must stay readable forever)."""
from pathlib import Path

import pytest

from pyff.model import (
    BoardGeometry,
    CopperLayerGeometry,
    LayerRole,
    Polygon,
    PortSpec,
    Stackup,
    StackupLayer,
    Via,
)

GOLDEN_V1 = Path(__file__).parent.parent / "validation" / "golden" / "geometry_v1.json"
GOLDEN_V2 = Path(__file__).parent.parent / "validation" / "golden" / "geometry_v2.json"
GOLDEN_V3 = Path(__file__).parent.parent / "validation" / "golden" / "geometry_v3.json"
GOLDEN_V4 = Path(__file__).parent.parent / "validation" / "golden" / "geometry_v4.json"
GOLDEN_V5 = Path(__file__).parent.parent / "validation" / "golden" / "geometry_v5.json"
GOLDEN_V6 = Path(__file__).parent.parent / "validation" / "golden" / "geometry_v6.json"


def four_layer_stackup() -> Stackup:
    """A representative 4-layer 1.6 mm stackup (nm units)."""
    return Stackup(
        layers=(
            StackupLayer("F.Mask", LayerRole.SOLDERMASK, 10_000, epsilon_r=3.3),
            StackupLayer("F.Cu", LayerRole.COPPER, 35_000, kicad_layer=3),
            StackupLayer("prepreg 1", LayerRole.DIELECTRIC_PREPREG, 200_000,
                         epsilon_r=4.4, loss_tangent=0.02, material="FR4"),
            StackupLayer("In1.Cu", LayerRole.COPPER, 35_000, kicad_layer=5),
            StackupLayer("core", LayerRole.DIELECTRIC_CORE, 1_065_000,
                         epsilon_r=4.6, loss_tangent=0.02, material="FR4"),
            StackupLayer("In2.Cu", LayerRole.COPPER, 35_000, kicad_layer=7),
            StackupLayer("prepreg 2", LayerRole.DIELECTRIC_PREPREG, 200_000,
                         epsilon_r=4.4, loss_tangent=0.02, material="FR4"),
            StackupLayer("B.Cu", LayerRole.COPPER, 35_000, kicad_layer=34),
            StackupLayer("B.Mask", LayerRole.SOLDERMASK, 10_000, epsilon_r=3.3),
        )
    )


def sample_geometry() -> BoardGeometry:
    stackup = four_layer_stackup()
    trace = Polygon(outline=((0, 0), (10_000_000, 0), (10_000_000, 300_000), (0, 300_000)))
    plane = Polygon(
        outline=((-1_000_000, -1_000_000), (11_000_000, -1_000_000),
                 (11_000_000, 1_300_000), (-1_000_000, 1_300_000)),
        holes=(((4_000_000, 100_000), (4_600_000, 100_000),
                (4_600_000, 500_000), (4_000_000, 500_000)),),
    )
    return BoardGeometry(
        source="synthetic://four-layer-msl",
        stackup=stackup,
        copper=(
            CopperLayerGeometry("F.Cu", (trace,), net="SIG"),
            CopperLayerGeometry("In1.Cu", (plane,), net="GND"),
        ),
        vias=(Via(x_nm=500_000, y_nm=150_000, drill_nm=300_000, diameter_nm=600_000,
                  from_layer="F.Cu", to_layer="In1.Cu", net="GND"),),
        ports=(PortSpec("P1", 0, 150_000, "F.Cu", "SIG"),),
        nets=("SIG", "GND"),
    )


class TestStackup:
    def test_board_thickness(self):
        # 4x35um copper + 200+1065+200 um dielectric = 1605 um; masks excluded
        assert four_layer_stackup().board_thickness_nm() == 1_605_000

    def test_z_spans_stack_in_order(self):
        s = four_layer_stackup()
        assert s.z_span_nm("F.Cu") == (0, 35_000)
        assert s.z_span_nm("prepreg 1") == (35_000, 235_000)
        assert s.z_span_nm("In1.Cu") == (235_000, 270_000)
        assert s.z_span_nm("B.Cu") == (1_570_000, 1_605_000)

    def test_soldermask_above_stack_gets_negative_z(self):
        assert four_layer_stackup().z_span_nm("F.Mask") == (-10_000, 0)

    def test_unknown_layer_raises(self):
        with pytest.raises(KeyError):
            four_layer_stackup().z_span_nm("In9.Cu")

    def test_copper_needs_kicad_layer(self):
        with pytest.raises(ValueError):
            StackupLayer("F.Cu", LayerRole.COPPER, 35_000)

    def test_no_copper_rejected(self):
        with pytest.raises(ValueError):
            Stackup(layers=(StackupLayer("core", LayerRole.DIELECTRIC_CORE, 100_000),))


class TestPrimitives:
    def test_degenerate_polygon_rejected(self):
        with pytest.raises(ValueError):
            Polygon(outline=((0, 0), (1, 1)))

    def test_via_drill_vs_diameter(self):
        with pytest.raises(ValueError):
            Via(0, 0, drill_nm=700_000, diameter_nm=600_000,
                from_layer="F.Cu", to_layer="B.Cu")


class TestSerialization:
    def test_round_trip_identity(self):
        g = sample_geometry()
        assert BoardGeometry.from_json(g.to_json()) == g

    def test_unsupported_version_rejected(self):
        d = sample_geometry().to_dict()
        d["schema_version"] = 999
        with pytest.raises(ValueError, match="schema_version"):
            BoardGeometry.from_dict(d)

    def test_golden_v1_still_reads_via_migration(self):
        """Schema v1 golden file: if this fails, you broke old files. Add a
        migration, never regenerate the golden. (v1 lacks PortSpec.direction/
        width_nm; the reader defaults them.)"""
        g = BoardGeometry.from_json(GOLDEN_V1)
        assert g == sample_geometry()

    def test_golden_v2_still_reads_via_migration(self):
        g = BoardGeometry.from_json(GOLDEN_V2)
        assert g == sample_geometry()

    def test_golden_v3_still_reads_via_migration(self):
        """v3 predates PortSpec.site_kind (defaults to None)."""
        g = BoardGeometry.from_json(GOLDEN_V3.read_text())
        assert g == sample_geometry()

    def test_golden_v4_still_reads_via_migration(self):
        """v4 predates BoardGeometry.bridges (defaults empty)."""
        g = BoardGeometry.from_json(GOLDEN_V4.read_text())
        assert g == sample_geometry()

    def test_golden_v5_still_reads_via_migration(self):
        """v5 predates BoardGeometry.cutout (defaults to None)."""
        g = BoardGeometry.from_json(GOLDEN_V5.read_text())
        assert g == sample_geometry()

    def test_golden_v6_matches_current_writer(self):
        """Writer output for the sample must be byte-identical to the current
        golden (sorted keys make this deterministic)."""
        assert sample_geometry().to_json() + "\n" == GOLDEN_V6.read_text()

    def test_cutout_round_trips(self):
        from dataclasses import replace
        g = replace(sample_geometry(), cutout=(-1, 2, 3_000_000, 4_000_000))
        assert BoardGeometry.from_json(g.to_json()) == g


class TestViaRasterization:
    def test_via_barrel_bridges_sheets(self):
        """P2: a via must paint a continuous PEC column between its two
        copper sheets - cp_exp_pulse read S21=0 at every gauntlet level
        because its single via was absent. Includes the thinner-than-
        mesh case (nearest column still painted)."""
        import numpy as np
        from pyff.ffdtd_driver import grid_tables_from_lines
        from pyff.ffdtd_solver import rasterize_materials

        g = sample_geometry()      # via F.Cu -> In1.Cu at (0.5, 0.15) mm
        lx = list(np.linspace(-1.0, 11.0, 41))
        ly = list(np.linspace(-1.0, 1.3, 13))
        lz = list(np.linspace(-0.3, 1.9, 23))
        t = grid_tables_from_lines(lx, ly, lz)
        mat, eps, kap = rasterize_materials(g, t, lx, ly, lz)
        pec = np.where(np.asarray(eps) < 0)[0][0]
        za = g.stackup.copper_sheet_z_nm("F.Cu") / 1e6
        zb = g.stackup.copper_sheet_z_nm("In1.Cu") / 1e6
        # expected span exactly as the rasterizer maps sheets to planes
        k_a = int(np.argmin(np.abs(np.asarray(lz) - min(za, zb))))
        k_b = int(np.argmin(np.abs(np.asarray(lz) - max(za, zb))))
        for k in range(k_a, k_b + 1):
            assert (mat[:, :, k] == pec).any(), \
                f"via column open at z-plane {k}"
