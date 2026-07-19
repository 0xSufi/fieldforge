# SPDX-License-Identifier: Apache-2.0
"""P0.6 emitter tests (local half): Gmsh mesh + Palace config generation for
the SE coupon geometry. The Palace solve itself needs the lab server."""
import importlib.util
import json
from pathlib import Path

import pytest

needs_gmsh = pytest.mark.skipif(importlib.util.find_spec("gmsh") is None,
                                reason="gmsh not installed")


@pytest.fixture(scope="module")
def coupon_geometry():
    """SE coupon geometry loaded via the s-expr path (no KiCad needed) if a
    cached extraction exists, else built synthetically to match the coupon."""
    from pyff.canonical import LineSpec, microstrip_spec

    spec = microstrip_spec(LineSpec(w_mm=2.8, h_mm=1.51, eps_r=4.5,
                                    length_mm=30, fmax_hz=6e9))
    return spec.geometry


@needs_gmsh
class TestPalaceEmit:
    @pytest.fixture(scope="class")
    def emitted(self, coupon_geometry, tmp_path_factory):
        from pyff.board_sim import BoardPort
        from pyff.emit_palace import emit

        ports = [
            BoardPort(number=1, x_mm=-15.0, y_mm=0.0, direction="+x",
                      layer="F.Cu", ref_layer="B.Cu", width_mm=2.8),
            BoardPort(number=2, x_mm=15.0, y_mm=0.0, direction="-x",
                      layer="F.Cu", ref_layer="B.Cu", width_mm=2.8),
        ]
        out = tmp_path_factory.mktemp("palace")
        return emit(coupon_geometry, ports, out, name="msl_gate",
                    fmax_hz=6e9, mesh_scale=2.0)

    def test_files_written(self, emitted):
        assert emitted.msh_path.exists() and emitted.msh_path.stat().st_size > 10_000
        assert emitted.config_path.exists()

    def test_mesh_has_volume_elements(self, emitted):
        assert emitted.stats["tets"] > 1000

    def test_groups_complete(self, emitted):
        g = emitted.physical_groups
        assert g["dielectrics"], "no dielectric groups"
        assert g["sibc"] is not None
        assert set(g["ports"]) == {1, 2}
        assert emitted.stats["sibc_surfaces"] >= 2  # strip + ground minimum

    def test_palace_config_schema(self, emitted):
        cfg = json.loads(emitted.config_path.read_text())
        assert cfg["Problem"]["Type"] == "Driven"
        assert cfg["Model"]["Mesh"] == emitted.msh_path.name
        ports = cfg["Boundaries"]["LumpedPort"]
        assert len(ports) == 2
        assert ports[0]["Excitation"] is True
        assert cfg["Boundaries"]["Conductivity"][0]["Thickness"] == 35e-6
        mats = cfg["Domains"]["Materials"]
        assert any(m.get("Permittivity") == 4.5 for m in mats)

    def test_mesh_loads_back_with_all_groups(self, emitted):
        import gmsh

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(emitted.msh_path))
        names = {gmsh.model.getPhysicalName(dim, tag)
                 for dim, tag in gmsh.model.getPhysicalGroups()}
        gmsh.finalize()
        assert "copper_sibc" in names
        assert "absorbing" in names
        assert "air" in names
        assert {"port_1", "port_2"} <= names
