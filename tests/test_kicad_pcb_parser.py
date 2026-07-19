# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the s-expression stackup fallback parser (no KiCad needed)."""
from pathlib import Path

import pytest

from pyff.kicad_pcb_parser import parse_net_names, parse_sexpr, parse_stackup

DEMO_4L = Path("/usr/share/kicad/demos/kit-dev-coldfire-xilinx_5213/kit-dev-coldfire-xilinx_5213.kicad_pcb")

SYNTHETIC = """(kicad_pcb (version 20241229) (generator "pcbnew")
  (general (thickness 1.6) (legacy_teardrops no))
  (net 0 "") (net 1 "GND") (net 2 "USB_P") (net 3 "USB_N")
  (setup
    (stackup
      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01) (epsilon_r 3.3) (loss_tangent 0))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "prepreg") (thickness 0.2) (material "FR4")
        (epsilon_r 4.4) (loss_tangent 0.02))
      (layer "In1.Cu" (type "copper") (thickness 0.0175))
      (layer "dielectric 2" (type "core") (thickness 1.065) (material "FR4")
        (epsilon_r 4.6) (loss_tangent 0.021))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
)
"""


class TestSexprCore:
    def test_quoted_strings_with_spaces(self):
        root = parse_sexpr('(a "hello world" (b "x(y)z"))')
        assert root == [["a", "hello world", ["b", "x(y)z"]]]

    def test_unbalanced_raises(self):
        with pytest.raises(ValueError):
            parse_sexpr("(a (b)")
        with pytest.raises(ValueError):
            parse_sexpr("(a))")

    def test_numbers_stay_strings_until_typed(self):
        root = parse_sexpr("(thickness 1.6)")
        assert root == [["thickness", "1.6"]]


class TestStackupParsing:
    def test_synthetic_full_roundtrip(self, tmp_path):
        f = tmp_path / "t.kicad_pcb"
        f.write_text(SYNTHETIC)
        s = parse_stackup(f)
        assert s["board_thickness_nm"] == 1_600_000
        assert [d["name"] for d in s["dielectrics"]] == ["dielectric 1", "dielectric 2"]
        d1, d2 = s["dielectrics"]
        assert d1 == {"name": "dielectric 1", "type": "prepreg", "thickness_nm": 200_000,
                      "material": "FR4", "epsilon_r": 4.4, "loss_tangent": 0.02}
        assert d2["thickness_nm"] == 1_065_000
        assert d2["epsilon_r"] == 4.6
        # copper layers present in order with thickness
        coppers = [l for l in s["layers"] if l.get("type") == "copper"]
        assert [c["name"] for c in coppers] == ["F.Cu", "In1.Cu", "B.Cu"]
        assert coppers[1]["thickness_nm"] == 17_500

    def test_net_names(self, tmp_path):
        f = tmp_path / "t.kicad_pcb"
        f.write_text(SYNTHETIC)
        assert parse_net_names(f) == ["", "GND", "USB_P", "USB_N"]

    @pytest.mark.skipif(not DEMO_4L.exists(), reason="kicad-demos not installed")
    def test_real_kicad9_demo_board(self):
        s = parse_stackup(DEMO_4L)
        assert s["board_thickness_nm"] == 1_600_000
        ds = s["dielectrics"]
        assert len(ds) == 3  # 4-layer board: prepreg, core, prepreg
        assert all("epsilon_r" in d for d in ds)
        assert ds[0]["epsilon_r"] == 4.5

    def test_not_a_board_raises(self, tmp_path):
        f = tmp_path / "x.kicad_pcb"
        f.write_text("(kicad_sch (version 1))")
        with pytest.raises(ValueError, match="not a kicad_pcb"):
            parse_stackup(f)

    def test_board_without_stackup_section(self, tmp_path):
        f = tmp_path / "x.kicad_pcb"
        f.write_text('(kicad_pcb (version 20241229) (general (thickness 0.8)))')
        s = parse_stackup(f)
        assert s["board_thickness_nm"] == 800_000
        assert s["dielectrics"] == []
