# SPDX-License-Identifier: Apache-2.0
"""Tier-1 GDS reader: round-trip units, layers, vias (no KiCad, no
GPU - unit tier). The spiral fixture here is the same generator the
p24 gate solves."""
import json

import numpy as np
import pytest

gdstk = pytest.importorskip("gdstk")

from pyff.gds_reader import read_gds

UM = 1.0     # gdstk default unit is um in our writer below


def make_spiral_gds(path, turns=4.5, w=6.0, s=4.0, od=200.0):
    """Square spiral on M2 (gds layer 2), underpass exit on M1 (layer
    1), vias on layer 3, ground ring on M1. All dims um."""
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("SPIRAL")
    pitch = w + s
    # spiral as a path spiraling inward
    pts = [(0.0, 0.0)]
    x = y = 0.0
    side = od
    import math
    n_seg = int(math.ceil(turns * 4))
    for i in range(n_seg):
        dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][i % 4]
        run = side - (i // 2) * pitch
        if run <= pitch:
            break
        x += dx * run
        y += dy * run
        pts.append((x, y))
    fp = gdstk.FlexPath(pts, w, layer=2)
    cell.add(fp)
    # center underpass: via at the inner end, M1 strip out to the left
    cx, cy = pts[-1]
    cell.add(gdstk.rectangle((cx - 3, cy - 3), (cx + 3, cy + 3),
                             layer=3))
    cell.add(gdstk.rectangle((cx - od, cy - w / 2), (cx + 3, cy + w / 2),
                             layer=1))
    lib.write_gds(str(path))
    return pts


LAYER_MAP = {
    "stack": [
        {"name": "SUB", "role": "dielectric", "t_um": 50, "eps": 11.9,
         "tand": 0.005},
        {"name": "OX1", "role": "dielectric", "t_um": 4.0, "eps": 3.9},
        {"name": "M1", "role": "copper", "t_um": 1.0, "gds_layer": 1},
        {"name": "OX2", "role": "dielectric", "t_um": 3.0, "eps": 3.9},
        {"name": "M2", "role": "copper", "t_um": 2.0, "gds_layer": 2},
    ],
    "vias": [{"gds_layer": 3, "from": "M1", "to": "M2",
              "drill_um": 2.0, "pad_um": 3.0}],
    "nets": {"1": "SIG", "2": "SIG", "3": "SIG"},
}


def test_round_trip(tmp_path):
    g_path = tmp_path / "spiral.gds"
    make_spiral_gds(g_path)
    geo = read_gds(g_path, LAYER_MAP)
    names = [c.layer_name for c in geo.copper]
    assert set(names) == {"M1", "M2"}
    m2 = next(c for c in geo.copper if c.layer_name == "M2")
    # spiral outline exists and spans ~od in nm
    pts = np.array(m2.polygons[0].outline)
    span_nm = pts[:, 0].max() - pts[:, 0].min()
    assert 150_000 < span_nm < 260_000, span_nm     # ~200 um
    assert len(geo.vias) == 1
    v = geo.vias[0]
    assert v.from_layer == "M1" and v.to_layer == "M2"
    assert v.drill_nm == 2_000 and v.diameter_nm == 3_000
    # stackup sheet ordering: M1 below M2
    z1 = geo.stackup.copper_sheet_z_nm("M1")
    z2 = geo.stackup.copper_sheet_z_nm("M2")
    assert z2 > z1
    # serialization round-trip (schema v5)
    from pyff.model import BoardGeometry
    assert BoardGeometry.from_json(geo.to_json()) == geo


def test_missing_top_cell(tmp_path):
    import gdstk as g
    lib = g.Library()
    lib.write_gds(str(tmp_path / "empty.gds"))
    with pytest.raises(ValueError, match="top-level"):
        read_gds(tmp_path / "empty.gds", LAYER_MAP)
