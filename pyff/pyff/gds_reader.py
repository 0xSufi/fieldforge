# SPDX-License-Identifier: Apache-2.0
"""GDS -> BoardGeometry (Tier-1 expansion: chip-land geometry through
the existing engine, zero solver changes).

A GDS file carries polygons on (layer, datatype) pairs and nothing
else - the vertical stackup is supplied by a LAYER MAP (JSON):

{
  "units_per_nm": 1.0,            # optional scale override
  "stack": [                       # bottom-up physical stack
    {"name": "SUB",  "role": "dielectric", "t_um": 50,  "eps": 11.9,
     "tand": 0.005},
    {"name": "OX",   "role": "dielectric", "t_um": 4.0, "eps": 3.9},
    {"name": "M1",   "role": "copper", "t_um": 1.0, "gds_layer": 1},
    {"name": "OX2",  "role": "dielectric", "t_um": 3.0, "eps": 3.9},
    {"name": "M2",   "role": "copper", "t_um": 2.0, "gds_layer": 2}
  ],
  "vias": [{"gds_layer": 3, "from": "M1", "to": "M2",
            "drill_um": 2.0, "pad_um": 3.0}],
  "nets": {"1": "SIG", "2": "SIG"}   # gds_layer -> net name (v0)
}

Copper polygons on a mapped gds_layer paint onto that metal's sheet;
via-layer polygons become Via records at their centroids. Everything
downstream (rasterizer with supersampled thin features, ports, the
convergence ladder, SIBC/Debye) is the SAME code path real PCBs use.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import (BoardGeometry, CopperLayerGeometry, LayerRole,
                    Polygon, Stackup, StackupLayer, Via)

NM = 1_000_000       # nm per mm
UM_NM = 1_000        # nm per um


def _stackup_from_map(m: dict) -> Stackup:
    layers = []
    synth_id = 100                      # synthetic ids: GDS has none
    for e in m["stack"]:
        t_nm = int(round(e["t_um"] * UM_NM))
        if e["role"] == "copper":
            layers.append(StackupLayer(e["name"], LayerRole.COPPER,
                                       t_nm, kicad_layer=synth_id))
            synth_id += 1
        else:
            layers.append(StackupLayer(
                e["name"],
                LayerRole.DIELECTRIC_CORE, t_nm,
                epsilon_r=float(e.get("eps", 1.0)),
                loss_tangent=float(e["tand"]) if e.get("tand") else None))
    # engine z increases through the list; GDS maps are written
    # bottom-up, which matches the Stackup convention used everywhere
    return Stackup(layers=tuple(layers))


def read_gds(gds_path, layer_map) -> BoardGeometry:
    """Read `gds_path` (top cell, flattened) with `layer_map` (path or
    dict) into a BoardGeometry in mm/nm units."""
    import gdstk

    m = layer_map if isinstance(layer_map, dict) else json.loads(
        Path(layer_map).read_text())
    lib = gdstk.read_gds(str(gds_path))
    tops = lib.top_level()
    if not tops:
        raise ValueError(f"{gds_path}: no top-level cell")
    cell = tops[0].flatten()
    unit_nm = lib.unit / 1e-9 * m.get("units_per_nm", 1.0)

    stack = _stackup_from_map(m)
    by_layer: dict[int, list] = {}
    for poly in cell.polygons:
        by_layer.setdefault(poly.layer, []).append(poly)

    metal_by_gds = {e["gds_layer"]: e["name"] for e in m["stack"]
                    if e["role"] == "copper" and "gds_layer" in e}
    nets = m.get("nets", {})
    copper = []
    for gl, name in metal_by_gds.items():
        polys = []
        for p in by_layer.get(gl, []):
            pts = tuple((int(round(x * unit_nm)), int(round(y * unit_nm)))
                        for x, y in p.points)
            polys.append(Polygon(outline=pts))
        if polys:
            copper.append(CopperLayerGeometry(
                name, tuple(polys), net=nets.get(str(gl), "SIG")))

    vias = []
    for v in m.get("vias", []):
        for p in by_layer.get(v["gds_layer"], []):
            c = np.mean(np.asarray(p.points), axis=0)
            vias.append(Via(
                x_nm=int(round(c[0] * unit_nm)),
                y_nm=int(round(c[1] * unit_nm)),
                drill_nm=int(round(v["drill_um"] * UM_NM)),
                diameter_nm=int(round(v["pad_um"] * UM_NM)),
                from_layer=v["from"], to_layer=v["to"],
                net=nets.get(str(v["gds_layer"]), "SIG")))

    all_nets = sorted({c.net for c in copper})
    return BoardGeometry(source=str(gds_path), stackup=stack,
                         copper=tuple(copper), vias=tuple(vias),
                         nets=tuple(all_nets))
