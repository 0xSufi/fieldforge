# SPDX-License-Identifier: Apache-2.0
"""Palace/Gmsh emitter v0 (ROADMAP P0 deliverable 2, second backend).

BoardGeometry -> Gmsh model via prism extrusion of the layered 2D geometry:
- dielectric layers become extruded volumes (physical groups per layer),
- copper stays zero-thickness: polygon surfaces at interface z, tagged as
  SIBC (surface impedance) boundaries for Palace,
- lumped ports become small rectangular surfaces bridging trace -> reference
  plane at the port site,
- an air box surrounds the board; its outer boundary absorbs.

Output: <name>.msh (Gmsh 4.1 format) + <name>_palace.json config. The
Palace solve itself runs on the lab server (driven terminal simulation,
S-parameters); this module is import-safe without gmsh installed - the
dependency loads lazily inside emit().

Gmsh is GPL-2+; we import its Python API in-process only in this module.
Per docs/licenses.md the Apache core must not hard-depend on it: emit()
is invoked explicitly by validation scripts / the plugin, never at import.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .board_sim import BoardPort
from .model import BoardGeometry, LayerRole

NM = 1e6  # nm per mm


@dataclass
class PalaceEmitResult:
    msh_path: Path
    config_path: Path
    physical_groups: dict
    stats: dict


def _poly_to_surface(gmsh, poly, z_mm: float, lc: float) -> int:
    """One model polygon (with holes) -> gmsh plane surface at z."""
    occ = gmsh.model.occ

    def loop(ring):
        pts = [occ.addPoint(x / NM, y / NM, z_mm, lc) for x, y in ring]
        lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)])
                 for i in range(len(pts))]
        return occ.addCurveLoop(lines)

    outer = loop(poly.outline)
    holes = [loop(h) for h in poly.holes]
    return occ.addPlaneSurface([outer] + holes)


def emit(geometry: BoardGeometry, ports: Sequence[BoardPort], out_dir: Path,
         name: str = "board", fmax_hz: float = 20e9,
         air_factor: float = 3.0, mesh_scale: float = 1.0,
         absorbing: bool = False) -> PalaceEmitResult:
    """absorbing=False (default) closes the outer boundary as a PEC shield:
    Palace's first-order ABC a few mm from the board is strongly reflective
    for wavelengths >> the margin (everything below ~10 GHz here), whereas a
    shielded box only adds narrow, identifiable cavity resonances."""
    """Build the Gmsh model + Palace config for `geometry`."""
    import gmsh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xs = [v[0] / NM for c in geometry.copper for p in c.polygons for v in p.outline]
    ys = [v[1] / NM for c in geometry.copper for p in c.polygons for v in p.outline]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    thick = geometry.stackup.board_thickness_nm() / NM
    margin = air_factor * thick

    lam_min_mm = 299_792_458_000.0 / (fmax_hz * max(
        (l.epsilon_r or 1.0) for l in geometry.stackup.layers
        if l.role in (LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG)) ** 0.5)
    lc_metal = mesh_scale * min(p.width_mm for p in ports) / 2.0
    lc_bulk = mesh_scale * lam_min_mm / 10.0

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(name)
    occ = gmsh.model.occ

    groups: dict = {"dielectrics": {}, "sibc": [], "ports": {}, "air": None,
                    "absorbing": None}
    stats: dict = {}

    # --- dielectric slabs (one box per layer, prism extrusion of the bbox)
    diel_tags = []
    for layer in geometry.stackup.layers:
        if layer.role in (LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG) \
                and layer.thickness_nm > 0:
            zt, zb = (v / NM for v in geometry.stackup.z_span_nm(layer.name))
            tag = occ.addBox(x0, y0, zt, x1 - x0, y1 - y0, zb - zt)
            diel_tags.append((tag, layer))

    # --- air box surrounding everything
    z_top = min(v / NM for l in geometry.stackup.copper_layers()
                for v in geometry.stackup.z_span_nm(l.name))
    z_bot = max(v / NM for l in geometry.stackup.copper_layers()
                for v in geometry.stackup.z_span_nm(l.name))
    air_tag = occ.addBox(x0 - margin, y0 - margin, z_top - margin,
                         (x1 - x0) + 2 * margin, (y1 - y0) + 2 * margin,
                         (z_bot - z_top) + 2 * margin)

    # air = box minus dielectric slabs (fragment keeps shared faces conformal)
    out, _ = occ.fragment([(3, air_tag)], [(3, t) for t, _ in diel_tags])

    # --- copper sheets as surfaces embedded at interfaces
    copper_surfaces = []
    for c in geometry.copper:
        z_sheet = geometry.stackup.copper_sheet_z_nm(c.layer_name) / NM
        for poly in c.polygons:
            s = _poly_to_surface(gmsh, poly, z_sheet, lc_metal)
            copper_surfaces.append(s)

    # --- port surfaces: vertical rectangles trace->reference at port site.
    # Tags recorded here are PRE-fragment; they are re-matched by centroid
    # after fragmentation (fragment renumbers everything - referencing the
    # old tags silently attaches the port BC to arbitrary surfaces).
    port_surfaces = {}
    port_centroid_expect = {}
    for p in ports:
        z_a = geometry.stackup.copper_sheet_z_nm(p.layer) / NM
        z_b = geometry.stackup.copper_sheet_z_nm(p.ref_layer) / NM
        w2 = p.width_mm / 2
        if p.direction in ("+x", "-x"):
            pts = [(p.x_mm, p.y_mm - w2), (p.x_mm, p.y_mm + w2)]
        else:
            pts = [(p.x_mm - w2, p.y_mm), (p.x_mm + w2, p.y_mm)]
        a = occ.addPoint(*pts[0], z_a, lc_metal)
        b = occ.addPoint(*pts[1], z_a, lc_metal)
        c2 = occ.addPoint(*pts[1], z_b, lc_metal)
        d = occ.addPoint(*pts[0], z_b, lc_metal)
        lines = [occ.addLine(a, b), occ.addLine(b, c2),
                 occ.addLine(c2, d), occ.addLine(d, a)]
        s = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        port_surfaces[p.number] = s
        port_centroid_expect[p.number] = (
            (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2,
            (z_a + z_b) / 2)

    # make everything conformal
    vol_dimtags = gmsh.model.occ.getEntities(3)
    surf_dimtags = [(2, s) for s in copper_surfaces + list(port_surfaces.values())]
    occ.fragment(vol_dimtags, surf_dimtags)
    occ.synchronize()

    # --- physical groups
    # volumes: a dielectric slab keeps its exact bbox through fragmentation;
    # anything with a larger bbox is air (centroids are ambiguous - the air
    # box's centroid can sit inside a slab's z-range)
    tol = 1e-6
    for dim, tag in gmsh.model.getEntities(3):
        bx0, by0, bz0, bx1, by1, bz1 = gmsh.model.getBoundingBox(dim, tag)
        assigned = False
        for _btag, layer in diel_tags:
            zt, zb = (v / NM for v in geometry.stackup.z_span_nm(layer.name))
            if (abs(bx0 - x0) < tol and abs(bx1 - x1) < tol
                    and abs(by0 - y0) < tol and abs(by1 - y1) < tol
                    and abs(bz0 - min(zt, zb)) < tol
                    and abs(bz1 - max(zt, zb)) < tol):
                groups["dielectrics"].setdefault(layer.name, []).append(tag)
                assigned = True
                break
        if not assigned:
            groups.setdefault("_air_tags", []).append(tag)

    pg = {}
    idx = 1
    for lname, tags in groups["dielectrics"].items():
        pg[lname] = gmsh.model.addPhysicalGroup(3, tags, idx)
        gmsh.model.setPhysicalName(3, pg[lname], f"diel_{lname}".replace(" ", "_"))
        idx += 1
    air_pg = gmsh.model.addPhysicalGroup(3, groups.get("_air_tags", []), idx)
    gmsh.model.setPhysicalName(3, air_pg, "air")
    idx += 1

    # re-match port surfaces post-fragment by centroid
    for n, expect in port_centroid_expect.items():
        best, best_d = None, 1e9
        for dim, tag in gmsh.model.getEntities(2):
            cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
            d2 = ((cx - expect[0]) ** 2 + (cy - expect[1]) ** 2
                  + (cz - expect[2]) ** 2)
            if d2 < best_d:
                best, best_d = tag, d2
        if best is None or best_d > 1e-6:
            raise RuntimeError(
                f"port {n}: no surface at expected centroid {expect} "
                f"(closest off by {best_d ** 0.5:.3g} mm)")
        port_surfaces[n] = best

    # copper sheets: match surfaces whose centroid sits at a sheet z AND
    # inside that layer's copper polygon. A bare z + bbox test also captures
    # the dielectric-air interface pieces OUTSIDE the copper footprint (the
    # fragment splits that face along the sheet edges), which metallized the
    # whole substrate top on the first bring-up (parallel-plate, not a line).
    from shapely.geometry import Point
    from shapely.geometry import Polygon as ShpPolygon

    sheet_polys: dict[float, list] = {}
    for c in geometry.copper:
        z = geometry.stackup.copper_sheet_z_nm(c.layer_name) / NM
        for poly in c.polygons:
            sheet_polys.setdefault(z, []).append(ShpPolygon(
                [(v[0] / NM, v[1] / NM) for v in poly.outline],
                [[(v[0] / NM, v[1] / NM) for v in h] for h in poly.holes]))

    sibc_tags = []
    for dim, tag in gmsh.model.getEntities(2):
        cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
        for z, polys in sheet_polys.items():
            if abs(cz - z) < 1e-6 and any(
                    p.buffer(1e-6).contains(Point(cx, cy)) for p in polys):
                sibc_tags.append(tag)
                break
    sibc_pg = gmsh.model.addPhysicalGroup(2, sibc_tags, idx)
    gmsh.model.setPhysicalName(2, sibc_pg, "copper_sibc")
    idx += 1

    port_pgs = {}
    for n, s in port_surfaces.items():
        port_pgs[n] = gmsh.model.addPhysicalGroup(2, [s], idx)
        gmsh.model.setPhysicalName(2, port_pgs[n], f"port_{n}")
        idx += 1

    # absorbing outer boundary of the air box
    outer = []
    for dim, tag in gmsh.model.getEntities(2):
        cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
        on_outer = (abs(cx - (x0 - margin)) < 1e-6 or abs(cx - (x1 + margin)) < 1e-6
                    or abs(cy - (y0 - margin)) < 1e-6 or abs(cy - (y1 + margin)) < 1e-6
                    or abs(cz - (z_top - margin)) < 1e-6 or abs(cz - (z_bot + margin)) < 1e-6)
        if on_outer:
            outer.append(tag)
    absorb_pg = gmsh.model.addPhysicalGroup(2, outer, idx)
    gmsh.model.setPhysicalName(2, absorb_pg, "absorbing")

    # --- mesh sizes + generate
    gmsh.option.setNumber("Mesh.MeshSizeMax", lc_bulk)
    gmsh.option.setNumber("Mesh.MeshSizeMin", lc_metal / 4)
    gmsh.model.mesh.generate(3)

    msh = out_dir / f"{name}.msh"
    # MFEM's Gmsh reader rejects 4.1 files with per-entity node blocks
    # ("vertices indices are not unique"); dedupe and write MSH 2.2
    gmsh.model.mesh.removeDuplicateNodes()
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(str(msh))

    ntet = len(gmsh.model.mesh.getElements(3)[1][0]) if gmsh.model.mesh.getElements(3)[1] else 0
    stats.update(tets=int(ntet), sibc_surfaces=len(sibc_tags),
                 ports=len(port_pgs), lc_metal=lc_metal, lc_bulk=lc_bulk)
    gmsh.finalize()

    # --- Palace driven-terminal config
    materials = []
    for lname, ptag in pg.items():
        layer = next(l for l in geometry.stackup.layers if l.name == lname)
        materials.append({
            "Attributes": [ptag],
            "Permittivity": layer.epsilon_r or 1.0,
            "LossTan": layer.loss_tangent or 0.0,
        })
    materials.append({"Attributes": [air_pg], "Permittivity": 1.0})

    config = {
        "Problem": {
            "Type": "Driven",
            "Verbose": 2,
            "Output": f"palace_out_{name}",
        },
        "Model": {"Mesh": msh.name, "L0": 1e-3},
        "Domains": {"Materials": materials},
        "Boundaries": {
            "Conductivity": [{
                "Attributes": [sibc_pg],
                "Conductivity": 5.8e7,
                "Thickness": 35e-6,
            }],
            **({"Absorbing": {"Attributes": [absorb_pg], "Order": 1}}
               if absorbing else {}),  # else: outer boundary defaults to PEC
            "LumpedPort": [
                {"Index": n, "Attributes": [ptag], "R": 50.0,
                 "Excitation": True if n == 1 else False,
                 "Direction": "+Z"}
                for n, ptag in port_pgs.items()
            ],
        },
        "Solver": {
            "Order": 2,
            "Driven": {
                "MinFreq": 0.2, "MaxFreq": fmax_hz / 1e9, "FreqStep": 0.2,
                "SaveStep": 0,
            },
            "Linear": {"Type": "Default", "Tol": 1e-8},
        },
    }
    cfg_path = out_dir / f"{name}_palace.json"
    cfg_path.write_text(json.dumps(config, indent=2) + "\n")

    return PalaceEmitResult(msh_path=msh, config_path=cfg_path,
                            physical_groups={"dielectrics": pg, "air": air_pg,
                                             "sibc": sibc_pg, "ports": port_pgs,
                                             "absorbing": absorb_pg},
                            stats=stats)
