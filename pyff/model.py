# SPDX-License-Identifier: Apache-2.0
"""FieldForge geometry model — the single source of truth both meshers consume.

Design rules (ROADMAP §3):
- Layered 2D polygon sets + via primitives + stackup table.
- All lengths are **integer nanometers** (KiCad's native IPC unit) so extraction
  is lossless and serialization is exact; converters to mm/m live at the solver
  boundary, never inside the model.
- Serialized as versioned JSON. Schema changes bump SCHEMA_VERSION and must keep
  a reader for N-1 (golden-file tests enforce round-trip stability).

Coordinate system: KiCad board coordinates (x right, y **down**), origin at the
KiCad page origin. z grows from the top of the stackup downward-positive is
avoided: z=0 at the *top* copper surface, +z pointing INTO the board (so layer
z-spans follow reading order of the stackup table). Emitters flip as needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 6  # v6: BoardGeometry.cutout; v5: bridges; v4: site_kind; v3: ref_layer

NM_PER_MM = 1_000_000


class LayerRole(str, Enum):
    COPPER = "copper"
    DIELECTRIC_CORE = "core"
    DIELECTRIC_PREPREG = "prepreg"
    SOLDERMASK = "soldermask"
    SILKSCREEN = "silkscreen"


@dataclass(frozen=True)
class StackupLayer:
    """One physical layer of the board cross-section, in stackup order (top first)."""

    name: str                      # e.g. "F.Cu", "core 1", "In1.Cu"
    role: LayerRole
    thickness_nm: int
    # copper layers only:
    kicad_layer: Optional[int] = None   # KiCad BoardLayer id (BL_F_Cu=3, ...)
    # dielectrics only:
    epsilon_r: Optional[float] = None
    loss_tangent: Optional[float] = None
    material: str = ""

    def __post_init__(self):
        if self.thickness_nm < 0:
            raise ValueError(f"negative thickness on layer {self.name!r}")
        if self.role == LayerRole.COPPER and self.kicad_layer is None:
            raise ValueError(f"copper layer {self.name!r} needs kicad_layer id")


@dataclass(frozen=True)
class Stackup:
    """Physical stackup, top-to-bottom. Provides z-spans for every layer."""

    layers: tuple[StackupLayer, ...]

    def __post_init__(self):
        copper = self.copper_layers()
        if len(copper) < 1:
            raise ValueError("stackup has no copper layers")

    def copper_layers(self) -> tuple[StackupLayer, ...]:
        return tuple(l for l in self.layers if l.role == LayerRole.COPPER)

    def z_span_nm(self, name: str) -> tuple[int, int]:
        """(z_top, z_bottom) of a layer; z=0 at top copper top surface, +z into board."""
        z = 0
        # z reference: top of the first copper or dielectric layer (soldermask and
        # silkscreen above it get negative z, which is correct physically)
        start_names = [l.name for l in self.layers if l.role in
                       (LayerRole.COPPER, LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG)]
        started = False
        for l in self.layers:
            is_structural = l.role in (LayerRole.COPPER, LayerRole.DIELECTRIC_CORE,
                                       LayerRole.DIELECTRIC_PREPREG)
            if not started:
                if is_structural:
                    started = True
                else:
                    if l.name == name:
                        # layer above the structural stack: span ends at z=0
                        return (-l.thickness_nm, 0)
                    continue
            if l.name == name:
                return (z, z + l.thickness_nm)
            if started:
                z += l.thickness_nm
        raise KeyError(f"layer {name!r} not in stackup ({start_names})")

    def copper_sheet_z_nm(self, name: str) -> int:
        """z of the zero-thickness sheet a copper layer collapses to: the
        copper-dielectric interface (bottom face for the top foil, top face
        for every other copper layer). Emitters and port builders must both
        use this so excitations land exactly on the modeled sheet."""
        coppers = self.copper_layers()
        z_top, z_bot = self.z_span_nm(name)
        return z_bot if name == coppers[0].name else z_top

    def board_thickness_nm(self) -> int:
        return sum(
            l.thickness_nm for l in self.layers
            if l.role in (LayerRole.COPPER, LayerRole.DIELECTRIC_CORE, LayerRole.DIELECTRIC_PREPREG)
        )


@dataclass(frozen=True)
class Polygon:
    """One polygon with holes; vertices in nm, implicitly closed, CCW outline."""

    outline: tuple[tuple[int, int], ...]
    holes: tuple[tuple[tuple[int, int], ...], ...] = ()

    def __post_init__(self):
        if len(self.outline) < 3:
            raise ValueError("polygon outline needs >= 3 vertices")


@dataclass(frozen=True)
class CopperLayerGeometry:
    """All extracted copper on one copper layer, as a polygon set."""

    layer_name: str                # matches StackupLayer.name
    polygons: tuple[Polygon, ...]  # union semantics (may overlap)
    net: str = ""                  # owning net for these polygons ("" = mixed/plane)


@dataclass(frozen=True)
class Via:
    """Via barrel. Spans copper layers [from_layer, to_layer] inclusive."""

    x_nm: int
    y_nm: int
    drill_nm: int
    diameter_nm: int               # pad (annulus) diameter of the barrel
    from_layer: str                # copper StackupLayer.name (upper)
    to_layer: str                  # copper StackupLayer.name (lower)
    net: str = ""

    def __post_init__(self):
        if self.drill_nm <= 0 or self.diameter_nm <= 0:
            raise ValueError("via drill/diameter must be positive")
        if self.drill_nm >= self.diameter_nm:
            raise ValueError("via drill must be smaller than barrel diameter")


@dataclass(frozen=True)
class PortSpec:
    """Excitation site: a trace endpoint (or pad) where a port is synthesized.

    direction: which way the port extends INTO the conductor ("+x", "-x",
    "+y", "-y"), or None when unknown (schema v1 files).
    """

    name: str
    x_nm: int
    y_nm: int
    layer_name: str                # copper layer of the traced conductor
    net: str
    reference: str = "nearest_plane"   # port reference strategy (v0: nearest plane)
    impedance_ohm: float = 50.0
    direction: Optional[str] = None
    width_nm: Optional[int] = None     # local conductor width at the port
    ref_layer: Optional[str] = None    # validated reference copper layer
    site_kind: Optional[str] = None    # "trace_end" (walked onto a clean
                                       # straight run) | "raw" (fallback at
                                       # the bare endpoint) | None (v1 files)


@dataclass(frozen=True)
class Bridge:
    """A 2-pad passive joining two nets (P2 component bridging v0).

    v0 electrical model, documented approximations:
    - C: in-band |Z| of typical RF-path capacitors (>= 100 pF above
      0.5 GHz) is < 3 ohm -> bridged as a SHORT (thin PEC path).
    - R: distributed-kappa lumped cells mid-path (port-resistor
      pattern).
    - L / other: NOT bridged (recorded, skipped with a warning).
    """

    ref: str                       # e.g. "C1"
    value_str: str                 # e.g. "100pF" (as-authored)
    kind: str                      # "C" | "R" | "L" | "?"
    x0_nm: int
    y0_nm: int
    x1_nm: int
    y1_nm: int
    layer_name: str                # copper layer of the pads
    net_a: str
    net_b: str


@dataclass(frozen=True)
class BoardGeometry:
    """Extraction result for one simulation: nets of interest on a stackup."""

    source: str                    # board filename or IPC descriptor
    stackup: Stackup
    copper: tuple[CopperLayerGeometry, ...]
    vias: tuple[Via, ...] = ()
    bridges: tuple["Bridge", ...] = ()
    ports: tuple[PortSpec, ...] = ()
    nets: tuple[str, ...] = ()     # nets included in `copper`/`vias`
    outline: Optional[Polygon] = None    # board edge (Edge.Cuts), if extracted
    # (x0, y0, x1, y1): the window clip_geometry cut the copper to. Copper
    # that reaches one of its sides was cut there and goes on in the board.
    cutout: Optional[tuple[int, int, int, int]] = None

    # ---------- serialization ----------

    def to_dict(self) -> dict:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        return d

    def to_json(self, path: Optional[Path] = None, indent: int = 1) -> str:
        s = json.dumps(self.to_dict(), indent=indent, sort_keys=True)
        if path is not None:
            Path(path).write_text(s + "\n")
        return s

    @staticmethod
    def from_dict(d: dict) -> "BoardGeometry":
        version = d.get("schema_version")
        if version not in (1, 2, 3, 4, 5, SCHEMA_VERSION):
            raise ValueError(
                f"unsupported schema_version {version!r} (reader supports 1..{SCHEMA_VERSION})"
            )

        def _poly(p) -> Polygon:
            return Polygon(
                outline=tuple(tuple(v) for v in p["outline"]),
                holes=tuple(tuple(tuple(v) for v in h) for h in p.get("holes", ())),
            )

        stackup = Stackup(
            layers=tuple(
                StackupLayer(
                    name=l["name"],
                    role=LayerRole(l["role"]),
                    thickness_nm=l["thickness_nm"],
                    kicad_layer=l.get("kicad_layer"),
                    epsilon_r=l.get("epsilon_r"),
                    loss_tangent=l.get("loss_tangent"),
                    material=l.get("material", ""),
                )
                for l in d["stackup"]["layers"]
            )
        )
        copper = tuple(
            CopperLayerGeometry(
                layer_name=c["layer_name"],
                polygons=tuple(_poly(p) for p in c["polygons"]),
                net=c.get("net", ""),
            )
            for c in d["copper"]
        )
        vias = tuple(Via(**v) for v in d.get("vias", ()))
        bridges = tuple(Bridge(**b) for b in d.get("bridges", ()))
        ports = tuple(PortSpec(**p) for p in d.get("ports", ()))
        outline = _poly(d["outline"]) if d.get("outline") else None
        return BoardGeometry(
            source=d["source"],
            stackup=stackup,
            copper=copper,
            vias=vias,
            bridges=bridges,
            ports=ports,
            nets=tuple(d.get("nets", ())),
            outline=outline,
            cutout=tuple(d["cutout"]) if d.get("cutout") else None,
        )

    @staticmethod
    def from_json(text_or_path) -> "BoardGeometry":
        s = str(text_or_path)
        if s.lstrip().startswith("{"):
            text = s
        else:
            text = Path(s).read_text()
        return BoardGeometry.from_dict(json.loads(text))
