# SPDX-License-Identifier: Apache-2.0
"""SimSpec: solver-neutral simulation description.

The Apache-2.0 side of the license boundary (docs/licenses.md): pyff builds a
SimSpec (geometry + baked grid + ports + run controls) and hands it as JSON to
a solver runner subprocess (openEMS runner is GPL-3, Palace path is Apache).
Everything clever — grid generation, port placement — happens here; runners
stay thin translators.

Units: geometry/grid in **mm** (float), frequencies in Hz. The BoardGeometry
inside is embedded in its native nm and converted by the consumer; grid and
ports are mm because that is what solvers consume directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Sequence

from .model import BoardGeometry

SIMSPEC_VERSION = 1


@dataclass(frozen=True)
class MslPort:
    """openEMS-style microstrip line port (propagating, de-embeddable).

    feed_r_ohm: when set, the port is fed through a lumped resistor
    (gerber2ems-style in-line port); when None, FeedShift/MeasPlaneShift
    launch-into-PML semantics apply (canonical Z0 studies)."""

    number: int
    box_min: tuple[float, float, float]   # mm; strip-level corner
    box_max: tuple[float, float, float]   # mm; ground-level corner
    prop_dir: str                          # 'x' | 'y'
    exc_dir: str = "z"
    excite: bool = False
    feed_shift_mm: float = 0.0
    meas_shift_mm: float = 0.0
    feed_r_ohm: float | None = None
    kind: str = "msl"


@dataclass(frozen=True)
class LumpedPort:
    """Vertical lumped port between a trace and its reference plane."""

    number: int
    box_min: tuple[float, float, float]
    box_max: tuple[float, float, float]
    exc_dir: str = "z"
    impedance_ohm: float = 50.0
    excite: bool = False
    kind: str = "lumped"


@dataclass
class SimSpec:
    name: str
    geometry: BoardGeometry
    grid_x: list[float]
    grid_y: list[float]
    grid_z: list[float]
    ports: list = field(default_factory=list)
    fmax_hz: float = 20e9
    f0_hz: Optional[float] = None          # excitation center; default fmax/2
    boundaries: tuple[str, str, str, str, str, str] = (
        "PML_8", "PML_8", "PML_8", "PML_8", "PML_8", "PML_8")
    end_criteria_db: float = -40.0
    max_timesteps: int = 200_000
    nrfreq: int = 401

    def to_json(self, path: Optional[Path] = None) -> str:
        d = {
            "simspec_version": SIMSPEC_VERSION,
            "name": self.name,
            "geometry": self.geometry.to_dict(),
            "grid_x": list(map(float, self.grid_x)),
            "grid_y": list(map(float, self.grid_y)),
            "grid_z": list(map(float, self.grid_z)),
            "ports": [asdict(p) for p in self.ports],
            "fmax_hz": self.fmax_hz,
            "f0_hz": self.f0_hz,
            "boundaries": list(self.boundaries),
            "end_criteria_db": self.end_criteria_db,
            "max_timesteps": self.max_timesteps,
            "nrfreq": self.nrfreq,
        }
        s = json.dumps(d, indent=1, sort_keys=True)
        if path is not None:
            Path(path).write_text(s + "\n")
        return s

    @staticmethod
    def from_json(text_or_path) -> "SimSpec":
        s = str(text_or_path)
        text = s if s.lstrip().startswith("{") else Path(s).read_text()
        d = json.loads(text)
        if d.get("simspec_version") != SIMSPEC_VERSION:
            raise ValueError(f"unsupported simspec_version {d.get('simspec_version')!r}")
        ports = []
        for p in d["ports"]:
            kind = p.pop("kind")
            for k in ("box_min", "box_max"):
                p[k] = tuple(p[k])
            ports.append(MslPort(**p, kind=kind) if kind == "msl"
                         else LumpedPort(**p, kind=kind))
        return SimSpec(
            name=d["name"],
            geometry=BoardGeometry.from_dict(d["geometry"]),
            grid_x=d["grid_x"], grid_y=d["grid_y"], grid_z=d["grid_z"],
            ports=ports,
            fmax_hz=d["fmax_hz"], f0_hz=d.get("f0_hz"),
            boundaries=tuple(d["boundaries"]),
            end_criteria_db=d["end_criteria_db"],
            max_timesteps=d["max_timesteps"],
            nrfreq=d["nrfreq"],
        )
