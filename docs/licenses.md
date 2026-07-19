# FieldForge dependency license audit

**Date:** 2026-07-19 (day-1 audit, pre-first-commit, per ROADMAP §3 "KiCad boundary")
**Verified from:** installed package metadata on the dev box (`pip`/dist-info), upstream
repos where noted.

## Decision

- **`core/` and `pyff/`: Apache-2.0.** No GPL dependency is imported by these packages.
  Geometry uses Shapely (BSD-3); the KiCad boundary is a protobuf/nng socket via
  `kicad-python` (MIT) — no linking against KiCad binaries.
- **`kicad-plugin/`: GPL-3.0-or-later.** The UI imports PyQt6 (GPL-3); the clean
  package boundary keeps the GPL obligation out of core/pyff (same architecture
  OrthoRoute uses; OrthoRoute itself is MIT and we credit it — see below).
- **openEMS driver isolation:** the openEMS/CSXCAD Python bindings are GPL-3. The
  driver module `pyff/solvers/openems_runner.py` is executed as a **subprocess entry
  point** and is licensed GPL-3 individually (SPDX header in file); it communicates
  with Apache-2.0 pyff only via files (JSON model in, Touchstone out). Palace is
  Apache-2.0, so the Palace path has no such constraint.

## Verified licenses

| Dependency | Version checked | License | Evidence | Role |
|---|---|---|---|---|
| kicad-python (`kipy`) | 0.7.1 | **MIT** | `License-Expression: MIT` in dist-info METADATA + bundled LICENSE ("Copyright The KiCad Developers", MIT text; changelog notes "Relicense as MIT") | IPC API client — extractor |
| pynng | 0.9.0 | MIT | dist-info | transport for kipy |
| protobuf | 5.29.6 | BSD-3 | upstream | IPC message encoding |
| shapely | 2.1.2 | BSD-3 (links GEOS, LGPL-2.1 dynamic) | dist-info | polygon ops in pyff |
| Clipper2 | (not yet used) | Boost BSL-1.0 | upstream repo | optional exact-arith polygon backend |
| numpy | 1.26.4 | BSD-3 | dist-info | numerics |
| scipy | 1.10.0 | BSD-3 | dist-info | numerics |
| matplotlib | 3.6.3 | PSF-based (BSD-style) | dist-info | report plots |
| scikit-rf | (to install) | BSD-3 | upstream | Touchstone post-processing |
| openEMS / CSXCAD python bindings | (to install) | **GPL-3** | upstream (openEMS.de) | FDTD reference solver — isolated subprocess runner |
| gerber2ems (Antmicro) | (to install) | Apache-2.0 | upstream repo | cross-check harness |
| Palace (AWS) | server install | Apache-2.0 | upstream repo | FEM reference solver |
| Gmsh + python API | (to install) | **GPL-2+ (with linking exception for the API? NO — Gmsh is GPL-2+)** | upstream | FEM meshing — isolate as subprocess (`gmsh` CLI or separate runner script) same pattern as openEMS |
| PyQt6 | (to install, plugin only) | GPL-3 | Riverbank | plugin UI only |
| OrthoRoute | repo @ /data4/ex-cc/kicad_RF_sim/OrthoRoute | MIT (© 2025 bbenchoff) | LICENSE in repo | pattern source for IPC access + plugin structure — **credited in README and file headers where patterns are lifted** |
| KiCad demos (test boards) | 9.0 | CC-BY-SA 4.0 (KiCad docs/demos licensing) | KiCad project | test fixtures only, not redistributed in wheels |

## Rules going forward

1. Nothing GPL is imported (Python `import` or C linking) from `core/` or `pyff/`
   except via the documented subprocess-isolated runner files, which carry their own
   SPDX GPL-3 headers.
2. New dependencies enter this table **before** first use, with evidence.
3. Test fixtures downloaded from public repos keep their upstream licenses in
   `validation/golden/<board>/LICENSE.orig` and are never redistributed in packages.
