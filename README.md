# FieldForge

Open-source, GPU-first EM simulation + automated meshing for KiCad (1–50 GHz PCB SI).

Select a net or differential pair in KiCad → exact geometry + stackup extracted over the
IPC API → auto-meshed openEMS / Palace model → Touchstone S-parameters plotted back in
the plugin. No Gerber round-trip, no manual meshing.

**Status: P0 (extraction + baseline simulation plugin) — under active development.**
Roadmap: [`../ROADMAP.md`](../ROADMAP.md).

## Layout

```
core/            C++20 + CUDA: ffdtd kernels (P1+), C ABI          [Apache-2.0]
pyff/            geometry model, extractors, emitters, drivers     [Apache-2.0]
kicad-plugin/    IPC-API client + PyQt6 panel                      [GPL-3.0-or-later]
validation/      benchmark defs, golden data, report generator
docs/            licenses audit, design notes
tests/           pytest suite (V0 analytic gates run in CI)
```

## Credits

- IPC-API board-access patterns adapted from
  [OrthoRoute](https://github.com/bbenchoff/OrthoRoute) (MIT, © 2025 bbenchoff).
- Cross-validation baseline: [gerber2ems](https://github.com/antmicro/gerber2ems)
  (Apache-2.0, Antmicro).
- Solvers integrated, not reinvented: [openEMS](https://openems.de) (GPL-3),
  [Palace](https://github.com/awslabs/palace) (Apache-2.0), Gmsh, scikit-rf.

## License

Apache-2.0 for `core/` and `pyff/`; GPL-3.0-or-later for `kicad-plugin/`;
see `docs/licenses.md` for the full dependency audit.
