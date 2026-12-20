# FieldForge

Open-source, GPU-first EM simulation + automated meshing for KiCad (1–50 GHz PCB SI).

Select a net or differential pair in KiCad → exact geometry + stackup extracted over the
IPC API → auto-meshed openEMS / Palace model → Touchstone S-parameters plotted back in
the plugin. No Gerber round-trip, no manual meshing.

**Status: board extraction, automated meshing, GPU FDTD and shielded-MoM
S-parameter production are working end to end, including mixed-mode pairs and
via-transition sweeps through 50 GHz.**

Shipped so far (each with tests + a committed validation report):
- Headless KiCad 9 IPC extraction (nets → layered polygons + vias + stackup),
  verified on Antmicro Jetson Orin (8L), HackRF One, Castor & Pollux, StickHub —
  three .kicad_pcb format generations through one code path.
- Auto graded grid (1/3–2/3 edge snapping, smoothness ≤ 1.5) + openEMS backend:
  **microstrip Z0 −1.74% / stripline +1.21% vs analytic** (2 % gates, zero manual
  mesh edits) — `validation/reports/p04_z0_gates.*`.
- gerber2ems head-to-head on identical coupons: **diff pair |ΔSDD21| p95 0.32 dB,
  |ΔSDD11| 2.34 dB (0.2–6 GHz, gates 0.5/3 dB) — PASS**; reference-tool passivity
  limits documented above 12 GHz — `validation/reports/p05_crosscheck.*`.
- Palace/Gmsh emitter (prism extrusion, SIBC tags, lumped ports) — solve queued
  for the lab server (`docs/server-runbook.md`).
- PyQt6 plugin: net picker → extract → simulate → S-param panel, with automatic
  net-region cutout meshing. The panel has a solver selector — openEMS, the
  in-house GPU FDTD, or the shielded MoM (band start + diff-pair option) — and a
  quality readout for every run (see "Solver backends" below). Backends this
  machine cannot run are listed with the reason and disabled.
- CUDA Yee kernels (sm_61 + sm_86) with exact-advection gates, plus the
  `ff_yee3d_*` physics-module ABI described below. Via-transition validation
  reaches 50 GHz (`validation/reports/p40_fdtd_via.json`).
- Shielded-MoM production path (`mom`): board or cached geometry in, dense GPU
  solve where available, adaptive band synthesis, Touchstone output, and honest
  linear-point fallback when a rational fit is not passive or cannot converge.
  Coupled pairs produce mixed-mode SDD/SCC files (`--diff`), with passivity and
  reciprocity recorded in the report (`docs/product_loop.md`).

## SI plots

Mixed-mode SDD parameters and the corresponding Smith chart for a real
bridge3090 differential pair, via to via on an inner layer (24 points,
0.2–6 GHz):

![Mixed-mode SDD parameters and Smith chart for a bridge3090 differential pair](docs/images/bridge3090_pair_sdd.png)

The same SDD loci projected onto the Riemann hemisphere:

![Bridge3090 SDD loci on the Riemann hemisphere](docs/images/bridge3090_pair_sdd_sphere.png)

An |S(i,j)| heatmap of the pair's four single-ended ports at 2 GHz:

![NV12_L0L0 pair four-port S-matrix heatmap at 2 GHz](docs/images/bridge3090_pair_heatmap.png)

These were re-solved on 2026-12-20. The figures shown here before came from a
model with pads on layers they are not on and extra ports on them (SDD21 read
−4 to −5 dB; it is −0.1 to −1.3 dB) — `docs/quality-plan.md`, "Results from
before the pad fix".

Generate these views with `mom.plot`: `--mm` for mixed-mode labels and
`--sphere` for the hemisphere projection. The solver also writes the underlying
Touchstone and JSON reports, so every figure remains machine-checkable.

Quick start (dev box):
```
pip install -e ".[dev]"           # pyff + mom + fieldforge_gui; extras: gpu gui kicad io rf plot
./ci/run_ci.sh unit               # fast CPU tier; 'all' adds mom + KiCad + solver + CUDA
python -m fieldforge_gui.app --board <your.kicad_pcb>   # needs the [gui,kicad] extras
```

### Solver backends

All three solvers sit behind one request API, `pyff.run_request`, which is what
the panel calls; the same call works from a script on any `BoardGeometry`:

```python
from pyff.run_request import RunRequest, run, available_backends
available_backends()        # {'openems': (True, ...), 'mom': ..., 'ffdtd': ...}
res = run(RunRequest(backend="mom", nets=("NET_P", "NET_N"),
                     f_min_hz=0.5e9, f_max_hz=4e9, out_dir="results",
                     diff_pair=("NET_P", "NET_N")), geometry)
res.touchstone, res.quality, res.warnings
```

| backend   | what it is                         | needs                  | output |
|-----------|------------------------------------|------------------------|--------|
| `openems` | reference FDTD, broadband          | openEMS + its Python   | `<name>.sNp` |
| `ffdtd`   | in-house CUDA FDTD, broadband      | NVIDIA GPU (+ `nvcc` or a prebuilt `libffdtd.so`) | `<name>-ffdtd.sNp` |
| `mom`     | shielded MoM, band synthesis, pairs | CPU (GPU optional)    | `<name>.sNp`, `<name>_mm.sNp` |

Every run writes `<name>.report.json` with a `quality` block computed the same
way for each backend — largest singular value (passivity), max |S − Sᵀ|
(reciprocity), `band_mode` — plus the backend's own honesty fields (MoM: fit
fallback, grid vs λ/20, shielded-box resonances in band; openEMS: per-port
power-sum audit). Anything outside tolerance lands in `warnings`, which the
panel shows next to the plot; a flagged run is never reported as clean. The two
FDTD backends judge passivity over 0.2–1.0 f_max only (below that the Gaussian
excitation carries no energy and S = b/a is noise; the file still holds those
points).

Known limits, stated rather than hidden: on the bundled `coupon_se` board the
auto-synthesized openEMS ports are not calibrated (power-sum ≈ 7, flagged). The
GPU FDTD needs a few board heights of straight line at each port to measure clear
of the feed; a port without it is named in the warnings (a few % error, up to
~6 ps of extra delay). Very fine meshes mean very small time steps: the run says
how many steps its source pulse needs before it starts. Short nets
between component pads have no straight run at all; their ports stay at the
track ends, inside the feed's near field, and are warned about the same way
(HackRF marzipan and neapolitan: passive, reciprocal to 0.006, |S21| within
0.005 of the MoM — `validation/reports/p46_short_nets.json`). The MoM models a shielded box, so box resonances inside the band are real for the model and are
listed.

Headless smoke run of the real panel (what `tests/test_gui_panel.py` does):
```
QT_QPA_PLATFORM=offscreen python -m fieldforge_gui.app --board b.kicad_pcb \
    --demo NET --backend mom --demo-fmin 1 --demo-fmax 3 --out results --quit-when-done
```

Shielded-MoM product loop — one command to S-parameters:
```
python -m mom board.kicad_pcb --nets NET_P,NET_N --band 0.5:4
python -m mom geoms.ffgeo.json.gz --name jetson_can --band 0.5:4 --loss --thick
python -m mom pair.ffgeo.json.gz --name pair --diff NET_P,NET_N   # mixed-mode
python -m mom.plot out/pair_mm.s4p --mm --sphere        # Smith charts
```
Writes `<name>.sNp` + `<name>.report.json` (and `<name>_mm.sNp`
with `--diff`); adaptive band synthesis solves ~8–12 points for a
full band and falls back to honest point solves when the fit
can't be trusted (`band_mode` in the report). `--gpu auto` probes that
cupy can actually run a kernel on the card and otherwise solves on the
CPU, saying why.
Details: [`docs/product_loop.md`](docs/product_loop.md).

## Next milestones

- Close the unattended convergence loop across the public mesh gauntlet.
- Complete open-media MoM and SI-aware routing integrations.
- Fabricate `coupon_v1` and correlate VNA measurements against the solvers
  (no measured data exists yet — every accuracy number above is solver-vs-analytic
  or solver-vs-solver). The comparison itself is ready:
  `python -m mom.correlate measured.s2p predicted.s2p` overlays the two and
  reports |ΔS| percentiles, delay offset and passivity
  ([`docs/correlation.md`](docs/correlation.md)); it has only ever been run on
  synthetic data.

## Layout

```
core/            C++20 + CUDA: ffdtd kernels (P1+), C ABI          [Apache-2.0]
pyff/            geometry model, extractors, emitters, drivers     [Apache-2.0]
mom/             shielded-MoM solver + product CLI (python -m mom)  [Apache-2.0]
kicad-plugin/    IPC-API client + PyQt6 panel (fieldforge_gui)      [GPL-3.0-or-later]
pyproject.toml   one install for pyff, mom and fieldforge_gui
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

## Solver module ABIs (composition contract)

The naive Yee engine (`ff_yee3d_*`) is the spine; physics modules
compose around the public step call — no engine-internal coupling:

```
per step:  ff_debye_pre(dctx)                # E^n snapshot (trap ADE)
           ff_yee3d_step(ctx, 1, ...)        # H, CPML, E, CPML, source
           ff_debye_post(dctx)               # dispersion correction
           ff_sibc2_apply(damp)              # per-face conductor damping
           ff_sibc_apply(pin)                # thin-sheet E_t (v2 hybrid)
           ff_ports_*(pctx)                  # V/I gather + on-device DFT
```

- Accessors for sibling modules: `ff_yee3d_get_fields / _get_meta /
  _get_spacing_tables / _get_material_map` (additive-only ABI).
- `ff_march3d_*`: fused z-march throughput engine (ping-pong buffers;
  no CPML/ports yet — capacity/speed path, bit-compatible physics).
- CPML profiles: `pyff.cpml` (physical-distance grading) is canonical;
  `ffdtd_driver.cpml_tables` is deprecated on graded axes.
- Field dumps/viewer: `pyff.fielddump` + `python -m pyff.ffview`.
- Measurement instruments: two-probe gated transmission
  (`pyff.msl_sibc`, ±25% window systematics — documented) and the
  sealed-box resonator-Q (`pyff.resonator_q`, window-immune).

Reports index: `validation/reports/p1*_*.json` — every number
regenerable by the matching `validation/gen_*.py`.
