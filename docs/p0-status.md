# P0 status — 2026-07-19

Backlog scoreboard (each "shipped" = committed code + green tests + a
regenerable validation artifact in `validation/reports/`):

| # | Item | Status | Evidence |
|---|---|---|---|
| P0.1 | KiCad 9 + IPC env, headless harness | **shipped** | 5 integration tests; `p01_env.json`; `docs/headless-kicad.md` |
| P0.2 | Geometry model + analytic V0 gates | **shipped** | 23 unit tests; golden v1+v2; Pozar-anchored analytics |
| P0.3 | Extractor (IPC + s-expr fallback) | **shipped** | 8+8+3-board gauntlet (Antmicro 8L, HackRF, Castor&Pollux); `p03_extract.json` + renders |
| P0.4 | openEMS emitter + graded grid + ports + Touchstone | **shipped** | Z0 gates: microstrip −1.74 %, stripline +1.21 % (2 % tol); `p04_z0_gates.*` |
| P0.5 | gerber2ems cross-check | **shipped** | diff pair ΔSDD21 p95 0.32 dB / ΔSDD11 2.34 dB, 0.2–6 GHz, PASS; passivity audit for >12 GHz; `p05_crosscheck.*` |
| P0.6 | Palace/Gmsh emitter | **shipped** | 5 emitter tests; server solve: FEM vs FDTD **\|ΔS21\| median 0.09 dB, max 0.37 dB (gate 1 dB) PASS** (`p06_palace_crosscheck.*`) |
| P0.7 | Plugin UI + demo | **shipped** | PyQt6 app, net-cutout meshing, demo GIF `docs/demo.gif` |
| P0.8 | CI + baselines | **shipped** | `ci/run_ci.sh` tiers green; EPYC thread sweep in `baselines.json`: openEMS **inverse-scales** (8t=219 MC/s best, 128t=8.4); dev box 8t=282 |
| P0.9 | P1 prep | **shipped** | CUDA 1D Yee, 5 gates green on sm_61, builds sm_61+sm_86; `docs/bandwidth-model.md` |

## Definition-of-done check

"A stranger's KiCad board → select diff pair → one command → S-parameters +
validation report, zero manual mesh edits":

```
python -m pyff.run_board jetson-orin-baseboard.kicad_pcb CSI0_CLK_P CSI0_CLK_N -o out/
```
runs the Antmicro board end-to-end (extraction → auto-mesh → 4 excitations →
`.s4p` + `report.json` + plot). Artifact: `validation/reports/dod_jetson_csi0/`.

Cross-tool agreement and analytic agreement are within the stated tolerances
in the bands where the reference tools are themselves valid (see p04/p05
reports for exact numbers and the documented reference limitations).

## Server results (2026-07-19 evening, host powered on)

- openEMS + Palace built on `binyu@server` (Ubuntu 25.10; GUI viewer skipped).
- **P0.8 baseline finding:** openEMS multithreading inverse-scales on the 955k-cell
  shared grid — 8t: 219, 16t: 94, 32t: 47, 64t: 18, 128t: 8.4 MC/s. The CPU number
  P1 must beat is effectively the ~220–280 MC/s 8-thread figure; the machine's
  aggregate bandwidth goes unused. Full sweep in `validation/baselines.json`.
- **P0.6 cross-check:** Palace (order-2 FEM, 120k tets, PEC sheets, shielded box,
  32 ranks) vs openEMS (FDTD, renormalized): agreement to 0.09 dB median.
- `binyu@spark` reachable (20-core GB10, 121 GB); untouched per plan (P1 CI target).

## Open items (need a human)

1. LibreVNA purchase (ROADMAP day 27–30) — pending user decision; not code-blocking.
2. NVLink bridge stays uninstalled until P1.3 (per plan).
