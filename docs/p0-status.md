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
| P0.6 | Palace/Gmsh emitter | **local half shipped** | 5 emitter tests (mesh + config); **solve blocked: server off** (`docs/server-runbook.md`) |
| P0.7 | Plugin UI + demo | **shipped** | PyQt6 app, net-cutout meshing, demo GIF `docs/demo.gif` |
| P0.8 | CI + baselines | **local half shipped** | `ci/run_ci.sh` tiers all green locally; dev-box 282 MC/s recorded; **128-thread baseline blocked: server off** |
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

## Open blockers (need a human)

1. **Power on `binyu@server`** (192.168.1.252) — WoL is unanswered (physical
   button). Then: `docs/server-runbook.md` §2–3 (~30 min, scripted): 128-thread
   openEMS baseline into `baselines.json` + Palace FEM cross-check solve.
2. `binyu@spark` also off — not P0-blocking (P1 CI target).
3. LibreVNA purchase (ROADMAP day 27–30) — pending user decision; not
   code-blocking.
