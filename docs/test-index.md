# Milestone → test index

Test files are named after the module they test. The project's history,
status logs (`docs/p0-status.md`, `docs/p1-status.md`) and banked validation
reports talk in milestones (M3.1 … M3.10, p24, p40 …). This page maps one to
the other. Tests kept their function names, so a `test_gate_…` named in an
old log is still findable with `pytest -k`.

Renamed 2026-12-16 (quality plan, phase 3):

| Old file | New file |
|---|---|
| `tests/test_mom_m31.py` | `tests/test_mom_efie.py` |
| `tests/test_mom_m32.py` | `tests/test_mom_shielded.py` |
| `tests/test_mom_m33.py` | `tests/test_mom_multilevel.py` |
| `tests/test_mom_m34.py` | `tests/test_mom_pours.py` |
| `tests/test_mom_m35.py` | `tests/test_mom_gpu.py` |
| `tests/test_mom_m37.py` | `tests/test_mom_absweep_deembed.py` |
| `tests/test_mom_m38.py` | `tests/test_mom_edgebasis.py` |
| `tests/test_mom_m39.py` | `tests/test_mom_cli.py` |
| `tests/test_p24_extract.py` | `tests/test_rf_extract.py` |

## Shielded MoM (M3.x)

| Milestone | What it gated | Where the gates live now |
|---|---|---|
| M3.1 | Free-space EFIE: sphere RCS vs Mie ≤ 1 dB, Z symmetry, refinement, half-wave dipole | `test_mom_efie.py`; supporting `test_mom_mie.py`, `test_mom_mesh.py` |
| M3.2a | Layered Green's functions: free-space limit, layer-split invariance, cavity resonances, MPIE identity, image lattice | `test_mom_shielded.py` (first five tests) |
| M3.2b | Rooftop MoM: symmetry, stripline Z0 / exact TEM ε_eff, boxed microstrip ε_eff | `test_mom_shielded.py::test_gate_symmetry_rooftop` … `test_gate_boxed_microstrip_eps_eff` |
| M3.2c | Ports: reciprocity/passivity, thru-line γ and de-embedding | `test_mom_shielded.py::test_gate_s_reciprocity_passivity`, `::test_gate_thru_l2l_gamma_and_deembed` |
| M3.2 bridge | KiCad geometry → single-level model, bridge errors, conductor/dielectric loss | `test_mom_bridge.py` |
| M3.3 / 3.3b | Multi-level stack: degenerate limit, reciprocity, layer split, two-plane image lattice, broadside odd mode | `test_mom_multilevel.py` (through `test_gate_c2_decoupling_limit`) |
| M3.3c | Vias: BVP reference, grounded stub, via thru, interior-port γ | `test_mom_multilevel.py::test_gate_via_*`, `::test_gate_grounded_stub_inductive` |
| M3.4a | Pours as modeled metal (`pour_mode`) | `test_mom_pours.py::test_gate_a_pour_in_mask_identity`, `::test_gate_a2_pour_drop_regression` |
| M3.4b | Outer routing / mirrored sandwich, pour-as-metal vs idealized floor | `test_mom_pours.py::test_gate_flip_identity_and_hammerstad`, `::test_gate_b_pour_metal_vs_idealized_floor` |
| M3.4c | Cross-layer via mutuals | `test_mom_pours.py::test_gate_c*` |
| M3.5 / M3.6 | Single-source GPU fill, mixed-precision solve, matrix-free spectral solver | `test_mom_gpu.py` (GPU cases skip without a working cupy) |
| M3.7 | Vector fit, adaptive band synthesis, board-path loss, via-port de-embedding | `test_mom_absweep_deembed.py` |
| M3.8 (p37) | Edge-singular basis, thick three-sheet toy | `test_mom_edgebasis.py` |
| M3.9 | Product CLI end to end, thick-metal bridge, level pick, plots | `test_mom_cli.py` |
| M3.10 | Mixed-mode pairs, wideband validity (box modes, λ/20) | `test_mom_cli.py::test_mixedmode_cli`; `test_run_request.py::test_mom_backend_mixed_mode_and_box_mode_warning` |
| p40 K4 | Via through-stub model and its Ka-band caveat | `test_mom_viastub.py` |

## FDTD, extraction and the rest (pNN)

| Milestone | What it gated | Where the gates live now |
|---|---|---|
| P0.x | Board model, mesh rules, analytic line formulas, KiCad IPC extraction | `test_model.py`, `test_mesh.py`, `test_analytic.py`, `test_kicad_ipc.py`, `test_extract.py`, `test_extract_public_boards.py`, `test_kicad_pcb_parser.py` |
| p04 | openEMS Z0 gates (2 % vs analytic) | `test_openems_gates.py` |
| p12 | GPU FDTD ports, board mesh, drivers | `test_cuda_ports.py`, `test_board_sim_mesh.py`, `test_ffdtd_driver.py` |
| p12 kernels | Yee 1D/3D, CPML, z-march, halo, two-GPU | `test_cuda_1d.py`, `test_cuda_3d.py`, `test_cuda_cpml.py`, `test_cuda_march.py`, `test_halo.py`, `test_dual_gpu.py`, `test_dual_board.py` |
| p95 | Dispersive media and SIBC | `test_cuda_debye.py`, `test_debye.py`, `test_cuda_sibc.py` |
| p24 | GDS reader and RF extraction math | `test_gds_reader.py`, `test_rf_extract.py` |
| — | Palace emitter, NF2FF, convergence ladder, port sites, resonator Q, field viewers | `test_emit_palace.py`, `test_nf2ff.py`, `test_converge_ladder.py`, `test_port_sites.py`, `test_resonator_q.py`, `test_ffview.py`, `test_liveview.py` |

## Added by the quality plan (no milestone)

| Test file | What it gates |
|---|---|
| `test_mom_golden.py` | Bridge, CLI, rasterizer and mesh-spec builder still compute what they did before the phase-3 refactors |
| `test_mom_cache.py` | Versioned geometry / model caches, pickle refusal, migration |
| `test_touchstone.py` | The one Touchstone reader/writer |
| `test_run_request.py` | One request API over the three solver backends |
| `test_gui_logic.py`, `test_gui_panel.py` | Panel request mapping, quality wording, real panel run per backend |
| `test_mom_board_grid.py` | Cells across a trace, the anisotropic `--aspect` grid, drawn-width reporting, Zdiff within 5 % of Cohn on the NV12 cross-section |
| `test_validation_pairproof.py` | The Zdiff recipe of `validation/gen_p39_pairproof.py` on an ideal pair (taps open, quarter-wave window), and the banked proof's Cohn gate |
| `test_cpml_params.py` | The FDTD absorber reflects below −60 dB in band on any mesh (read off its coefficient tables, no GPU) |
| `test_port_planes.py` | Where the GPU FDTD ports measure, and carrying S back to the reference plane: exact on line theory, single and coupled (no GPU) |
| `test_extract_stickhub.py` | Pads only on layers they are on, no net overlaps, every port on its own copper (KiCad) |
| `test_mom_correlate.py` | `python -m mom.correlate` on synthetic data with known answers (no measurement exists yet) |
| `test_docs_index.py` | This page lists every test file, and no test file is named after a milestone |
